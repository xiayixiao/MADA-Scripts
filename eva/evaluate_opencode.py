#!/usr/bin/env python3
"""Evaluate local OpenCode and deployed MiMo on one AppWorld task.

Default: the same Spotify dev task and MCP tools as evaluate_codex.py.
Example: scripts/eva/evaluate_opencode.py --task-id 6bdbc26_1 --apps spotify
Exit codes: 0 passed, 1 failed the official grader, 2 setup or execution error.
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from evaluate_codex import DATA, MADA, PYTHON, SERVER_NAME, TASK_ID, VENV, evaluate_task, write_json


# 启动器先 GET {BASE_URL}/models，核对模型名并读取上下文长度，再配置 OpenCode 的 mada provider。
# 它用 Bun 执行本地 opencode/packages/opencode/src/index.ts，并把下面的 CLI 参数原样传入。
LAUNCHER = MADA / "scripts/deploy/opencode_mimo.sh"


def read_events(output):
    calls = {}
    submitted = None
    last_text = ""
    finished = False
    with (output / "opencode.jsonl").open() as events:
        for line in events:
            if not line.strip():
                continue
            event = json.loads(line)
            part = event.get("part", {})
            if event["type"] == "error":
                raise RuntimeError(f"OpenCode session error: {event['error']}")
            if event["type"] == "step_finish":
                finished = True
            if event["type"] == "text":
                last_text = part["text"]
            if event["type"] == "tool_use":
                # OpenCode 在工具返回后记录 tool_use。按 callID 计数，并提取交给 supervisor 的答案。
                name = part["tool"]
                if not name.startswith(SERVER_NAME + "_"):
                    raise RuntimeError(f"Tool outside the AppWorld evaluation: {name}")
                calls[part["callID"]] = name
                if name.endswith("_supervisor__complete_task") and part["state"]["status"] == "completed":
                    submitted = part["state"]["input"].get("answer")
    if not finished:
        raise RuntimeError("OpenCode did not finish a model step; see opencode.stderr.log and opencode.jsonl")
    # answer.txt 方便人工查看。正式成绩见 evaluate_task 对保存后的 AppWorld 状态所做的检查。
    answer = last_text if submitted is None else str(submitted)
    (output / "answer.txt").write_text(answer.strip() + "\n", encoding="utf-8")
    return len(calls)


def run_opencode(api_url, root, workdir, prompt, output, options, apps, *,
                 instructions=(), opencode_root=None, bun=None):
    # api_url 是本题的 AppWorld 应用 API 地址，options.base_url 是部署的 vLLM 模型地址。
    # OpenCode 按这个命令启动 MCP 子进程，通过标准输入输出与它通信。例如模型选择
    # appworld_eval_spotify__show_artist 时，MCP 子进程向 api_url 查询 Spotify，再把结果回传。
    mcp_command = [
        str(PYTHON), "-m", "appworld.serve._mcp", "stdio", "--remote-apis-url", api_url,
        "--app-names", ",".join(apps), "--output-type", "content_only",
    ]
    scratch = workdir.parent
    config = scratch / "opencode.json"
    # --apps 指定开放的应用，supervisor 始终可用。权限规则只允许调用 appworld_eval_* 工具。
    tool_config = {
        "enabled_providers": ["mada"],
        "permission": {"*": "deny", SERVER_NAME + "_*": "allow"},
        "mcp": {SERVER_NAME: {
            "type": "local", "command": mcp_command, "timeout": 60000,
            "environment": {"APPWORLD_ROOT": str(root), "NO_PROXY": "127.0.0.1,localhost",
                            "no_proxy": "127.0.0.1,localhost"},
        }},
    }
    if instructions:
        tool_config["instructions"] = [str(path) for path in instructions]
    write_json(config, tool_config)
    # OpenCode 从 OPENCODE_CONFIG 读取上述工具配置。启动器另用 OPENCODE_CONFIG_CONTENT
    # 传入模型配置。每次运行使用独立的临时目录来存放会话、缓存和配置。
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENCODE_")}
    for key in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
        env[key] = str(scratch / key)
    env.update(OPENCODE_CONFIG=str(config), OPENCODE_TEST_HOME=str(scratch),
               OPENCODE_DISABLE_PROJECT_CONFIG="1", OPENCODE_DISABLE_DEFAULT_PLUGINS="1",
               OPENCODE_DISABLE_AUTOUPDATE="1", BASE_URL=options.base_url,
               SERVED_MODEL_NAME=options.model, NO_COLOR="1")
    if opencode_root is not None:
        env["MADA_OPENCODE_ROOT"] = str(opencode_root)
    if bun is not None:
        env["BUN_BIN"] = str(bun)
    mounted_bun = MADA.parent / ".bun/bin/bun"
    if not shutil.which("bun") and mounted_bun.is_file():
        env.setdefault("BUN_BIN", str(mounted_bun))

    with (output / "opencode.stderr.log").open("w") as err:
        # 先运行本地 OpenCode 的 mcp list，确认它能连上 appworld_eval，再开始答题。
        listing = subprocess.run([LAUNCHER, "mcp", "list"], cwd=workdir, env=env, text=True,
                                 capture_output=True, timeout=90)
        status = listing.stdout + listing.stderr
        err.write(status)
        err.flush()
        plain = re.sub(r"\x1b\[[0-9;]*m", "", status)
        if listing.returncode or not re.search(rf"\b{SERVER_NAME}\s+connected\b", plain):
            raise RuntimeError(f"Model discovery or AppWorld MCP connection failed; see {err.name}")
        with (output / "opencode.jsonl").open("w") as events:
            # 实际答题命令等价于 opencode run --format json --model mada/<模型名>。
            # OpenCode 通过 POST {BASE_URL}/chat/completions 把消息和工具定义发给 MiMo。
            # 若模型返回工具调用，OpenCode 执行该 MCP 工具，把结果加入对话，再请求模型。
            proc = subprocess.Popen([LAUNCHER, "run", "--format", "json", "--model", "mada/" + options.model],
                                    cwd=workdir, env=env, text=True, stdin=subprocess.PIPE,
                                    stdout=events, stderr=err, start_new_session=True)
            try:
                # 从 stdin 送入题目和提交要求。stdout 逐行写入 opencode.jsonl，可据此回看每次工具调用。
                proc.communicate(prompt, timeout=options.timeout)
            finally:
                # OpenCode 和它启动的 MCP 服务属于同一进程组，超时时也能一起清理。
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        if proc.returncode:
            raise RuntimeError(f"OpenCode exited with {proc.returncode}; see {err.name}")
    return read_events(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task-id", default=TASK_ID)
    parser.add_argument("--split", choices=["train", "dev", "test_normal", "test_challenge"], default="dev")
    parser.add_argument("--apps", help="Comma-separated AppWorld apps. Supervisor is always available. "
                        "Default: Spotify for the baseline task, all task apps otherwise. "
                        "Select the relevant apps to fit smaller model contexts.")
    parser.add_argument("--model", default=os.environ.get("SERVED_MODEL_NAME", "MiMo-V2.6-Flash-MOPD"),
                        help="vLLM served model name")
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL") or
                        f"http://127.0.0.1:{os.environ.get('PORT', '19000')}/v1")
    parser.add_argument("--timeout", type=int, default=900, help="Agent timeout in seconds")
    parser.add_argument("--output-dir", type=Path, help="New directory for this task's artifacts")
    options = parser.parse_args()
    if options.timeout <= 0:
        parser.error("--timeout must be positive")
    if options.task_id not in (DATA / "datasets" / (options.split + ".txt")).read_text().splitlines():
        parser.error(f"{options.task_id!r} is not in the installed {options.split} split")
    from appworld.serve._mcp import DEFAULT_APP_NAMES

    apps = ["spotify"] if options.task_id == TASK_ID else list(DEFAULT_APP_NAMES)
    if options.apps is not None:
        apps = [name.strip() for name in options.apps.split(",") if name.strip()]
    unknown = set(apps) - set(DEFAULT_APP_NAMES)
    if unknown:
        parser.error(f"Unknown AppWorld apps: {', '.join(sorted(unknown))}")
    apps = list(dict.fromkeys(["supervisor", *apps]))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (options.output_dir or MADA / "outputs" / f"opencode-{options.task_id}-{stamp}-{uuid4().hex[:10]}").resolve()
    output.mkdir(parents=True, mode=0o750)
    print(f"Output: {output}", flush=True)
    result = dict(task_id=options.task_id, split=options.split, model=options.model,
                  base_url=options.base_url, apps=apps)

    def agent(api, root, workdir, prompt):
        # evaluate_task 初始化题目后调用此回调，交给本地 OpenCode 执行。
        result["tool_calls"] = run_opencode(api, root, workdir, prompt, output, options, apps)

    try:
        with tempfile.TemporaryDirectory(prefix="appworld-opencode-") as scratch:
            # evaluate_codex.py 中的共享函数启动 AppWorld 环境服务和应用 API 服务。
            # 它向环境服务 POST /initialize，传入 task_id 和应用 API 地址，从响应取出
            # instruction，附上用 supervisor__complete_task 提交答案的要求，再调用 agent。
            # agent 返回后，它依次 POST /save 和 /close，再运行 python -m appworld.cli evaluate。
            # 下方的 score 来自官方评分报告 evaluations/on_only_<task_id>.json。
            score = evaluate_task(options.task_id, output, Path(scratch), agent)
        result.update(status="passed" if score["success"] else "failed",
                      passed_checks=len(score["passes"]), total_checks=score["num_tests"])
        code = 0 if score["success"] else 1
    except (Exception, KeyboardInterrupt) as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        code = 2
    write_json(output / "result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    if Path(sys.prefix) != VENV:
        if not PYTHON.is_file():
            sys.exit(f"Run in the MADA container with the AppWorld interpreter at {PYTHON}")
        os.execv(PYTHON, [str(PYTHON), __file__, *sys.argv[1:]])
    sys.exit(main())
