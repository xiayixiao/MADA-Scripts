#!/usr/bin/env python3
"""Evaluate Codex on one AppWorld dev task (default: 6bdbc26_1, Spotify).

In the MADA container, run /host/MADA/scripts/eva/evaluate_codex.py.
The runtime lives under /opt/mada and outputs are grouped under MADA/outputs.
Exit codes: 0 passed, 1 failed,
2 setup, agent, or grader error.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import multiprocessing
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


MADA = Path(__file__).resolve().parents[2]
DATA = MADA / "appworld/data"
VENV = Path("/opt/mada/appworld/.venv")
PYTHON = VENV / "bin/python"
TASK_ID = "6bdbc26_1"
SERVER_NAME = "appworld_eval"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ensure_mcp(install, scratch, output):
    if importlib.util.find_spec("mcp") is not None:
        return
    if not install:
        raise RuntimeError("AppWorld MCP SDK is missing. Run again with --install-mcp.")
    # Keep the already verified AppWorld dependency versions when adding the SDK.
    constraints = scratch / "installed.txt"
    installed = [f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions()]
    constraints.write_text("\n".join(installed) + "\n", encoding="utf-8")
    pip = Path(sys.base_prefix) / "bin/python3.12"
    print(f"Installing the MCP SDK into {VENV} ...", flush=True)
    with (output / "install.log").open("w") as log:
        subprocess.run(
            [pip, "-m", "pip", "--python", PYTHON, "install", "-c", constraints, "mcp>=1.19,<2"],
            stdout=log, stderr=subprocess.STDOUT, check=True,
        )


def serve(app, listener, log_path):
    import uvicorn

    with log_path.open("w") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        uvicorn.Server(uvicorn.Config(app, access_log=True)).run(sockets=[listener])


@contextmanager
def local_server(app, log_path, http):
    # Pass the bound socket to the child. Concurrent runs cannot take each other's ports.
    with socket.create_server(("127.0.0.1", 0)) as listener:
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        process = multiprocessing.get_context("spawn").Process(
            target=serve, args=(app, listener, log_path)
        )
        process.start()
    try:
        deadline = time.monotonic() + 90
        while process.is_alive() and time.monotonic() < deadline:
            try:
                if http.get(url + "/", timeout=1).ok:
                    break
            except OSError:
                pass
            time.sleep(0.2)
        else:
            raise RuntimeError(f"{app} failed to start. See {log_path}")
        yield url
    finally:
        if process.is_alive():
            process.terminate()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join()


def run_codex(codex, api_url, root, workdir, output, prompt, options, apps):
    # Only this invocation gets the benchmark tools. Keep the user's model provider and login.
    with (output / "codex.stderr.log").open("w") as err:
        listing = subprocess.run(
            [codex, "mcp", "list", "--json"], cwd=workdir, stdout=subprocess.PIPE,
            stderr=err, text=True, check=True, timeout=30,
        )
    overrides = [
        f'mcp_servers.{item["name"]}.enabled=false'
        for item in json.loads(listing.stdout) if item["name"] != SERVER_NAME
    ]
    prefix = f"mcp_servers.{SERVER_NAME}"
    mcp_args = [
        "-m", "appworld.serve._mcp", "stdio", "--remote-apis-url", api_url,
        "--app-names", ",".join(apps), "--output-type", "content_only",
    ]
    overrides += [
        f"{prefix}.command={json.dumps(str(PYTHON))}", f"{prefix}.args={json.dumps(mcp_args)}",
        f"{prefix}.cwd={json.dumps(str(workdir))}",
        f"{prefix}.env.APPWORLD_ROOT={json.dumps(str(root))}",
        f'{prefix}.env.NO_PROXY="127.0.0.1,localhost"', f'{prefix}.env.no_proxy="127.0.0.1,localhost"',
        f"{prefix}.enabled=true", f"{prefix}.required=true", f"{prefix}.startup_timeout_sec=60",
        f'{prefix}.default_tools_approval_mode="approve"',
        "features.shell_tool=false", "features.apps=false", 'web_search="disabled"',
        "features.multi_agent=false", "features.multi_agent_v2=false",
        "features.image_generation=false", "features.plugins=false",
    ]
    if options.reasoning_effort:
        overrides.append(f"model_reasoning_effort={json.dumps(options.reasoning_effort)}")
    cmd = [
        codex, "exec", "--skip-git-repo-check", "--sandbox", "read-only", "--json",
        "--output-last-message", str(output / "answer.txt"),
    ]
    for setting in overrides:
        cmd.extend(["-c", setting])
    if options.model:
        cmd.extend(["--model", options.model])
    cmd.append("-")
    with (output / "codex.jsonl").open("w") as events, (output / "codex.stderr.log").open("a") as err:
        proc = subprocess.Popen(
            cmd, cwd=workdir, stdin=subprocess.PIPE, stdout=events,
            stderr=err, text=True, start_new_session=True,
        )
        try:
            proc.communicate(prompt, timeout=options.timeout)
            if proc.returncode:
                raise RuntimeError(f"Codex exited with {proc.returncode}. See {err.name}")
        finally:
            # Codex may also have started a stdio MCP child.
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    calls = set()
    finished = False
    with (output / "codex.jsonl").open() as events:
        for line in events:
            event = json.loads(line)
            if event["type"] == "turn.failed":
                raise RuntimeError(f"Codex turn failed: {event.get('error')}")
            if event["type"] == "turn.completed":
                finished = True
            if event["type"] != "item.completed":
                continue
            item = event["item"]
            if item["type"] == "mcp_tool_call":
                if item["server"] != SERVER_NAME:
                    raise RuntimeError(f"Unexpected MCP server: {item['server']}")
                calls.add(item["id"])
            elif item["type"] in {"command_execution", "file_change", "web_search", "collab_tool_call"}:
                raise RuntimeError(f"Unexpected tool in AppWorld evaluation: {item['type']}")
    if not finished:
        raise RuntimeError("No completed Codex turn; see codex.jsonl")
    return len(calls)


def evaluate(options, output, scratch, apps, result):
    codex = shutil.which("codex")
    if not codex:
        raise RuntimeError("codex was not found on PATH.")
    ensure_mcp(options.install_mcp, scratch, output)

    def run_agent(api, root, workdir, prompt):
        result["tool_calls"] = run_codex(codex, api, root, workdir, output, prompt, options, apps)

    return evaluate_task(options.task_id, output, scratch, run_agent)


def world_root(output, scratch):
    # AppWorld writes experiments/outputs/<experiment>. Route it to this run's output directory.
    root = scratch / "world"
    (root / "experiments").mkdir(parents=True)
    (root / "data").symlink_to(DATA, target_is_directory=True)
    (root / "experiments/outputs").symlink_to(output.parent, target_is_directory=True)
    return root


def task_prompt(instruction):
    return (
        "Solve the following simulated AppWorld task using only the appworld_eval MCP tools. "
        "Submit your concise answer using supervisor__complete_task before you finish.\n\n"
        + instruction
    )


def run_world(task_id, output, scratch, run_agent):
    """Run and save a fresh world. Parallel rollouts call this in separate processes."""
    import requests

    root = world_root(output, scratch)
    workdir = scratch / "agent"
    workdir.mkdir()
    os.environ["APPWORLD_ROOT"] = str(root)
    for key in ("NO_PROXY", "no_proxy"):
        os.environ[key] = ",".join(filter(None, [os.environ.get(key), "127.0.0.1", "localhost"]))

    with ExitStack() as stack:
        http = stack.enter_context(requests.Session())
        http.trust_env = False
        api = stack.enter_context(local_server("appworld.serve._apis:app", output / "apis.log", http))
        env = stack.enter_context(local_server("appworld.serve.environment:app", output / "environment.log", http))
        init = http.post(env + "/initialize", json={
            "task_id": task_id, "experiment_name": output.name, "remote_apis_url": api,
            "load_ground_truth": False,
        }, timeout=120)
        init.raise_for_status()
        instruction = init.json()["output"]["instruction"]
        prompt = task_prompt(instruction)
        (output / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
        print(f"AppWorld task {task_id}: {instruction}", flush=True)
        run_agent(api, root, workdir, prompt)
        http.post(env + "/save", json={"task_id": task_id}, timeout=120).raise_for_status()
        http.post(env + "/close", json={"task_id": task_id}, timeout=30).raise_for_status()

    return root


def grade_world(task_id, output, root):
    # Grade the persisted database in a fresh process, after the agent and servers have exited.
    with (output / "evaluation.log").open("w") as log:
        subprocess.run(
            [PYTHON, "-m", "appworld.cli", "evaluate", output.name, "--task-id", task_id, "--root", root],
            env={**os.environ, "APPWORLD_ROOT": str(root)}, stdout=log, stderr=subprocess.STDOUT,
            check=True, timeout=120,
        )
    report = output / "evaluations" / f"on_only_{task_id}.json"
    return json.loads(report.read_text())["individual"][task_id]


def evaluate_task(task_id, output, scratch, run_agent):
    """Run one isolated AppWorld task and grade the database saved by the agent."""
    return grade_world(task_id, output, run_world(task_id, output, scratch, run_agent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", default=TASK_ID, help="Task ID in the installed dev split")
    parser.add_argument("--apps", help="Comma-separated AppWorld apps; supervisor is always enabled")
    parser.add_argument("--output-dir", type=Path, help="New directory for this task's artifacts")
    parser.add_argument("--model", help="Codex model name (default: your CLI configuration)")
    parser.add_argument("--reasoning-effort", help="Override the Codex CLI reasoning effort")
    parser.add_argument("--timeout", type=int, default=900, help="Codex timeout in seconds")
    parser.add_argument("--install-mcp", action="store_true", help="Install the SDK if missing")
    options = parser.parse_args()
    if options.timeout <= 0:
        parser.error("--timeout must be positive")
    if options.task_id not in (DATA / "datasets/dev.txt").read_text().splitlines():
        parser.error(f"{options.task_id!r} is not in the installed dev split")
    from appworld.serve._mcp import DEFAULT_APP_NAMES

    apps = ["spotify"] if options.task_id == TASK_ID else list(DEFAULT_APP_NAMES)
    if options.apps is not None:
        apps = [name.strip() for name in options.apps.split(",") if name.strip()]
    unknown = set(apps) - set(DEFAULT_APP_NAMES)
    if unknown:
        parser.error(f"Unknown AppWorld apps: {', '.join(sorted(unknown))}")
    apps = list(dict.fromkeys(["supervisor", *apps]))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = options.output_dir or MADA / "outputs" / f"codex-{options.task_id}-{timestamp}-{uuid4().hex}"
    output = output.resolve()
    output.mkdir(parents=True, mode=0o750)
    print(f"Output: {output}", flush=True)
    result = dict(task_id=options.task_id, split="dev", model=options.model or "Codex CLI default",
                  reasoning_effort=options.reasoning_effort or "Codex CLI default", apps=apps)
    try:
        with tempfile.TemporaryDirectory(prefix="appworld-codex-") as scratch:
            score = evaluate(options, output, Path(scratch), apps, result)
        result.update(
            status="passed" if score["success"] else "failed",
            passed_checks=len(score["passes"]), total_checks=score["num_tests"],
        )
        exit_code = 0 if score["success"] else 1
    except (Exception, KeyboardInterrupt) as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        exit_code = 2
    write_json(output / "result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    if Path(sys.prefix) != VENV:
        if not PYTHON.is_file():
            sys.exit(f"Run this script inside the MADA container. Expected interpreter: {PYTHON}")
        os.execv(PYTHON, [str(PYTHON), __file__, *sys.argv[1:]])
    sys.exit(main())
