"""Run one Harness² task per user request, continuing the adopted OpenCode session."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from deploy.mimo_config import mimo_config

from harness2.benchmarks.jobbench import render_opencode_tree
from harness2.core import tree
from harness2.core.library import Library
from harness2.core.proposer import Proposer
from harness2.core.schedule import run_task
from harness2.core.spec import BenchPrompts, BenchSpec, ChannelSpec
from harness2.substrate.opencode import OpencodeSubstrate


def read_turn(events, session_id):
    parts = []
    for line in events.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event["type"] == "error":
            raise RuntimeError(f"OpenCode 返回错误：{event['error']}")
        current = event["sessionID"]
        if not current or (session_id is not None and current != session_id):
            raise RuntimeError("OpenCode 返回了错误的会话 ID")
        session_id = current
        if event["type"] == "text" and event["part"]["text"].strip():
            parts.append(event["part"]["text"])
    if not parts:
        raise RuntimeError("本轮未收到模型的文本回答")
    return session_id, "\n".join(parts)


def write_conversation(path, session_id, turns):
    pending = path.with_suffix(".tmp")
    data = {"session_id": session_id, "turns": turns}
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


class ConversationTurn:
    def __init__(self, root, question, history, session_id, model):
        self.root = root
        self.question = question
        self.history = history
        self.session_id = session_id
        self.substrate = OpencodeSubstrate()
        channel = ChannelSpec("opencode", model, effort="", timeout=600)
        self.spec = BenchSpec(
            name="ask", runs_root=root / "runs", install_mode="workspace_agents_md",
            channels={"proposer": channel, "selector": channel}, allow_subagents=True,
            prompts=BenchPrompts(
                work="Answer the current user question in a continuing conversation.",
                deliverable_word="answer",
                yardstick="Answer the current question accurately, using the adopted history when relevant.",
            ),
        )
        # Start with OpenCode's own instructions, including for questions about its identity.
        tree.write_tree(self.substrate.surface(), {}, self.base_harness())

    def domain_of(self, task_id):
        return "conversation"

    def task_prompt(self, task_id):
        if not self.history:
            return self.question
        previous = json.dumps(self.history, ensure_ascii=False, indent=2)
        return f"此前已交付的问答：\n{previous}\n\n当前问题：\n{self.question}"

    def base_harness(self):
        return self.root / "base"

    def validate_tree(self, harness):
        """Conversation tasks only need the upstream OpenCode tree validation."""

    def execute(self, task_id, harness_dir, run_id, *, timeout=None):
        run_dir = self.root / "rollouts" / run_id
        if self.delivered(run_dir):
            return run_dir
        workspace = run_dir / "workspace"
        render_opencode_tree(harness_dir or self.base_harness(), workspace, {})
        print(f"[{task_id}/{run_dir.name}] 开始答题", file=sys.stderr)
        channel = self.spec.channels["proposer"]
        env = self.substrate.run_env(os.environ, workspace, model=channel.model)
        cmd = self.substrate.run_argv("", workspace, channel.model, title=run_id, session=self.session_id)
        # At k=1, agg1 is the sole final. Only it may append to the user's session.
        fork = self.session_id is not None and run_dir.name != "agg1"
        if fork:
            cmd.append("--fork")
        try:
            with (run_dir / "stderr.log").open("w") as log:
                response = subprocess.run(
                    cmd, cwd=workspace, env=env, input=self.question, text=True,
                    stdout=subprocess.PIPE, stderr=log, timeout=timeout or channel.timeout,
                )
            (run_dir / "events.jsonl").write_text(response.stdout)
            session_id, answer = read_turn(response.stdout, None if fork else self.session_id)
            response.check_returncode()
            if fork and session_id == self.session_id:
                raise RuntimeError("试跑没有获得独立的会话 ID")
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f"{run_id} 失败：{exc}（日志：{run_dir}）", file=sys.stderr)
            raise
        turn = {"question": self.question, "answer": answer}
        write_conversation(run_dir / "conversation.json", session_id, [turn])
        return run_dir

    def delivered(self, run_dir):
        return (run_dir / "conversation.json").is_file()

    def deliverable_text(self, run_dir):
        turns = json.loads((run_dir / "conversation.json").read_text())["turns"]
        return "\n\n".join(f"提问：{turn['question']}\n{turn['answer']}" for turn in turns)

    def trajectory(self, run_dir, *, obs_trunc):
        return self.substrate.read_trajectory(run_dir / "events.jsonl", obs_trunc=obs_trunc, max_chars=0)


def ask(root, question):
    OpencodeSubstrate().preflight()
    settings = mimo_config()
    transcript = root / "conversation.json"
    previous = {"session_id": None, "turns": []}
    if transcript.is_file():
        previous = json.loads(transcript.read_text(encoding="utf-8"))
    task_id = f"turn-{len(previous['turns']) + 1}"
    print(f"[{task_id}] Harness² · OpenCode · {settings['model']}", file=sys.stderr)
    print(f"\n提问：{question}", flush=True)
    for kind in ("CONFIG", "CACHE", "DATA", "STATE"):
        os.environ[f"XDG_{kind}_HOME"] = str(root / "xdg" / kind.lower())
    os.environ.update(
        OPENCODE_CONFIG_CONTENT=json.dumps(settings), OPENCODE_DISABLE_MODELS_FETCH="1",
        OPENCODE_DISABLE_AUTOUPDATE="1",
    )
    chat = ConversationTurn(root, question, previous["turns"], previous["session_id"], settings["model"])
    result = run_task(
        task_id, k=1, modes=("agg",), adapter=chat, runs_root=chat.spec.runs_root,
        prop=Proposer(chat.spec.channels["proposer"], audit_dir=root / "improver" / task_id),
        library=Library(root=root / "library" / task_id, domain="conversation", surface=chat.substrate.surface()),
    )
    if result.status != "ok":
        raise RuntimeError(f"{task_id} Harness² {result.status}：{'；'.join(result.errors)}（运行目录：{root}）")
    selected = result.selections["agg"]
    conversation = json.loads((Path(selected["chosen_run_dir"]) / "conversation.json").read_text())
    [turn] = conversation["turns"]
    write_conversation(transcript, conversation["session_id"], [*previous["turns"], turn])
    print(f"采用的候选：{selected['chosen_label']}\n会话 ID：{conversation['session_id']}"
          f"\n{turn['answer']}", flush=True)


if __name__ == "__main__":
    # Keep the direct Python entry point on the same public CLI as the shell script.
    if sys.argv[1:2] != ["--run-dir"]:
        launcher = Path(__file__).resolve().with_suffix(".sh")
        os.execv(launcher, [str(launcher), *sys.argv[1:]])
    parser = argparse.ArgumentParser(description="在本次对话中提交一个 Harness² 请求。")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("question", metavar="问题")
    args = parser.parse_args()
    try:
        ask(args.run_dir, args.question)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
