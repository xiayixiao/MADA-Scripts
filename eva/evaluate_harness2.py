#!/usr/bin/env python3
"""Run one AppWorld task with Harness² and grade only the adopted rollout's saved state."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from evaluate_codex import DATA, MADA, PYTHON, TASK_ID, grade_world, task_prompt, world_root, write_json

VENV = MADA / "harness2/.venv"
if __name__ == "__main__" and Path(sys.prefix) != VENV:
    os.execv(VENV / "bin/python", [str(VENV / "bin/python"), __file__, *sys.argv[1:]])

sys.path.insert(0, str(MADA / "scripts"))
from deploy.mimo_config import mimo_config
from harness2.benchmarks.jobbench import render_opencode_tree
from harness2.core import tree
from harness2.core.library import Library
from harness2.core.proposer import Proposer
from harness2.core.schedule import run_task
from harness2.core.spec import BenchPrompts, BenchSpec, ChannelSpec
from harness2.substrate.opencode import OpencodeSubstrate


class AppWorldTask:
    def __init__(self, output, options, apps, model):
        self.output = output
        self.options = options
        self.apps = apps
        self.substrate = OpencodeSubstrate()
        channel = ChannelSpec("opencode", model, effort="", timeout=options.timeout)
        guidance = (
            "The solver can call only appworld_eval MCP tools. Put reusable guidance in the "
            "always-on Markdown components or skills/<name>/SKILL.md. Skill texts are already "
            "included in its instructions. The solver cannot execute scripts, plugins or subagents."
        )
        self.spec = BenchSpec(
            name="appworld", runs_root=output / "harness2", install_mode="workspace_agents_md",
            channels={"proposer": channel, "selector": channel}, state_deliverable=True,
            prompts=BenchPrompts(
                work="Fulfil the user's request in their simulated applications using the available APIs.",
                deliverable_word="completed app task", domain_guidance=guidance, inv_levers=guidance,
                yardstick="Do the observed calls and responses support the requested state changes and answer?",
            ),
        )
        tree.write_tree(self.substrate.surface(), {}, self.base_harness())

    def domain_of(self, task_id):
        return "appworld"

    def base_harness(self):
        return self.output / "base-harness"

    def task_prompt(self, task_id):
        specs = json.loads((DATA / "tasks" / task_id / "specs.json").read_text())
        return task_prompt(specs["instruction"])

    def validate_tree(self, candidate):
        for path in candidate:
            if path not in self.substrate.surface().always_on and not Path(path).match("skills/*/SKILL.md"):
                raise ValueError(f"{path}: express the change as Markdown instructions or a skill. "
                                 "AppWorld actions must use the provided MCP tools.")

    def execute(self, task_id, harness_dir, run_id, *, timeout=None):
        trial = self.output / "rollouts" / Path(run_id).name
        trial.mkdir(parents=True)
        workspace = trial / "harness"
        render_opencode_tree(harness_dir or self.base_harness(), workspace, {})
        instructions = [p for p in [workspace / "AGENTS.md", *sorted(workspace.glob(".opencode/skills/*/SKILL.md"))]
                        if p.is_file()]
        write_json(trial / "input.json", dict(
            task_id=task_id, model=self.options.model, base_url=self.options.base_url,
            timeout=timeout or self.options.timeout, apps=self.apps,
            instructions=[str(path.relative_to(trial)) for path in instructions],
        ))
        with (trial / "worker.log").open("w") as log:
            subprocess.run([PYTHON, Path(__file__).with_name("harness2_world.py"), trial],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        return trial

    def delivered(self, run_dir):
        return (run_dir / "rollout.json").is_file()

    def deliverable_text(self, run_dir):
        return (run_dir / "answer.txt").read_text()

    def trajectory(self, run_dir, *, obs_trunc):
        return self.substrate.read_trajectory(run_dir / "opencode.jsonl", obs_trunc=obs_trunc, max_chars=120_000)


def grade_selection(output, result, record):
    """Grade the single adopted final, including upstream fallbacks to earlier instructions."""
    task_id = result["task_id"]
    result.update(harness_status=record["status"], harness_errors=record["errors"])
    selection = record["selections"].get("agg", {})
    chosen = output / "rollouts/agg1"
    if (record["task_id"] != task_id or not selection.get("ok") or selection.get("chosen_label") != "agg1"
            or selection.get("chosen_run_dir") != str(chosen) or not (chosen / "rollout.json").is_file()
            or not (chosen / "tasks" / task_id / "dbs").is_dir()):
        raise RuntimeError(f"No completed final selected for {task_id}: {record['errors']}; see {output / 'rollouts'}")
    mode = record["modes"]["agg"]
    ledger = mode["ledger"]
    result.update(chosen_label=selection["chosen_label"], solver_rollouts=ledger["R"],
                  improvement_stages=ledger["P"], improvement_attempts=ledger["session_attempts"],
                  fallback_stages=mode["fell_back"], chosen_tree_is_base=selection["chosen_tree_is_base"],
                  incomplete_rollouts=[label for label in ledger["rollouts"]
                                       if not (output / "rollouts" / label / "rollout.json").is_file()],
                  tool_calls=json.loads((chosen / "rollout.json").read_text())["tool_calls"])
    for name in ("tasks", "prompt.txt", "answer.txt", "opencode.jsonl"):
        source = chosen / name
        target = output / name
        if target.is_symlink() and target.resolve() == source:
            continue
        target.symlink_to(source.relative_to(output), target_is_directory=source.is_dir())
    with tempfile.TemporaryDirectory(prefix="harness2-appworld-grade-") as scratch:
        score = grade_world(task_id, output, world_root(output, Path(scratch)))
    result.update(status="passed" if score["success"] else "failed",
                  passed_checks=len(score["passes"]), total_checks=score["num_tests"])


def evaluate(options, output, result):
    settings = mimo_config(options.base_url, options.model)
    settings["enabled_providers"] = ["mada"]
    # The improver reads trajectories and edits its own temporary harness. It has no
    # AppWorld MCP connection, shell, network tool or official grading materials.
    settings["permission"] = {"*": "deny", "read": "allow", "glob": "allow", "grep": "allow", "edit": "allow"}
    for key in list(os.environ):
        if key.startswith("OPENCODE_"):
            del os.environ[key]
    with tempfile.TemporaryDirectory(prefix="harness2-dev-client-") as temporary:
        scratch = Path(temporary)
        for kind in ("DATA", "STATE", "CACHE", "CONFIG"):
            os.environ[f"XDG_{kind}_HOME"] = str(scratch / kind.lower())
        os.environ.update(OPENCODE_CONFIG_CONTENT=json.dumps(settings), OPENCODE_TEST_HOME=str(scratch),
                          OPENCODE_DISABLE_DEFAULT_PLUGINS="1", OPENCODE_DISABLE_MODELS_FETCH="1",
                          OPENCODE_DISABLE_AUTOUPDATE="1", OPENCODE_DISABLE_EXTERNAL_SKILLS="1",
                          OPENCODE_DISABLE_CLAUDE_CODE="1")
        adapter = AppWorldTask(output, options, result["apps"], settings["model"])
        adapter.substrate.preflight()
        task = run_task(
            options.task_id, k=1, modes=("agg",), adapter=adapter, runs_root=adapter.spec.runs_root,
            prop=Proposer(adapter.spec.channels["proposer"], audit_dir=output / "improver"),
            library=Library(root=output / "library", domain="appworld", surface=adapter.substrate.surface()),
        )
        grade_selection(output, result, task.to_dict())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", default=TASK_ID)
    parser.add_argument("--split", default="dev", choices=("train", "dev", "test_normal", "test_challenge"))
    parser.add_argument("--apps", help="Comma-separated app names; default: all apps")
    parser.add_argument("--model", default=os.environ.get("SERVED_MODEL_NAME") or "MiMo-V2.6-Flash-MOPD")
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL") or
                        f"http://127.0.0.1:{os.environ.get('PORT', '19000')}/v1")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--output-dir", type=Path)
    options = parser.parse_args()
    if options.timeout <= 0 or options.task_id not in (DATA / f"datasets/{options.split}.txt").read_text().split():
        parser.error("Expected a positive timeout and a task in the requested split")
    if options.apps is None:
        options.apps = subprocess.check_output(
            [PYTHON, "-c", "from appworld.serve._mcp import DEFAULT_APP_NAMES; print(','.join(DEFAULT_APP_NAMES))"],
            text=True,
        ).strip()
    apps = list(dict.fromkeys(["supervisor", *(app.strip() for app in options.apps.split(",") if app.strip())]))
    if options.output_dir:
        output = options.output_dir.resolve()
        output.mkdir(parents=True, mode=0o750)
    else:
        outputs = MADA / "outputs"
        outputs.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"harness2-{options.task_id}-", dir=outputs))
    print(f"Output: {output}", flush=True)
    result = dict(task_id=options.task_id, split=options.split, model=options.model, base_url=options.base_url,
                  apps=apps, mode="parallel", k=1)
    try:
        evaluate(options, output, result)
    except (Exception, KeyboardInterrupt) as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
    write_json(output / "result.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return {"passed": 0, "failed": 1, "error": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
