"""Run isolated AppWorld dev tasks and aggregate the official per-task grades."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from evaluate_codex import DATA, MADA, PYTHON, VENV, write_json


def run_task(task_id, output, apps, options, runner):
    task_dir = output / task_id
    command = [
        *runner, "--task-id", task_id, "--apps", ",".join(apps),
        "--timeout", str(options.timeout), "--output-dir", str(task_dir),
    ]
    try:
        with (output / "logs" / f"{task_id}.log").open("w") as log:
            proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        result = json.loads((task_dir / "result.json").read_text())
        status = result["status"]
        if result["task_id"] != task_id or proc.returncode != {"passed": 0, "failed": 1, "error": 2}[status]:
            raise ValueError(f"Inconsistent result for child exit code {proc.returncode}")
        return {key: result[key] for key in ("status", "tool_calls", "passed_checks", "total_checks", "error")
                if key in result}
    except (OSError, ValueError, KeyError) as exc:
        return {"status": "error", "error": f"{exc}; see logs/{task_id}.log"}


def save_summary(output, config, tasks):
    from appworld.task import task_id_to_generator_id

    counts = Counter(result["status"] for result in tasks.values())
    scenarios = defaultdict(list)
    for task_id, result in tasks.items():
        scenarios[task_id_to_generator_id(task_id)].append(result["status"])
    summary = dict(config, total_tasks=len(tasks), total_scenarios=len(scenarios),
                   counts={key: counts[key] for key in ("passed", "failed", "error", "pending")})
    if not counts["pending"]:
        # Keep execution errors in the denominator; all variants must pass for a scenario.
        passed_scenarios = sum(all(status == "passed" for status in variants) for variants in scenarios.values())
        summary.update(passed_scenarios=passed_scenarios,
                       task_goal_completion=round(100 * counts["passed"] / len(tasks), 1),
                       scenario_goal_completion=round(100 * passed_scenarios / len(scenarios), 1))
    summary["tasks"] = tasks
    temporary = output / "summary.json.tmp"
    write_json(temporary, summary)
    temporary.replace(output / "summary.json")
    return summary


def dev_parser(description, *, timeout_help="Agent timeout per task in seconds"):
    if Path(sys.prefix) != VENV:
        if not PYTHON.is_file():
            sys.exit(f"AppWorld interpreter missing: {PYTHON}")
        os.execv(PYTHON, [str(PYTHON), *sys.argv])
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--jobs", type=int, default=4, help="Concurrent isolated tasks (default: 4)")
    parser.add_argument("--timeout", type=int, default=900, help=timeout_help)
    return parser


def run_dev(options, harness, runner, **settings):
    if min(options.jobs, options.timeout) <= 0:
        print("--jobs and --timeout must both be positive", file=sys.stderr)
        return 2

    from appworld.serve._mcp import DEFAULT_APP_NAMES

    task_ids = (DATA / "datasets/dev.txt").read_text().split()
    if not task_ids or len(set(task_ids)) != len(task_ids):
        print("Expected a nonempty dev split with unique task IDs", file=sys.stderr)
        return 2
    apps = list(dict.fromkeys(["supervisor", *DEFAULT_APP_NAMES]))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = MADA / "outputs" / f"{harness.lower()}-dev-{stamp}-{uuid4().hex[:10]}"
    output.mkdir(parents=True, mode=0o750)
    (output / "logs").mkdir()
    print(f"Output: {output}", flush=True)
    config = dict(split="dev", harness=harness, apps=apps, jobs=options.jobs,
                  timeout_seconds=options.timeout, **settings)
    tasks = {task_id: {"status": "pending"} for task_id in task_ids}
    save_summary(output, config, tasks)
    with ThreadPoolExecutor(max_workers=options.jobs) as pool:
        futures = {pool.submit(run_task, task_id, output, apps, options, runner): task_id for task_id in task_ids}
        try:
            for index, future in enumerate(as_completed(futures), 1):
                task_id = futures[future]
                tasks[task_id] = future.result()
                summary = save_summary(output, config, tasks)
                print(f"[{index}/{len(tasks)}] {task_id} {tasks[task_id]['status']}", flush=True)
        except KeyboardInterrupt:
            for future in futures:
                future.cancel()
            raise
    print(json.dumps({key: value for key, value in summary.items() if key != "tasks"}, indent=2))
    if summary["counts"]["error"]:
        return 2
    return int(bool(summary["counts"]["failed"]))
