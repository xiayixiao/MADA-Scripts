#!/usr/bin/env python3
"""Evaluate Codex on all AppWorld dev tasks with the same MCP tools as OpenCode."""

from pathlib import Path

from dev_batch import PYTHON, dev_parser, run_dev


def main():
    parser = dev_parser(__doc__)
    parser.add_argument("--model", help="Override the model from the Codex CLI configuration")
    parser.add_argument("--reasoning-effort", help="Override the Codex CLI reasoning effort")
    options = parser.parse_args()
    runner = [PYTHON, Path(__file__).with_name("evaluate_codex.py")]
    if options.model:
        runner.extend(["--model", options.model])
    if options.reasoning_effort:
        runner.extend(["--reasoning-effort", options.reasoning_effort])
    return run_dev(options, "Codex", runner, model=options.model or "Codex CLI default",
                   reasoning_effort=options.reasoning_effort or "Codex CLI default")


if __name__ == "__main__":
    raise SystemExit(main())
