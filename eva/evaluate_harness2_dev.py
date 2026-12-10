#!/usr/bin/env python3
"""Evaluate Harness² + OpenCode + MiMo on the same isolated AppWorld dev tasks."""

import os
from pathlib import Path

from dev_batch import MADA, dev_parser, run_dev


def main():
    parser = dev_parser(__doc__, timeout_help="Timeout in seconds for each solver or improver call")
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL") or
                        f"http://127.0.0.1:{os.environ.get('PORT', '19000')}/v1")
    options = parser.parse_args()
    model = "MiMo-V2.6-Flash-MOPD"
    runner = [MADA / "harness2/.venv/bin/python", Path(__file__).with_name("evaluate_harness2.py"),
              "--split", "dev", "--model", model, "--base-url", options.base_url]
    return run_dev(options, "Harness2", runner, model=model, base_url=options.base_url, k=1,
                   mode="parallel", memory="independent_per_task", timeout_scope="per_rollout_or_improver_call")


if __name__ == "__main__":
    raise SystemExit(main())
