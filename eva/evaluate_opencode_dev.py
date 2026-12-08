#!/usr/bin/env python3
"""Evaluate OpenCode + MiMo on all AppWorld dev tasks with the same MCP tools."""

import os
from pathlib import Path

from dev_batch import PYTHON, dev_parser, run_dev


def main():
    parser = dev_parser(__doc__)
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL") or
                        f"http://127.0.0.1:{os.environ.get('PORT', '19000')}/v1")
    options = parser.parse_args()
    model = "MiMo-V2.6-Flash-MOPD"
    runner = [PYTHON, Path(__file__).with_name("evaluate_opencode.py"), "--split", "dev",
              "--model", model, "--base-url", options.base_url]
    return run_dev(options, "OpenCode", runner, model=model, base_url=options.base_url)


if __name__ == "__main__":
    raise SystemExit(main())
