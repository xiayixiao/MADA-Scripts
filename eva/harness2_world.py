"""Run one ungraded Harness² rollout in an isolated AppWorld interpreter and world."""

import json
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

from evaluate_codex import MADA, run_world, write_json
from evaluate_opencode import run_opencode


def main(output):
    from appworld.serve._mcp import DEFAULT_APP_NAMES

    options = Namespace(**json.loads((output / "input.json").read_text()))
    unknown = set(options.apps) - {"supervisor", *DEFAULT_APP_NAMES}
    if unknown:
        raise ValueError(f"Unknown AppWorld apps: {sorted(unknown)}")
    tools = MADA / "harness2/dependencies"
    result = {}

    def run_agent(api, root, workdir, prompt):
        result["tool_calls"] = run_opencode(
            api, root, workdir, prompt, output, options, options.apps,
            instructions=[output / path for path in options.instructions],
            opencode_root=tools / "opencode", bun=tools / "tools/node_modules/.bin/bun",
        )

    with tempfile.TemporaryDirectory(prefix="harness2-appworld-") as scratch:
        run_world(options.task_id, output, Path(scratch), run_agent)
    # A saved simulation state is a deliverable even if the model's answer is wrong.
    write_json(output / "rollout.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
