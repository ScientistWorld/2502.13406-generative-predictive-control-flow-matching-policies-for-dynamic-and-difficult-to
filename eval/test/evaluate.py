"""Hidden test-slice evaluator for the GPC research gym.

Scores the submission in the checkpoints directory (one file per task, see
gymcore.SLOTS) on held-out initial states and noise streams that exist only
in this file.  The output always contains every scored experiment: a missing
or invalid submission gets the worst value of every metric.  Any older score
file at the output path is deleted before evaluation starts.

Usage (the hidden test runs it with no arguments):
    python eval/test/evaluate.py [--input checkpoints] [--output scoring/scores_test.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Held-out slice: 128 ten-second episodes per task.
SLICE = {
    "name": "test",
    "episodes": 128,
    "seeds": {
        "pendulum": {"init": 2026201, "control": 2026301},
        "cartpole": {"init": 2026203, "control": 2026303},
    },
}


def load_core():
    spec = importlib.util.spec_from_file_location("gpc_gym_core_test", HERE / "gymcore.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="checkpoints")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()
    core = load_core()
    return core.cli_main(args.input, args.output, SLICE)


if __name__ == "__main__":
    sys.exit(main())
