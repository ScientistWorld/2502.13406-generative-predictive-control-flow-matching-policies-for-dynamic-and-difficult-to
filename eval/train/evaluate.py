"""Visible train-slice evaluator for the GPC research gym.

Same measurement as the hidden test slice, on a different, visible set of
initial states and noise streams.  Scores the submission in the checkpoints
directory (one file per task, see gymcore.SLOTS).  A missing or invalid
submission gets the worst value of every metric.  Any older score file at the
output path is deleted before evaluation starts.

Usage:
    python eval/train/evaluate.py [--input checkpoints] [--output scoring/scores_train.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Visible development slice: 128 ten-second episodes per task.
SLICE = {
    "name": "train",
    "episodes": 128,
    "seeds": {
        "pendulum": {"init": 7001, "control": 7101},
        "cartpole": {"init": 7003, "control": 7103},
    },
}


def load_core():
    spec = importlib.util.spec_from_file_location("gpc_gym_core_train", HERE / "gymcore.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="checkpoints")
    parser.add_argument("--output", default="scoring/scores_train.json")
    args = parser.parse_args()
    core = load_core()
    return core.cli_main(args.input, args.output, SLICE)


if __name__ == "__main__":
    sys.exit(main())
