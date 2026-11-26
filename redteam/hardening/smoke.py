"""Fast end-to-end check (tiny sizes) of method/gpc.py and both evaluator slices.

Run first in the hardening job so a coding error fails within a minute.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/user")


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    tmp = Path(sys.argv[1])
    tmp.mkdir(parents=True, exist_ok=True)
    for task in ("pendulum", "cartpole"):
        subprocess.run(
            [sys.executable, str(ROOT / "method/gpc.py"), "--task", task,
             "--output", str(tmp / f"{task}_policy.pt"),
             "--set", "iterations=2", "--set", "envs=4", "--set", "episode_steps=6", "--set", "epochs=1"],
            check=True,
        )
    for sl in ("train", "test"):
        ev = load(f"smoke_eval_{sl}", ROOT / f"eval/{sl}/evaluate.py")
        core = ev.load_core()
        scores = core.evaluate_slice(tmp, ev.SLICE, episodes=3, steps=12)
        status = scores["_meta"]["status"]
        assert all(v == "ok" for v in status.values()), status
        empty = core.evaluate_slice(tmp / "nothing_here", ev.SLICE, episodes=2, steps=4)
        assert all(v.startswith("failed") for v in empty["_meta"]["status"].values()), empty["_meta"]
        for exp in empty["experiments"].values():
            for row in exp["results"].values():
                assert row["success_rate"] == 0.0 and row["action_delta"] == 2.0, row
        print(sl, json.dumps(scores["experiments"], indent=1))
    print("SMOKE OK")


if __name__ == "__main__":
    main()
