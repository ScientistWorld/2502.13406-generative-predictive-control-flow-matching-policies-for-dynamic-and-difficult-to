"""Merge score JSON files produced by independent evaluators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("inputs", nargs="+")
    args = parser.parse_args()

    merged: dict[str, dict] = {"experiments": {}}
    for name in args.inputs:
        path = Path(name)
        if not path.exists():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text())
        merged["experiments"].update(payload.get("experiments", {}))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, indent=2))


if __name__ == "__main__":
    main()
