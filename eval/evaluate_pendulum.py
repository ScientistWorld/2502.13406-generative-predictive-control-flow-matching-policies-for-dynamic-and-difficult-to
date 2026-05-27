"""Evaluate artifacts produced by the pendulum GPC reproduction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="checkpoints/gpc_pendulum_metrics.json")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    metrics_path = Path(args.input)
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing method metrics: {metrics_path}")
    payload = json.loads(metrics_path.read_text())
    m = payload["metrics"]

    scores = {
        "experiments": {
            "pendulum_policy_performance_scaled": {
                "results": {
                    "spc": {**m["spc"], "num_params": 0, "control_hz": 50},
                    "gpc": {**m["gpc"], "num_params": 1541, "control_hz": 50},
                    "gpc_plus": {**m["gpc_plus"], "num_params": 1541, "control_hz": 50},
                }
            },
            "pendulum_warm_start_scaled": {
                "results": {
                    "gpc_no_warm_start": m["gpc_no_warm_start"],
                    "gpc_warm_start_alpha_1": m["gpc"],
                }
            },
            "pendulum_training_stability_scaled": {
                "results": {
                    "gpc": {
                        "first_iteration_target_cost": payload["history"][0]["spc_target_cost"],
                        "last_iteration_target_cost": payload["history"][-1]["spc_target_cost"],
                        "final_flow_loss": payload["history"][-1]["flow_loss"],
                    }
                }
            },
        }
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
