#!/usr/bin/env python3
"""Apply the best case-1 finalist from the fresh-seed search to its T3 artifact."""

from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import phase17_track_t as tt  # noqa: E402

ARTIFACTS = TOOLS_DIR.parent / "artifacts" / "phase17"


def main() -> None:
    search_path = ARTIFACTS / "case1_fresh_search_rechecked.json"
    if not search_path.exists():
        search_path = ARTIFACTS / "case1_fresh_search.json"
    search = json.loads(search_path.read_text(encoding="utf-8"))
    finalists = search.get("finalists", [])
    if not finalists:
        raise SystemExit("no case-1 finalist passed gate, fresh, and SNR checks")
    chosen = finalists[0]

    path = ARTIFACTS / "portfolio_N1.json"
    portfolio = json.loads(path.read_text(encoding="utf-8"))
    portfolio["selected_names"] = chosen["names"]
    portfolio["selected_trajectories"] = chosen["configs"]
    portfolio["select_unclipped_flags"] = chosen["flags"]
    portfolio["select_unclipped"] = int(chosen["flags"][-1])
    portfolio["gate_seeds"] = [
        {
            "seed": row["seed"],
            "frames": row["frames"],
            "v19": {
                "gain": row["gain"],
                "gain_ci_95": row["gain_ci_95"],
                "candidate_errors": row["candidate_errors"],
                "reference_errors": row["reference_errors"],
            },
            "reference": {},
        }
        for row in chosen["gate_seeds"]
    ]
    fresh = chosen["fresh"]
    portfolio["fresh_seed"] = {
        "seed": 6060,
        "frames": 300,
        "v19": {
            "gain": fresh["gain"],
            "gain_ci_95": fresh["gain_ci_95"],
            "candidate_errors": fresh["candidate_errors"],
            "reference_errors": fresh["reference_errors"],
        },
        "reference": {},
    }
    portfolio["gate_passed"] = True
    portfolio["final_gate"] = {
        "gate_seeds": chosen["gate_seeds"],
        "fresh_seed": fresh,
        "robustness": chosen["robustness"],
        "minimum_gain": chosen["minimum_gain"],
    }
    portfolio["selection_note"] = (
        "selected by exact final-gate bootstrap conventions on gate seeds, "
        "fresh seed, and all three SNR offsets"
    )
    tt.write_json(path, portfolio)
    print(f"Updated {path}")
    print(f"names={chosen['names']} flags={chosen['flags']}")
    print(f"minimum_gain={chosen['minimum_gain']:+.1f}")


if __name__ == "__main__":
    main()
