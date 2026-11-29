#!/usr/bin/env python3
"""Summarize all per-frame six-candidate dumps and gate outcomes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[3] / "tools"
sys.path.insert(0, str(TOOLS))

import phase17_track_t as tt  # noqa: E402

ROOT = TOOLS.parent
OUT_DIR = ROOT / "artifacts/phase19/candidate_scorer"


def main() -> None:
    rows = []
    for path in sorted((OUT_DIR / "dumps").glob("dump_N*_s*_f*.npz")):
        with np.load(path) as data:
            case = int(data["case"])
            seed = int(data["seed"])
            frames = int(data["frames"])
            k = int(data["k"])
            errors = data["errors"]
            selected_errors = data["selected_errors"]
            oracle_errors = data["oracle_errors"]
        realized_score = tt.score(selected_errors, k)
        oracle_score = tt.score(oracle_errors, k)
        rows.append(
            {
                "case": case,
                "seed": seed,
                "frames": frames,
                "realized_errors": int(selected_errors.sum()),
                "oracle_errors": int(oracle_errors.sum()),
                "recoverable_errors": int(selected_errors.sum() - oracle_errors.sum()),
                "realized_score": realized_score,
                "oracle_score": oracle_score,
                "oracle_minus_realized_score": oracle_score - realized_score,
                "frames_where_oracle_better": int(
                    np.count_nonzero(oracle_errors < selected_errors)
                ),
                "dump": str(path),
            }
        )

    rows.sort(key=lambda row: (row["seed"], row["case"]))
    summary_path = OUT_DIR / "oracle_gap_all_seeds.json"
    summary_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    print(
        f"{'case':>4} {'seed':>6} {'frames':>6} {'realized':>8} {'oracle':>7} "
        f"{'recover':>7} {'gap':>9} {'better':>9}"
    )
    for row in rows:
        print(
            f"{row['case']:>4} {row['seed']:>6} {row['frames']:>6} "
            f"{row['realized_errors']:>8} {row['oracle_errors']:>7} "
            f"{row['recoverable_errors']:>7} "
            f"{row['oracle_minus_realized_score']:>9,.0f} "
            f"{row['frames_where_oracle_better']:>4}/{row['frames']:<4}"
        )
    print(f"wrote {summary_path}")

    gate_rows = []
    for name in ("gate_seed2024_31337.json", "gate_seed6060.json"):
        path = OUT_DIR / name
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        gate_rows.extend(
            {
                "seed": row["seed"],
                "case": row["case"],
                "changed": row["changed"],
                "gain": row["gain"],
                "gain_ci_95": row["gain_ci_95"],
                "gate_passed": row["gate_passed"],
                "source": name,
            }
            for row in data["results"]
            if row["changed"]
        )
    gate_path = OUT_DIR / "gate_changed_cases_summary.json"
    gate_path.write_text(json.dumps(gate_rows, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {gate_path}")


if __name__ == "__main__":
    main()
