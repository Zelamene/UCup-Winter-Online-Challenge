#!/usr/bin/env python3
"""Compare official v21 per-case scores with nominal local bench predictions."""

from __future__ import annotations

import collections
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

judge = json.loads((ROOT / "submissions/v21/judge_result.json").read_text())
gate = json.loads(
    (ROOT / "artifacts/phase18/final_v21/v20_gate_1000.json").read_text()
)["results"]

totals = collections.defaultdict(lambda: [0, 0])
for row in gate:
    totals[row["case"]][0] += row["candidate_errors"]
    totals[row["case"]][1] += row["frames"] * row["k"]
pred = {
    case: -100_000.0 * math.log10(errors / bits)
    for case, (errors, bits) in totals.items()
}

print(f"{'case':>4} {'judge':>9} {'bench':>9} {'delta':>9}")
for row in judge["per_case"]:
    case = row["case"]
    score = row["score"]
    print(f"{case:>4} {score:>9,} {pred[case]:>9,.0f} {score - pred[case]:>+9,.0f}")
