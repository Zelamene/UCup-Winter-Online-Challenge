#!/usr/bin/env python3
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
data = json.loads((ROOT / "artifacts/phase20/energy_screen/energy_screen_results.json").read_text())
for case in data:
    print(f"case {case['case']}: candidates={case['candidate_count']} frames={case['total_frames']}")
    for row in case["top"][:10]:
        print(
            f"  #{row['rank']:>2} {row['knob']:<6} x{row['multiplier']:<5} "
            f"replace={row['replaced']} frac={row['improve_fraction']:.4f} "
            f"avg={row['average_reduction']:>7.2f} {row['spec']}"
        )
