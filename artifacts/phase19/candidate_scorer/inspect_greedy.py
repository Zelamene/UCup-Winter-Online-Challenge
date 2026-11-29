#!/usr/bin/env python3
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for case in (1, 4, 7, 10):
    p = ROOT / f"artifacts/phase18/case{case}_shared_exact_greedy.json"
    d = json.loads(p.read_text())
    print(case, sorted(d.keys()))
    for k, v in d.items():
        if isinstance(v, list):
            print(" ", k, "len", len(v), "first", repr(v[0])[:160] if v else None)
        elif isinstance(v, dict):
            print(" ", k, "keys", sorted(v.keys()))
