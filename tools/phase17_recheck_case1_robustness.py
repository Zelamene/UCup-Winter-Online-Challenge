#!/usr/bin/env python3
"""Recheck case-1 finalists at all SNR offsets with distinct cached inputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import phase17_cpp_eval as ce  # noqa: E402
import phase17_track_t as tt  # noqa: E402
from phase17_case1_fresh_search import SNR_OFFSETS, robustness_report  # noqa: E402

ARTIFACTS = TOOLS_DIR.parent / "artifacts" / "phase17"


def main() -> None:
    source = ARTIFACTS / "case1_fresh_search.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    _n, k, base_snr = tt.dims(1)
    exe = tt.build_exe(1, tt.Registry(1), "case1_robust_recheck")

    rechecked = []
    for row in payload["finalists"]:
        reports = [
            robustness_report(exe, row["specs"], offset, float(base_snr), int(k))
            for offset in SNR_OFFSETS
        ]
        if not all(item["passed"] for item in reports):
            continue
        updated = dict(row)
        updated["robustness"] = reports
        rechecked.append(updated)

    rechecked.sort(key=lambda item: item["minimum_gain"], reverse=True)
    out = ARTIFACTS / "case1_fresh_search_rechecked.json"
    result = dict(payload)
    result["finalist_count"] = len(rechecked)
    result["finalists"] = rechecked
    tt.write_json(out, result)
    print(f"Saved {out}")
    print(f"finalists={len(rechecked)}")
    for row in rechecked[:5]:
        print(
            f"names={row['names']} flags={row['flags']} "
            f"fresh={row['fresh']['gain']:+.1f} "
            f"gate={[round(item['gain'], 1) for item in row['gate_seeds']]} "
            f"robust={[round(item['gain'], 1) for item in row['robustness']]}"
        )


if __name__ == "__main__":
    main()
