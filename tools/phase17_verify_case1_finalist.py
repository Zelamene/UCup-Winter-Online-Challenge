#!/usr/bin/env python3
"""Verify the selected case-1 finalist with the normal portfolio decoder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import phase15_common as pc  # noqa: E402
import phase17_cpp_eval as ce  # noqa: E402
import phase17_track_t as tt  # noqa: E402
from phase17_case1_fresh_search import FRESH_SEED, GATE_SEEDS, SNR_OFFSETS  # noqa: E402

ARTIFACTS = TOOLS_DIR.parent / "artifacts" / "phase17"


def main() -> None:
    search_path = ARTIFACTS / "case1_fresh_search_rechecked.json"
    if not search_path.exists():
        search_path = ARTIFACTS / "case1_fresh_search.json"
    chosen = json.loads(search_path.read_text(encoding="utf-8"))["finalists"][0]
    specs = chosen["specs"]
    chosen_spec = ",".join(specs)
    n, k, base_snr = tt.dims(1)

    exe = tt.build_exe(1, tt.Registry(1), "case1_finalist_verify")
    cache = tt.EvalCache(exe, 1)
    checks = []

    for seed, frames in [(seed, 1000) for seed in GATE_SEEDS] + [(FRESH_SEED, 300)]:
        normal = cache.errors(seed, frames, [chosen_spec, "0"])
        hard_errors, hard_energies = cache.hards(seed, frames, specs)
        e_mat = np.stack([hard_errors[spec] for spec in specs])
        n_mat = np.stack([hard_energies[spec] for spec in specs])
        from_hards = tt.portfolio_from_hard_cache(e_mat, n_mat, list(range(len(specs))))
        baseline = tt.baseline_errors(1, seed, frames)
        checks.append({
            "check": f"seed_{seed}_f{frames}",
            "portfolio_match": bool(np.array_equal(normal[chosen_spec], from_hards)),
            "baseline_match": bool(np.array_equal(normal["0"], baseline)),
            "gain": round(float(tt.score(normal[chosen_spec], k) - tt.score(baseline, k)), 1),
        })

    for offset in SNR_OFFSETS:
        input_path = ce.prepare_input(1, FRESH_SEED, 100, snr=float(base_snr) + offset)
        normal = ce.evaluate(exe, input_path, [chosen_spec, "0"])
        hard_errors, hard_energies = ce.evaluate_hards(exe, input_path, specs)
        e_mat = np.stack(hard_errors)
        n_mat = np.stack(hard_energies)
        from_hards = tt.portfolio_from_hard_cache(e_mat, n_mat, list(range(len(specs))))
        checks.append({
            "check": f"snr_offset_{offset:+.1f}",
            "portfolio_match": bool(np.array_equal(normal[0], from_hards)),
            "gain": round(float(tt.score(normal[0], k) - tt.score(normal[1], k)), 1),
        })

    payload = {
        "names": chosen["names"],
        "flags": chosen["flags"],
        "specs": specs,
        "checks": checks,
        "all_match": all(
            row["portfolio_match"] and row.get("baseline_match", True) for row in checks
        ),
    }
    out = ARTIFACTS / "case1_finalist_verification.json"
    tt.write_json(out, payload)
    print(f"Saved {out}")
    for row in checks:
        print(row)
    if not payload["all_match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
