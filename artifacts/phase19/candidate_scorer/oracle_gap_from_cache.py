#!/usr/bin/env python3
"""Compute K=6 oracle gap from existing seed-911 per-trajectory caches."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[3] / "tools"
sys.path.insert(0, str(TOOLS))

import phase17_cpp_eval as ce  # noqa: E402
import phase17_track_t as tt  # noqa: E402
import phase18_t4_shared_exact as t4  # noqa: E402

ROOT = TOOLS.parent
CASES = (1, 4, 7, 10)
SHARED_EXACT_EXE = {
    1: "N1_p18_t4_N1_d1f00e6a3ec4",
    4: "N4_p18_t4_N4_2fd62ae677ae",
    7: "N7_t4_N7_4c750a86a2e8",
    10: "N10_t4_N10_9ec970bb0e86",
}


def load_report(case: int) -> dict:
    path = ROOT / f"artifacts/phase18/case{case}_shared_exact_greedy.json"
    return json.loads(path.read_text(encoding="utf-8"))


def find_cache(case: int, frames: int, specs: list[str]) -> tuple[Path, str]:
    candidates = []
    for exe in sorted((ce.WORK).glob("*.exe")):
        path = tt.EvalCache(exe, case)._hards_path(911, frames, specs)
        if path.exists():
            candidates.append((path, exe.stem))
    wanted = SHARED_EXACT_EXE.get(case)
    if wanted:
        matches = [(path, stem) for path, stem in candidates if stem == wanted]
        if len(matches) != 1:
            raise RuntimeError(f"case {case}: expected shared-exact cache, got {candidates}")
        return matches[0]
    if len(candidates) != 1:
        raise RuntimeError(f"case {case}: expected one cache, got {candidates}")
    return candidates[0]


def main() -> None:
    out = []
    for case in CASES:
        report = load_report(case)
        frames = int(report["training_frames"])
        pool, _start, _label = t4.variants(case)
        pool_specs = [variant["spec"] for variant in pool]
        cache_path, exe_stem = find_cache(case, frames, pool_specs)

        trajectories = report["finalist"]["trajectories"]
        specs = [
            tt.spec_for(case, ce.clean_config(config)) for config in trajectories
        ]
        positions = []
        for spec in specs:
            if spec not in pool_specs:
                raise RuntimeError(f"case {case}: missing finalist spec {spec}")
            positions.append(pool_specs.index(spec))
        if ",".join(specs) != report["finalist"]["spec"]:
            raise RuntimeError(f"case {case}: spec mismatch")

        with np.load(cache_path) as stored:
            all_errors = stored["errors"]
            all_energies = stored["energies"]
        errors = np.asarray(all_errors[positions], dtype=np.int64)
        energies = np.asarray(all_energies[positions], dtype=np.float64)

        selected = tt.portfolio_from_hard_cache(
            errors, energies, list(range(len(positions)))
        )
        oracle = errors.min(axis=0)
        if int(selected.sum()) != int(report["finalist"]["training"]["training_errors"]):
            raise RuntimeError(
                f"case {case}: realized {selected.sum()} != reported "
                f"{report['finalist']['training']['training_errors']}"
            )

        k = tt.dims(case)[1]
        total = frames * k
        realized_score = tt.score(selected, k)
        oracle_score = tt.score(oracle, k)
        row = {
            "case": case,
            "seed": 911,
            "frames": frames,
            "k": k,
            "exe": exe_stem,
            "cache": str(cache_path),
            "positions": positions,
            "errors_per_trajectory": {
                str(index): int(value)
                for index, value in enumerate(errors.sum(axis=1))
            },
            "realized_errors": int(selected.sum()),
            "oracle_errors": int(oracle.sum()),
            "recoverable_errors": int(selected.sum() - oracle.sum()),
            "realized_ber": float(selected.sum() / total),
            "oracle_ber": float(oracle.sum() / total),
            "realized_score": realized_score,
            "oracle_score": oracle_score,
            "oracle_minus_realized_score": oracle_score - realized_score,
            "frames_where_oracle_better": int(np.count_nonzero(oracle < selected)),
        }
        out.append(row)
        print(
            f"case {case:>2}: realized={row['realized_errors']:>6} "
            f"oracle={row['oracle_errors']:>6} "
            f"gap={row['oracle_minus_realized_score']:>9,.0f} "
            f"frames_better={row['frames_where_oracle_better']:>4}/{frames}",
            flush=True,
        )

    result_path = ROOT / "artifacts/phase19/candidate_scorer/oracle_gap_seed911.json"
    result_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {result_path}")


if __name__ == "__main__":
    main()
