#!/usr/bin/env python3
"""Wave 1 case 2: greedy shared-exact on cached 48-variant K-spin pool.

Gate every K=2..6 finalist directly against accepted v21 Mode::Bsb case 2 on
identical frames.  v21 case 2 is unchanged from v19 but v21 itself is the
reference binary here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import phase17_cpp_eval as ce  # noqa: E402
import phase17_track_t as tt  # noqa: E402
from phase18_t4_shared_exact import kspin_clean, v21_baseline_errors  # noqa: E402

CASE = 2
K = 432
CACHE = ROOT / "artifacts/phase22/case2_wide_pool_seed911.npz"
OUT = ROOT / "artifacts/phase22/case2_wave1_kspin.json"
MIN_GAIN = 1500.0
GATE_SEEDS = (2024, 31337)
FRESH_SEED = 6060


def score(errors: np.ndarray) -> float:
    return tt.score(errors, K)


def greedy_cached(errors: np.ndarray, energies: np.ndarray, reference: np.ndarray, start: list[int]) -> tuple[list[list[int]], list[dict[str, Any]]]:
    baseline = score(reference)
    selected = list(start)
    selections: list[list[int]] = []
    history: list[dict[str, Any]] = []
    p = len(errors)

    def chosen_errors(sel: list[int]) -> np.ndarray:
        return tt.portfolio_from_hard_cache(errors, energies, sel)

    def record(added: int | None = None) -> None:
        err = chosen_errors(selected)
        selections.append(list(selected))
        history.append({
            "trajectory_count": len(selected),
            "selected_indices": list(selected),
            "training_gain": score(err) - baseline,
            "training_errors": int(err.sum()),
            "added_index": added,
        })

    record()
    while len(selected) < 6:
        trials = []
        for pos in range(p):
            if pos in selected:
                continue
            err = chosen_errors(selected + [pos])
            trials.append((score(err) - baseline, pos))
        if not trials:
            break
        _gain, pos = max(trials, key=lambda x: (x[0], -x[1]))
        selected.append(pos)
        record(pos)
    return selections, history


def main() -> None:
    with np.load(CACHE) as z:
        specs = [str(s) for s in z["specs"]]
        errors = np.asarray(z["errors"], dtype=np.int64)
        energies = np.asarray(z["energies"], dtype=np.float64)
        assert int(z["seed"]) == 911 and int(z["frames"]) == 300 and int(z["case"]) == CASE

    reference_train = v21_baseline_errors(CASE, 911, 300)
    selections, history = greedy_cached(errors, energies, reference_train, [0])

    v21_case = json.loads((ROOT / "submissions/v21/manifest.json").read_text(encoding="utf-8"))["cases"][CASE - 1]
    registry = tt.Registry(CASE)
    registry.configs = [kspin_clean(v21_case["trajectories"][0])]
    exe = tt.build_exe(CASE, registry, "p22_case2_wave1", selection_metric="shared_exact")
    cache = tt.EvalCache(exe, CASE)
    cache.selection_metric = "shared_exact"

    rows = []
    for k_count, selection, train in zip(range(2, 7), selections[1:], history[1:], strict=True):
        spec = ",".join(specs[i] for i in selection)
        seed_rows = []
        for seed in GATE_SEEDS:
            cand, energy = cache.hards(seed, 1000, [specs[i] for i in selection])
            # Rebuild full portfolio from per-trajectory cache entries.
            per = np.stack([cand[specs[i]] for i in selection])
            en = np.stack([energy[specs[i]] for i in selection])
            cand_err = tt.portfolio_from_hard_cache(per, en, list(range(len(selection))))
            reference = v21_baseline_errors(CASE, seed, 1000)
            cmp = tt.compare(cand_err, reference, K)
            seed_rows.append({"seed": seed, "frames": 1000, **cmp})
        cand_f, energy_f = cache.hards(FRESH_SEED, 300, [specs[i] for i in selection])
        per = np.stack([cand_f[specs[i]] for i in selection])
        en = np.stack([energy_f[specs[i]] for i in selection])
        fresh_err = tt.portfolio_from_hard_cache(per, en, list(range(len(selection))))
        fresh = tt.compare(fresh_err, v21_baseline_errors(CASE, FRESH_SEED, 300), K)
        fresh["seed"] = FRESH_SEED
        fresh["frames"] = 300
        passed = all(r["gain"] >= MIN_GAIN and r["gain_ci_95"][0] > 0.0 for r in seed_rows) and fresh["gain"] > 0.0 and fresh["gain_ci_95"][0] > 0.0
        rows.append({
            "trajectory_count": k_count,
            "mode": "kspin",
            "selected_indices": selection,
            "specs": [specs[i] for i in selection],
            "training": train,
            "gate_seeds": seed_rows,
            "fresh_seed": fresh,
            "gate_passed": bool(passed),
        })

    payload = {
        "case": CASE,
        "baseline": "accepted v21 Mode::Bsb case 2",
        "reference_binary": str(ROOT / "submissions/v21/submission.cpp"),
        "candidate_pool": str(CACHE),
        "pool_size": len(specs),
        "train_seed": 911,
        "train_frames": 300,
        "gate_seeds": list(GATE_SEEDS),
        "fresh_seed": FRESH_SEED,
        "min_gain": MIN_GAIN,
        "k_counts": list(range(2, 7)),
        "any_pass": any(r["gate_passed"] for r in rows),
        "results": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} any_pass={payload['any_pass']}")


if __name__ == "__main__":
    main()
