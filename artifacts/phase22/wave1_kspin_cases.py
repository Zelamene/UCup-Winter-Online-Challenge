#!/usr/bin/env python3
"""Wave 1 cases 5/8/11: wide K-spin pools + shared-exact K=2..6 gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import phase17_track_t as tt  # noqa: E402
from phase18_t4_shared_exact import kspin_clean, v21_baseline_errors  # noqa: E402

CASES = (5, 8, 11)
OUT_DIR = ROOT / "artifacts/phase22"
MIN_GAIN = 1500.0
GATE_SEEDS = (2024, 31337)
FRESH_SEED = 6060
TRAIN_SEED = 911
MULTIPLIERS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
JOINTS = (0, 1)
PAIR_GAMMAS = (0.0, 0.02, 0.05, 0.1)


def v21_case(index: int) -> dict[str, Any]:
    return json.loads((ROOT / "submissions/v21/manifest.json").read_text(encoding="utf-8"))["cases"][index - 1]


def pool_for(index: int) -> list[dict[str, Any]]:
    base = kspin_clean(v21_case(index)["trajectories"][0])
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(cfg: dict[str, Any], name: str) -> None:
        cleaned = kspin_clean(cfg)
        key = tt.config_key(cleaned)
        if key in seen:
            return
        seen.add(key)
        pool.append({**cleaned, "name": name})

    add(base, "v21_base")
    for param in ("tau", "dt", "clip", "g", "beta", "pair_gamma"):
        start = float(base.get(param, 0.0 if param == "pair_gamma" else 1.0))
        values = list(PAIR_GAMMAS) if param == "pair_gamma" else [start * m for m in MULTIPLIERS]
        for value in values:
            for joint in JOINTS:
                cfg = dict(base)
                cfg[param] = value
                cfg["joint_pairs"] = joint
                add(cfg, f"{param}_{value:g}_j{joint}")
    return pool


def portfolio(errors: np.ndarray, energies: np.ndarray, sel: list[int]) -> np.ndarray:
    return tt.portfolio_from_hard_cache(errors, energies, sel)


def run_case(index: int) -> dict[str, Any]:
    case = v21_case(index)
    k = int(case["k"])
    pool = pool_for(index)
    registry = tt.Registry(index)
    registry.configs = [kspin_clean(case["trajectories"][0])]
    exe = tt.build_exe(index, registry, f"p22_case{index}_wide", selection_metric="shared_exact")
    cache = tt.EvalCache(exe, index)
    cache.selection_metric = "shared_exact"
    specs = [tt.spec_for(index, {kk: vv for kk, vv in cfg.items() if kk != "name"}) for cfg in pool]
    train_frames = tt.training_frames(index)
    errors_d, energies_d = cache.hards(TRAIN_SEED, train_frames, specs)
    errors = np.stack([errors_d[s] for s in specs])
    energies = np.stack([energies_d[s] for s in specs])

    cache_path = OUT_DIR / f"case{index}_kspin_wide_pool_seed911.npz"
    np.savez(cache_path, specs=np.array(specs), errors=errors, energies=energies,
             seed=np.int64(TRAIN_SEED), frames=np.int64(train_frames), case=np.int64(index))

    reference_train = v21_baseline_errors(index, TRAIN_SEED, train_frames)
    baseline = tt.score(reference_train, k)
    selected = [0]
    selections: list[list[int]] = []
    history: list[dict[str, Any]] = []

    def score_sel(sel: list[int]) -> float:
        return tt.score(portfolio(errors, energies, sel), k)

    def record(added: int | None = None) -> None:
        err = portfolio(errors, energies, selected)
        selections.append(list(selected))
        history.append({
            "trajectory_count": len(selected),
            "selected_indices": list(selected),
            "training_gain": score_sel(selected) - baseline,
            "training_errors": int(err.sum()),
            "added_index": added,
        })

    record()
    while len(selected) < 6:
        trials = [(score_sel(selected + [pos]) - baseline, pos) for pos in range(len(specs)) if pos not in selected]
        _gain, pos = max(trials, key=lambda x: (x[0], -x[1]))
        selected.append(pos)
        record(pos)

    rows = []
    for k_count, sel, train in zip(range(2, 7), selections[1:], history[1:], strict=True):
        specs_sel = [specs[i] for i in sel]
        seed_rows = []
        for seed in GATE_SEEDS:
            cand, en = cache.hards(seed, 1000, specs_sel)
            per = np.stack([cand[s] for s in specs_sel])
            energy = np.stack([en[s] for s in specs_sel])
            err = portfolio(per, energy, list(range(len(specs_sel))))
            cmp = tt.compare(err, v21_baseline_errors(index, seed, 1000), k)
            seed_rows.append({"seed": seed, "frames": 1000, **cmp})
        cand, en = cache.hards(FRESH_SEED, 300, specs_sel)
        per = np.stack([cand[s] for s in specs_sel])
        energy = np.stack([en[s] for s in specs_sel])
        err = portfolio(per, energy, list(range(len(specs_sel))))
        fresh = tt.compare(err, v21_baseline_errors(index, FRESH_SEED, 300), k)
        fresh["seed"] = FRESH_SEED
        fresh["frames"] = 300
        passed = all(r["gain"] >= MIN_GAIN and r["gain_ci_95"][0] > 0.0 for r in seed_rows) and fresh["gain"] > 0.0 and fresh["gain_ci_95"][0] > 0.0
        rows.append({
            "trajectory_count": k_count,
            "mode": "kspin",
            "selected_indices": sel,
            "specs": specs_sel,
            "training": train,
            "gate_seeds": seed_rows,
            "fresh_seed": fresh,
            "gate_passed": bool(passed),
        })

    return {
        "case": index,
        "mode": "kspin",
        "baseline": "accepted v21",
        "pool_size": len(pool),
        "cached_specs": len(specs),
        "cache": str(cache_path),
        "k_counts": list(range(2, 7)),
        "any_pass": any(r["gate_passed"] for r in rows),
        "results": rows,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = []
    for index in CASES:
        pool_path = OUT_DIR / f"case{index}_kspin_wide_pool.json"
        pool_path.write_text(json.dumps(pool_for(index), indent=2) + "\n", encoding="utf-8")
        result = run_case(index)
        out = OUT_DIR / f"case{index}_kspin_wide_pool_result.json"
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        outputs.append(out)
        print(f"case {index}: pool={result['pool_size']} any_pass={result['any_pass']} wrote {out}", flush=True)
    summary = OUT_DIR / "wave1_kspin_cases_summary.json"
    summary.write_text(json.dumps({"cases": list(CASES), "outputs": [str(p) for p in outputs]}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
