#!/usr/bin/env python3
"""Wave 1: Mode::Bsb 6-trajectory shared-exact portfolios.

Cases: Case 2 plus R=3/4 cases 3, 6, 9, 12.  Candidate pool mixes
tau/xi/lambd/delta/dt/beta/parity_scale/joint_pairs and gates K=2..6 directly
against accepted v21 on identical frames.  QAIA-only, no BP re-enabling.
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

import phase15_common as pc  # noqa: E402
import phase17_cpp_eval as ce  # noqa: E402
import phase17_track_t as tt  # noqa: E402
from baseline_cache import cache_path  # noqa: E402
from phase18_t4_shared_exact import v21_baseline_errors  # noqa: E402

CASES = (2, 3, 6, 9, 12)
MIN_GAIN = 1500.0
GATE_SEEDS = (2024, 31337)
FRESH_SEED = 6060
TRAIN_SEED = 911
OUT_DIR = ROOT / "artifacts/phase22"

MULTIPLIERS = (0.75, 1.0, 1.25)
PAIR_GAMMAS = (0.0, 0.1)
JOINTS = (0, 1)


def v21_case(index: int) -> dict[str, Any]:
    return json.loads((ROOT / "submissions/v21/manifest.json").read_text(encoding="utf-8"))["cases"][index - 1]


def base_config(index: int) -> dict[str, Any]:
    case = v21_case(index)
    traj = dict(case["trajectories"][0])
    traj.setdefault("lambd", 1.0)
    traj.setdefault("parity_scale", 1.0)
    traj.setdefault("pair_gamma", 0.0)
    traj.setdefault("pair_scale", 1.0)
    traj.setdefault("joint_pairs", 0)
    traj.setdefault("select_unclipped", 0)
    traj["mode"] = "bsb"
    return traj


def wide_bsb_pool(index: int) -> list[dict[str, Any]]:
    base = base_config(index)
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(cfg: dict[str, Any], name: str) -> None:
        cleaned = {k: cfg.get(k, base.get(k)) for k in (
            "tau", "xi", "lambd", "delta", "dt", "beta", "parity_scale",
            "joint_pairs", "pair_gamma", "pair_scale", "select_unclipped", "mode",
        )}
        cleaned["mode"] = "bsb"
        key = json.dumps(cleaned, sort_keys=True)
        if key in seen:
            return
        seen.add(key)
        pool.append({**cleaned, "name": name})

    add(base, "v21_base")
    for param in ("tau", "xi", "lambd", "delta", "dt", "beta", "parity_scale"):
        start = float(base[param])
        for mult in MULTIPLIERS:
            for joint in JOINTS:
                cfg = dict(base)
                cfg[param] = start * mult
                cfg["joint_pairs"] = joint
                add(cfg, f"{param}_{mult:g}_j{joint}")
    for pair_gamma in PAIR_GAMMAS:
        for joint in JOINTS:
            cfg = dict(base)
            cfg["pair_gamma"] = pair_gamma
            cfg["joint_pairs"] = joint
            add(cfg, f"pair_gamma_{pair_gamma:g}_j{joint}")
    return pool


def workspace(index: int, seed: int, frames: int) -> pc.CaseWorkspace:
    case = v21_case(index)
    n, k, snr = int(case["n"]), int(case["k"]), float(case["snr"])
    cached = int(np.load(cache_path(ce.V19_CACHE, n, k, seed)).size)
    if not 1 <= frames <= cached:
        raise ValueError(f"case {index} seed {seed}: requested {frames}, cached {cached}")
    return pc.CaseWorkspace(
        n=n, k=k, seed=seed, frames=cached, snr=snr,
        cache_dir=ce.V19_CACHE, frame_slice=frames,
    )


def decode_one(ws: pc.CaseWorkspace, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hard = pc.decode_hard(ws, cfg)
    joint = int(cfg.get("joint_pairs", 0))
    energy = pc.shared_exact_energy(ws, hard, joint)
    errors = pc.per_frame_errors(hard, ws.case).astype(np.int64)
    return hard, energy, errors


def portfolio_from_per(errors: np.ndarray, energies: np.ndarray, sel: list[int]) -> np.ndarray:
    pos = np.asarray(sel, dtype=np.int64)
    choice = energies[pos].argmin(axis=0)
    return errors[pos[choice], np.arange(errors.shape[1])]


def run_case(index: int) -> dict[str, Any]:
    case = v21_case(index)
    k = int(case["k"])
    pool = wide_bsb_pool(index)
    train_ws = workspace(index, TRAIN_SEED, tt.training_frames(index))
    per_errors = []
    per_energies = []
    for cfg in pool:
        _h, e, err = decode_one(train_ws, cfg)
        per_errors.append(err)
        per_energies.append(e)
    errors = np.stack(per_errors)
    energies = np.stack(per_energies)
    reference_train = v21_baseline_errors(index, TRAIN_SEED, len(errors[0]))
    baseline = tt.score(reference_train, k)

    def score_sel(sel: list[int]) -> float:
        return tt.score(portfolio_from_per(errors, energies, sel), k)

    selected = [0]
    selections: list[list[int]] = []
    history: list[dict[str, Any]] = []

    def record(added: int | None = None) -> None:
        err = portfolio_from_per(errors, energies, selected)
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
        trials = []
        for pos in range(len(pool)):
            if pos in selected:
                continue
            trials.append((score_sel(selected + [pos]) - baseline, pos))
        _gain, pos = max(trials, key=lambda x: (x[0], -x[1]))
        selected.append(pos)
        record(pos)

    rows = []
    for k_count, sel, train in zip(range(2, 7), selections[1:], history[1:], strict=True):
        cfgs = [pool[i] for i in sel]
        seed_rows = []
        for seed in GATE_SEEDS:
            ws = workspace(index, seed, 1000)
            per = [decode_one(ws, cfg) for cfg in cfgs]
            err = portfolio_from_per(np.stack([p[2] for p in per]), np.stack([p[1] for p in per]), list(range(len(cfgs))))
            cmp = tt.compare(err, v21_baseline_errors(index, seed, 1000), k)
            seed_rows.append({"seed": seed, "frames": 1000, **cmp})
        ws = workspace(index, FRESH_SEED, 300)
        per = [decode_one(ws, cfg) for cfg in cfgs]
        err = portfolio_from_per(np.stack([p[2] for p in per]), np.stack([p[1] for p in per]), list(range(len(cfgs))))
        fresh = tt.compare(err, v21_baseline_errors(index, FRESH_SEED, 300), k)
        fresh["seed"] = FRESH_SEED
        fresh["frames"] = 300
        passed = all(r["gain"] >= MIN_GAIN and r["gain_ci_95"][0] > 0.0 for r in seed_rows) and fresh["gain"] > 0.0 and fresh["gain_ci_95"][0] > 0.0
        rows.append({
            "trajectory_count": k_count,
            "mode": "bsb",
            "selected_indices": sel,
            "trajectories": cfgs,
            "training": train,
            "gate_seeds": seed_rows,
            "fresh_seed": fresh,
            "gate_passed": bool(passed),
        })

    return {
        "case": index,
        "mode": "bsb",
        "baseline": "accepted v21",
        "pool_size": len(pool),
        "k_counts": list(range(2, 7)),
        "any_pass": any(r["gate_passed"] for r in rows),
        "results": rows,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = []
    for index in CASES:
        pool = wide_bsb_pool(index)
        pool_path = OUT_DIR / f"case{index}_bsb_wide_pool_configs.json"
        pool_path.write_text(json.dumps(pool, indent=2) + "\n", encoding="utf-8")
        result = run_case(index)
        out = OUT_DIR / f"case{index}_bsb_wide_pool.json"
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        outputs.append(out)
        print(f"case {index}: pool={len(pool)} any_pass={result['any_pass']} wrote {out}", flush=True)
    summary = OUT_DIR / "wave1_bsb_portfolio_summary.json"
    summary.write_text(json.dumps({"cases": CASES, "outputs": [str(p) for p in outputs]}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
