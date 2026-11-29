#!/usr/bin/env python3
"""Fit an 8-parameter candidate scorer on disjoint training seed 911.

Score = exact_energy + trajectory_offset + w_mean * mean_abs_x + w_sat * sat_frac.
The scorer only chooses among the six already-run trajectories.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.special import expit

TOOLS = Path(__file__).resolve().parents[3] / "tools"
sys.path.insert(0, str(TOOLS))

import phase17_track_t as tt  # noqa: E402

ROOT = TOOLS.parent
CASES = (1, 4, 7, 10)
OUT_DIR = ROOT / "artifacts/phase19/candidate_scorer"


def load_case(case: int) -> dict[str, np.ndarray]:
    frames = tt.training_frames(case)
    path = OUT_DIR / f"dumps/dump_N{case}_s911_f{frames}.npz"
    with np.load(path) as data:
        return {
            "errors": data["errors"].astype(np.int64),
            "energy": data["energy"].astype(np.float64),
            "mean_abs": data["mean_abs"].astype(np.float64),
            "sat_frac": data["sat_frac"].astype(np.float64),
        }


def score_matrix(data: dict[str, np.ndarray], params: np.ndarray) -> np.ndarray:
    b = params[:6]
    w_mean, w_sat = params[6], params[7]
    return data["energy"] + b[None, :] + w_mean * data["mean_abs"] + w_sat * data["sat_frac"]


def selected_errors(data: dict[str, np.ndarray], params: np.ndarray) -> np.ndarray:
    chosen = np.argmin(score_matrix(data, params), axis=1)
    return data["errors"][np.arange(data["errors"].shape[0]), chosen]


def true_objective(data: dict[str, np.ndarray], params: np.ndarray) -> float:
    return float(selected_errors(data, params).sum())


def pairwise_start(data: dict[str, np.ndarray], scale: float) -> np.ndarray:
    errors = data["errors"]
    energy = data["energy"]
    mean_abs = data["mean_abs"]
    sat_frac = data["sat_frac"]
    frames, count = errors.shape

    rows: list[np.ndarray] = []
    consts: list[float] = []
    for frame in range(frames):
        for better in range(count):
            for worse in range(better + 1, count):
                if errors[frame, better] == errors[frame, worse]:
                    continue
                if errors[frame, better] > errors[frame, worse]:
                    better, worse = worse, better
                row = np.zeros(8, dtype=np.float64)
                row[better] = 1.0
                row[worse] = -1.0
                row[6] = mean_abs[frame, better] - mean_abs[frame, worse]
                row[7] = sat_frac[frame, better] - sat_frac[frame, worse]
                rows.append(row)
                consts.append(energy[frame, better] - energy[frame, worse])
    x = np.asarray(rows, dtype=np.float64)
    c = np.asarray(consts, dtype=np.float64)
    temperature = 0.5 * scale

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        margin = (c + x @ params) / temperature
        loss = np.logaddexp(0.0, margin)
        slope = expit(margin) / temperature
        grad = slope @ x
        return float(loss.sum()), grad

    bounds = [(-4.0 * scale, 4.0 * scale)] * 6 + [
        (-20.0 * scale, 20.0 * scale),
        (-20.0 * scale, 20.0 * scale),
    ]
    result = minimize(
        objective,
        np.zeros(8, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 1000},
    )
    return result.x


def fit_case(case: int) -> dict:
    data = load_case(case)
    scale = float(np.std(data["energy"]))
    bounds = [(-4.0 * scale, 4.0 * scale)] * 6 + [
        (-20.0 * scale, 20.0 * scale),
        (-20.0 * scale, 20.0 * scale),
    ]

    seeds = [pairwise_start(data, scale)]
    for i in range(3):
        seed = np.asarray([
            *(np.random.default_rng(911 + case + i).uniform(-2.0, 2.0, 6) * scale),
            *np.random.default_rng(912 + case + i).uniform(-10.0, 10.0, 2) * scale,
        ])
        seeds.append(seed)

    best_params = None
    best_errors = int(1 << 60)
    for run_index, seed in enumerate(seeds):
        result = differential_evolution(
            lambda params: true_objective(data, params),
            bounds=bounds,
            seed=911 + case + run_index,
            popsize=10,
            maxiter=40,
            tol=0.01,
            polish=False,
            init="sobol",
        )
        refined = minimize(
            lambda params: true_objective(data, params),
            result.x,
            method="Nelder-Mead",
            bounds=bounds,
            options={"maxiter": 4000, "xatol": 0.05, "fatol": 1.0},
        )
        for params in (seed, result.x, refined.x):
            errors = true_objective(data, params)
            if errors < best_errors:
                best_errors = int(errors)
                best_params = np.asarray(params, dtype=np.float64)
    if best_params is None:
        raise RuntimeError(f"case {case}: no fit")

    k = tt.dims(case)[1]
    exact_errors = int(data["errors"][np.arange(data["errors"].shape[0]), np.argmin(data["energy"], axis=1)].sum())
    oracle_errors = int(data["errors"].min(axis=1).sum())
    row = {
        "case": case,
        "seed": 911,
        "frames": int(data["errors"].shape[0]),
        "k": k,
        "energy_std": scale,
        "params": [float(value) for value in best_params],
        "exact_errors": exact_errors,
        "fitted_errors": best_errors,
        "oracle_errors": oracle_errors,
        "exact_score": tt.score(
            data["errors"][np.arange(data["errors"].shape[0]), np.argmin(data["energy"], axis=1)], k
        ),
        "fitted_score": tt.score(selected_errors(data, best_params), k),
        "oracle_score": tt.score(data["errors"].min(axis=1), k),
    }
    print(
        f"case {case:>2}: exact={exact_errors:>6} fitted={best_errors:>6} "
        f"oracle={oracle_errors:>6} score_gain={row['fitted_score'] - row['exact_score']:>8,.0f}",
        flush=True,
    )
    return row


def main() -> None:
    rows = [fit_case(case) for case in CASES]
    path = OUT_DIR / "scorer_params_seed911.json"
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
