#!/usr/bin/env python3
"""Phase 17 T5: tune per-trajectory energy_lambda on case 7.

T4 showed that K=4..6 additions at ``energy_lambda=1`` are inert under exact
energy selection, even though the oracle across the pool is +16,632 on seed 911.
This bounded probe keeps the accepted v20/v19 start, shortlists variants that can
strictly beat that portfolio on training frames, and tries six energy_lambda
multipliers with both ``select_unclipped`` flags.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import phase17_track_t as tt  # noqa: E402
import phase17_track_t4_case7 as t4  # noqa: E402

INDEX = 7
OUT_DIR = tt.ARTIFACTS / "track_t5"
LAMBDA_MULTIPLIERS = (0.25, 0.5, 0.75, 1.25, 1.5, 2.0)
SHORTLIST = 12
MIN_REQUIRED_GAIN = 1500.0


def add_lambda_variants(
    base_pool: list[dict[str, Any]],
    positions: list[int],
) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []
    for position in positions:
        source = base_pool[position]
        for multiplier in LAMBDA_MULTIPLIERS:
            config = dict(source["config"])
            config["energy_lambda"] = float(config["energy_lambda"]) * float(multiplier)
            variants.append({
                "name": f"{source['name']}_lam{multiplier:g}",
                "config": config,
                "flag": int(source["flag"]),
                "spec": tt.spec_for(INDEX, config),
                "source_position": int(position),
                "lambda_multiplier": float(multiplier),
            })
    return variants


def select_shortlist(
    base_pool: list[dict[str, Any]],
    start: list[int],
    errors: np.ndarray,
    energies: np.ndarray,
) -> list[int]:
    base_errors = tt.portfolio_from_hard_cache(errors, energies, start)
    scored: list[tuple[int, int, int]] = []
    for position in range(len(base_pool)):
        if position in start:
            continue
        reduction = int(np.maximum(base_errors - errors[position], 0).sum())
        better_frames = int((errors[position] < base_errors).sum())
        scored.append((reduction, better_frames, position))
    scored.sort(key=lambda item: (item[0], item[1], -item[2]), reverse=True)
    return [position for _reduction, _frames, position in scored[:SHORTLIST]]


def greedy_additions(
    cache: tt.EvalCache,
    pool: list[dict[str, Any]],
    start: list[int],
    frames: int,
) -> tuple[list[list[int]], list[dict[str, Any]]]:
    k = tt.dims(INDEX)[1]
    baseline = tt.baseline_errors(INDEX, tt.TRAIN_SEED, frames)
    baseline_score = tt.score(baseline, k)
    errors, energies = cache.hards(
        tt.TRAIN_SEED, frames, [variant["spec"] for variant in pool]
    )
    errors_matrix = np.stack([errors[variant["spec"]] for variant in pool])
    energies_matrix = np.stack([energies[variant["spec"]] for variant in pool])

    selected = list(start)
    selections: list[list[int]] = []
    history: list[dict[str, Any]] = []

    def record(added: dict[str, Any] | None = None) -> None:
        chosen = [pool[position] for position in selected]
        chosen_errors = tt.portfolio_from_hard_cache(
            errors_matrix, energies_matrix, selected
        )
        gain = tt.score(chosen_errors, k) - baseline_score
        selections.append(list(selected))
        row: dict[str, Any] = {
            "trajectory_count": len(selected),
            "selected": [item["name"] for item in chosen],
            "lambda_multipliers": [item.get("lambda_multiplier", 1.0) for item in chosen],
            "select_unclipped": [item["flag"] for item in chosen],
            "training_gain": float(gain),
            "training_errors": int(chosen_errors.sum()),
        }
        if added is not None:
            row["added"] = added["name"]
            row["added_lambda_multiplier"] = added.get("lambda_multiplier", 1.0)
            row["added_select_unclipped"] = added["flag"]
        history.append(row)
        print(
            f"T5 case {INDEX}: K={len(selected)} "
            f"{(added or {}).get('name', 'start')} train gain {gain:+.1f}",
            flush=True,
        )

    record()
    while len(selected) < 6:
        trials: list[tuple[float, int, np.ndarray]] = []
        for position in range(len(pool)):
            if position in selected:
                continue
            trial = selected + [position]
            trial_errors = tt.portfolio_from_hard_cache(
                errors_matrix, energies_matrix, trial
            )
            gain = tt.score(trial_errors, k) - baseline_score
            trials.append((float(gain), position, trial_errors))
        if not trials:
            break
        gain, position, _errors = max(trials, key=lambda item: (item[0], -item[1]))
        added = pool[position]
        selected.append(position)
        record(added)
    return selections, history


def gate(
    cache: tt.EvalCache,
    pool: list[dict[str, Any]],
    selections: list[list[int]],
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    k = tt.dims(INDEX)[1]
    base_configs = [pool[position]["config"] for position in selections[0]]
    base_spec = tt.portfolio_spec(INDEX, base_configs)
    rows: list[dict[str, Any]] = []

    for selection, train_history in zip(selections, history):
        chosen = [pool[position] for position in selection]
        spec = tt.portfolio_spec(INDEX, [item["config"] for item in chosen])
        seed_rows: list[dict[str, Any]] = []
        for seed in tt.GATE_SEEDS:
            errors = cache.errors(seed, 1000, [spec, base_spec])
            report = tt.compare(errors[spec], errors[base_spec], k)
            seed_rows.append({
                "seed": int(seed), "frames": 1000, **report,
                "v19": tt.v19_report(INDEX, seed, errors[spec]),
            })
            print(
                f"T5 case {INDEX} K={len(selection)} s{seed}: vs v20 "
                f"{report['gain']:+.1f} CI=[{report['gain_ci_95'][0]:+.1f},"
                f"{report['gain_ci_95'][1]:+.1f}]",
                flush=True,
            )
        errors = cache.errors(tt.FRESH_SEED, 300, [spec, base_spec])
        fresh = tt.compare(errors[spec], errors[base_spec], k)
        fresh["seed"] = int(tt.FRESH_SEED)
        fresh["frames"] = 300
        fresh["v19"] = tt.v19_report(INDEX, tt.FRESH_SEED, errors[spec])
        print(
            f"T5 case {INDEX} K={len(selection)} s{tt.FRESH_SEED}: vs v20 "
            f"{fresh['gain']:+.1f} CI=[{fresh['gain_ci_95'][0]:+.1f},"
            f"{fresh['gain_ci_95'][1]:+.1f}]",
            flush=True,
        )
        passed = all(
            row["gain"] >= MIN_REQUIRED_GAIN and row["gain_ci_95"][0] > 0.0
            for row in seed_rows
        ) and fresh["gain"] > 0.0 and fresh["gain_ci_95"][0] > 0.0
        rows.append({
            "trajectory_count": len(selection),
            "selected": [item["name"] for item in chosen],
            "lambda_multipliers": [item.get("lambda_multiplier", 1.0) for item in chosen],
            "select_unclipped": [item["flag"] for item in chosen],
            "trajectories": [item["config"] for item in chosen],
            "spec": spec,
            "training": train_history,
            "gate_seeds": seed_rows,
            "fresh_seed": fresh,
            "gate_passed": bool(passed),
        })

    eligible = [row for row in rows if row["gate_passed"]]
    finalist = max(
        eligible,
        key=lambda row: (
            min(item["gain"] for item in row["gate_seeds"]),
            sum(item["gain"] for item in row["gate_seeds"]),
            row["fresh_seed"]["gain"],
            row["trajectory_count"],
        ),
    ) if eligible else None
    return {
        "case": INDEX,
        "baseline": "accepted v20/v19 case-7 portfolio",
        "training_seed": tt.TRAIN_SEED,
        "training_frames": tt.training_frames(INDEX),
        "lambda_multipliers": list(LAMBDA_MULTIPLIERS),
        "shortlist_size": SHORTLIST,
        "gate_rule": (
            f">= {MIN_REQUIRED_GAIN:+.0f} vs v20 on 2024/31337 at 1000 frames "
            "with 1000-resample CI low > 0, positive gain and CI low on 6060/300"
        ),
        "base_spec": base_spec,
        "base_configs": base_configs,
        "candidate_count": len(pool),
        "results": rows,
        "finalist": finalist,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=tt.training_frames(INDEX))
    parser.add_argument("--out", type=Path, default=OUT_DIR / "greedy_lambda_N7.json")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_pool, start = t4.variants()
    exe = tt.build_exe(INDEX, tt.Registry(INDEX), "t4_N7")
    cache = tt.EvalCache(exe, INDEX)
    base_specs = [variant["spec"] for variant in base_pool]
    errors, energies = cache.hards(tt.TRAIN_SEED, args.frames, base_specs)
    shortlist = select_shortlist(
        base_pool, start,
        np.stack([errors[spec] for spec in base_specs]),
        np.stack([energies[spec] for spec in base_specs]),
    )
    print(
        f"T5 case {INDEX}: shortlist "
        + ", ".join(base_pool[position]["name"] for position in shortlist),
        flush=True,
    )
    pool = list(base_pool)
    pool.extend(add_lambda_variants(base_pool, start + shortlist))
    print(f"T5 case {INDEX}: {len(pool)} variants; v20 start {start}", flush=True)

    selections, history = greedy_additions(cache, pool, start, args.frames)
    report = gate(cache, pool, selections, history)
    tt.write_json(args.out, report)
    print(
        f"Saved {args.out}; finalist="
        + (f"K={report['finalist']['trajectory_count']}" if report["finalist"] else "none"),
        flush=True,
    )


if __name__ == "__main__":
    main()
