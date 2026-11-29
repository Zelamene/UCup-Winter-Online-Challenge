#!/usr/bin/env python3
"""Phase 17 T4: force case-10 portfolios to six trajectories.

T3 stopped after two trajectories because the next greedy addition was below
its +500 training-gain minimum.  This bounded follow-up starts from the accepted
v20 case-10 portfolio, tries every T3 candidate with both ``select_unclipped``
flags, greedily adds one trajectory at a time up to six, and gates every K
against the exact v20 case-10 decoder on the same frames.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import phase17_track_t as tt  # noqa: E402
import phase17_cpp_eval as ce  # noqa: E402

INDEX = 10
V20_CONFIGS = tt.ROOT / "artifacts" / "phase17" / "v20_rt_configs.json"
OUT_DIR = tt.ARTIFACTS / "track_t4"
MIN_REQUIRED_GAIN = 1500.0


def variants() -> tuple[list[dict[str, Any]], list[int]]:
    """Return unique candidate variants and the accepted v20 starting positions."""
    raw: list[dict[str, Any]] = []

    def add(config: dict[str, Any], name: str, accepted_flag: int | None = None) -> None:
        for flag in (0, 1):
            cleaned = ce.clean_config(config)
            cleaned["select_unclipped"] = flag
            raw.append({
                "name": name,
                "config": cleaned,
                "flag": flag,
                "start": accepted_flag is not None and flag == int(accepted_flag),
            })

    v20 = json.loads(V20_CONFIGS.read_text(encoding="utf-8"))[str(INDEX)]
    for position, trajectory in enumerate(v20["trajectories"]):
        cleaned = ce.clean_config(trajectory)
        add(cleaned, f"v20_traj{position}", int(cleaned["select_unclipped"]))
    for candidate in tt.t3_candidates(INDEX):
        add(ce.clean_config(candidate), str(candidate["name"]))

    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    start: list[int] = []
    for item in raw:
        config = ce.clean_config(item["config"])
        config["select_unclipped"] = int(item["flag"])
        key = tt.config_key(config)
        if key in seen:
            continue
        seen.add(key)
        spec = tt.spec_for(INDEX, config)
        variant = {
            "name": f"{item['name']}_u{item['flag']}",
            "config": config,
            "flag": int(item["flag"]),
            "spec": spec,
        }
        position = len(unique)
        unique.append(variant)
        if item["start"]:
            start.append(position)
    if len(start) != 2:
        raise RuntimeError(f"expected two v20 trajectories, got {start}")
    return unique, start


def greedy_additions(
    cache: tt.EvalCache,
    pool: list[dict[str, Any]],
    start: list[int],
    frames: int,
    reference_errors: np.ndarray,
) -> tuple[list[list[int]], list[dict[str, Any]]]:
    k = tt.dims(INDEX)[1]
    baseline_score = tt.score(reference_errors, k)

    errors, energies = cache.hards(
        tt.TRAIN_SEED, frames, [variant["spec"] for variant in pool]
    )
    errors_matrix = np.stack([errors[variant["spec"]] for variant in pool])
    energies_matrix = np.stack([energies[variant["spec"]] for variant in pool])

    selected = list(start)
    history: list[dict[str, Any]] = []
    selections: list[list[int]] = []

    def record(next_name: str | None = None, next_flag: int | None = None) -> None:
        chosen = [pool[position] for position in selected]
        chosen_errors = tt.portfolio_from_hard_cache(
            errors_matrix, energies_matrix, selected
        )
        gain = tt.score(chosen_errors, k) - baseline_score
        selections.append(list(selected))
        row: dict[str, Any] = {
            "trajectory_count": len(selected),
            "selected": [item["name"] for item in chosen],
            "select_unclipped": [item["flag"] for item in chosen],
            "training_gain": float(gain),
            "training_errors": int(chosen_errors.sum()),
        }
        if next_name is not None:
            row["added"] = next_name
            row["added_select_unclipped"] = next_flag
        history.append(row)
        print(
            f"T4 case {INDEX}: K={len(selected)} "
            f"{next_name or 'start'} u{next_flag if next_flag is not None else '-'} "
            f"train gain {gain:+.1f}",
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
        record(added["name"], added["flag"])
    return selections, history


def gate(
    cache: tt.EvalCache,
    reference_cache: tt.EvalCache,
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
            errors = cache.errors(seed, 1000, spec)
            reference = reference_cache.errors(seed, 1000, base_spec)
            report = tt.compare(errors[spec], reference[base_spec], k)
            seed_rows.append({
                "seed": int(seed),
                "frames": 1000,
                **report,
                "v19": tt.v19_report(INDEX, seed, errors[spec]),
            })
            print(
                f"T4 case {INDEX} K={len(selection)} s{seed}: vs v20 "
                f"{report['gain']:+.1f} CI=[{report['gain_ci_95'][0]:+.1f},"
                f"{report['gain_ci_95'][1]:+.1f}]",
                flush=True,
            )
        errors = cache.errors(tt.FRESH_SEED, 300, spec)
        reference = reference_cache.errors(tt.FRESH_SEED, 300, base_spec)
        fresh = tt.compare(errors[spec], reference[base_spec], k)
        fresh["seed"] = int(tt.FRESH_SEED)
        fresh["frames"] = 300
        fresh["v19"] = tt.v19_report(INDEX, tt.FRESH_SEED, errors[spec])
        print(
            f"T4 case {INDEX} K={len(selection)} s{tt.FRESH_SEED}: vs v20 "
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
            "select_unclipped": [item["flag"] for item in chosen],
            "trajectories": [item["config"] for item in chosen],
            "spec": spec,
            "training": train_history,
            "gate_seeds": seed_rows,
            "fresh_seed": fresh,
            "gate_passed": bool(passed),
        })

    eligible = [row for row in rows if row["gate_passed"]]
    finalist = None
    if eligible:
        finalist = max(
            eligible,
            key=lambda row: (
                min(item["gain"] for item in row["gate_seeds"]),
                sum(item["gain"] for item in row["gate_seeds"]),
                row["fresh_seed"]["gain"],
                row["trajectory_count"],
            ),
        )
    return {
        "case": INDEX,
        "baseline": "accepted v20 case-10 portfolio",
        "selection_metric": getattr(cache, "selection_metric", "legacy"),
        "training_seed": tt.TRAIN_SEED,
        "training_frames": tt.training_frames(INDEX),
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
    parser.add_argument(
        "--selection-metric", choices=("legacy", "shared_exact"), default="legacy"
    )
    parser.add_argument("--out", type=Path, default=OUT_DIR / "greedy_N10.json")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pool, start = variants()
    print(f"T4 case {INDEX}: {len(pool)} variants; v20 start {start}", flush=True)
    exact = args.selection_metric == "shared_exact"
    exe = tt.build_exe(
        INDEX, tt.Registry(INDEX), "t4_N10", args.selection_metric
    )
    cache = tt.EvalCache(exe, INDEX)
    cache.selection_metric = args.selection_metric
    legacy_cache = cache
    reference_errors = tt.baseline_errors(INDEX, tt.TRAIN_SEED, args.frames)
    if exact:
        legacy_exe = tt.build_exe(INDEX, tt.Registry(INDEX), "t4_N10_legacy")
        legacy_cache = tt.EvalCache(legacy_exe, INDEX)
        base_configs = [pool[position]["config"] for position in start]
        base_spec = tt.portfolio_spec(INDEX, base_configs)
        reference_errors = legacy_cache.errors(
            tt.TRAIN_SEED, args.frames, base_spec
        )[base_spec]
    selections, history = greedy_additions(
        cache, pool, start, args.frames, reference_errors
    )
    report = gate(cache, legacy_cache, pool, selections, history)
    tt.write_json(args.out, report)
    print(
        f"Saved {args.out}; finalist="
        + (f"K={report['finalist']['trajectory_count']}" if report["finalist"] else "none"),
        flush=True,
    )


if __name__ == "__main__":
    main()
