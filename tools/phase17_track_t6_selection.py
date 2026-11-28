#!/usr/bin/env python3
"""Phase 17 T6: replace/tune accepted portfolio trajectories, not just add them.

T4 showed that adding K-spin trajectories to the accepted portfolios is inert,
and T5 showed that ``energy_lambda`` is ignored by the K-spin energy-combine path.
This bounded search keeps the accepted trajectory count but greedily replaces one
selected trajectory at a time with any T3 candidate and either
``select_unclipped`` flag.  It therefore tunes the fields that actually control
K-spin hard decisions and energy selection: ``tau``, ``dt``, ``g``, ``clip``,
``pair_gamma``, ``pair_scale`` and ``select_unclipped``.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import phase17_track_t as tt  # noqa: E402
import phase17_track_t4_case7 as t4c7  # noqa: E402
import phase17_track_t4_case10 as t4c10  # noqa: E402

OUT_DIR = tt.ARTIFACTS / "track_t6"
MIN_REQUIRED_GAIN = 1500.0
MODULES = {7: t4c7, 10: t4c10}


def flag_starts(
    pool: list[dict[str, Any]],
    start: list[int],
) -> list[list[int]]:
    """Enumerate both select_unclipped values for every accepted trajectory."""
    groups: list[list[int]] = []
    for position in start:
        name = pool[position]["name"].rsplit("_u", 1)[0]
        group = [
            index for index, item in enumerate(pool)
            if item["name"].rsplit("_u", 1)[0] == name
        ]
        if len(group) != 2:
            raise RuntimeError(f"expected two flag variants for {name}, got {group}")
        groups.append(group)
    combinations: list[list[int]] = []
    for flags in itertools.product((0, 1), repeat=len(groups)):
        combinations.append([
            next(index for index in group if pool[index]["flag"] == flag)
            for group, flag in zip(groups, flags)
        ])
    return combinations


def greedy_replacements(
    index: int,
    cache: tt.EvalCache,
    pool: list[dict[str, Any]],
    initial_states: list[list[int]],
    errors: np.ndarray,
    energies: np.ndarray,
    max_replacements: int,
) -> tuple[list[list[int]], list[dict[str, Any]]]:
    k = tt.dims(index)[1]
    baseline = tt.baseline_errors(index, tt.TRAIN_SEED, errors.shape[1])
    baseline_score = tt.score(baseline, k)
    accepted = initial_states[0]
    accepted_errors = tt.portfolio_from_hard_cache(errors, energies, accepted)
    accepted_score = tt.score(accepted_errors, k)

    states: list[list[int]] = []
    history: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()

    def record(replacement: dict[str, Any] | None = None) -> None:
        chosen = [pool[position] for position in current]
        chosen_errors = tt.portfolio_from_hard_cache(errors, energies, current)
        row: dict[str, Any] = {
            "selected_positions": list(current),
            "selected": [item["name"] for item in chosen],
            "select_unclipped": [item["flag"] for item in chosen],
            "training_score": float(tt.score(chosen_errors, k)),
            "training_gain_vs_v19": float(tt.score(chosen_errors, k) - baseline_score),
            "training_gain_vs_v20": float(tt.score(chosen_errors, k) - accepted_score),
            "trajectory_count": len(current),
        }
        if replacement is not None:
            row.update(replacement)
        history.append(row)
        print(
            f"T6 case {index}: state {len(history) - 1} "
            f"{(replacement or {}).get('to', 'start')} flags "
            f"{row['select_unclipped']} train vs v20 {row['training_gain_vs_v20']:+.1f}",
            flush=True,
        )

    for initial in initial_states:
        if tuple(initial) in seen:
            continue
        current = list(initial)
        seen.add(tuple(current))
        states.append(list(current))
        record({"initial_state": True})

        for _step in range(max_replacements):
            current_score = float(history[-1]["training_score"])
            trials: list[tuple[float, int, int, np.ndarray]] = []
            for slot in range(len(current)):
                for position in range(len(pool)):
                    if position == current[slot]:
                        continue
                    trial = list(current)
                    trial[slot] = position
                    key = tuple(trial)
                    if key in seen:
                        continue
                    trial_errors = tt.portfolio_from_hard_cache(errors, energies, trial)
                    gain = float(tt.score(trial_errors, k) - current_score)
                    trials.append((gain, slot, position, trial_errors))
            if not trials:
                break
            gain, slot, position, _errors = max(
                trials, key=lambda item: (item[0], -item[1], -item[2])
            )
            if gain <= 0.0:
                break
            old = pool[current[slot]]["name"]
            new = pool[position]["name"]
            current[slot] = position
            seen.add(tuple(current))
            states.append(list(current))
            record({
                "initial_state": False,
                "replaced_slot": int(slot),
                "from": old,
                "to": new,
                "training_gain_vs_previous": float(gain),
            })
    return states, history


def gate(
    index: int,
    cache: tt.EvalCache,
    pool: list[dict[str, Any]],
    states: list[list[int]],
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    k = tt.dims(index)[1]
    base_spec = tt.portfolio_spec(index, [pool[position]["config"] for position in states[0]])
    rows: list[dict[str, Any]] = []

    for selection, train_history in zip(states, history):
        chosen = [pool[position] for position in selection]
        spec = tt.portfolio_spec(index, [item["config"] for item in chosen])
        seed_rows: list[dict[str, Any]] = []
        for seed in tt.GATE_SEEDS:
            errors = cache.errors(seed, 1000, [spec, base_spec])
            report = tt.compare(errors[spec], errors[base_spec], k)
            seed_rows.append({
                "seed": int(seed), "frames": 1000, **report,
                "v19": tt.v19_report(index, seed, errors[spec]),
            })
            print(
                f"T6 case {index} step {len(rows)} s{seed}: vs v20 "
                f"{report['gain']:+.1f} CI=[{report['gain_ci_95'][0]:+.1f},"
                f"{report['gain_ci_95'][1]:+.1f}]",
                flush=True,
            )
        errors = cache.errors(tt.FRESH_SEED, 300, [spec, base_spec])
        fresh = tt.compare(errors[spec], errors[base_spec], k)
        fresh["seed"] = int(tt.FRESH_SEED)
        fresh["frames"] = 300
        fresh["v19"] = tt.v19_report(index, tt.FRESH_SEED, errors[spec])
        print(
            f"T6 case {index} step {len(rows)} s{tt.FRESH_SEED}: vs v20 "
            f"{fresh['gain']:+.1f} CI=[{fresh['gain_ci_95'][0]:+.1f},"
            f"{fresh['gain_ci_95'][1]:+.1f}]",
            flush=True,
        )
        passed = all(
            row["gain"] >= MIN_REQUIRED_GAIN and row["gain_ci_95"][0] > 0.0
            for row in seed_rows
        ) and fresh["gain"] > 0.0 and fresh["gain_ci_95"][0] > 0.0
        rows.append({
            "selected_positions": list(selection),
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
    finalist = max(
        eligible,
        key=lambda row: (
            min(item["gain"] for item in row["gate_seeds"]),
            sum(item["gain"] for item in row["gate_seeds"]),
            row["fresh_seed"]["gain"],
            -len(row["selected"]),
        ),
    ) if eligible else None
    return {
        "case": index,
        "baseline": "accepted v20/v19 portfolio",
        "training_seed": tt.TRAIN_SEED,
        "training_frames": tt.training_frames(index),
        "gate_rule": (
            f">= {MIN_REQUIRED_GAIN:+.0f} vs v20 on 2024/31337 at 1000 frames "
            "with 1000-resample CI low > 0, positive gain and CI low on 6060/300"
        ),
        "base_spec": base_spec,
        "base_configs": [pool[position]["config"] for position in states[0]],
        "candidate_count": len(pool),
        "results": rows,
        "finalist": finalist,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=sorted(MODULES), required=True)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--max-replacements", type=int, default=6)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    index = int(args.case)
    frames = int(args.frames) if args.frames is not None else tt.training_frames(index)
    out = args.out or OUT_DIR / f"greedy_N{index}.json"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pool, start = MODULES[index].variants()
    print(f"T6 case {index}: {len(pool)} variants; v20 start {start}", flush=True)
    exe = tt.build_exe(index, tt.Registry(index), f"t4_N{index}")
    cache = tt.EvalCache(exe, index)
    specs = [variant["spec"] for variant in pool]
    errors, energies = cache.hards(tt.TRAIN_SEED, frames, specs)
    errors_matrix = np.stack([errors[spec] for spec in specs])
    energies_matrix = np.stack([energies[spec] for spec in specs])

    initial_states = flag_starts(pool, start)
    print(
        f"T6 case {index}: {len(initial_states)} initial flag states",
        flush=True,
    )
    states, history = greedy_replacements(
        index, cache, pool, initial_states, errors_matrix, energies_matrix,
        args.max_replacements,
    )
    report = gate(index, cache, pool, states, history)
    tt.write_json(out, report)
    print(
        f"Saved {out}; finalist="
        + (f"step {report['results'].index(report['finalist'])}"
           if report["finalist"] else "none"),
        flush=True,
    )


if __name__ == "__main__":
    main()
