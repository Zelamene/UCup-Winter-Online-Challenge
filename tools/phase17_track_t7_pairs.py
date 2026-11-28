#!/usr/bin/env python3
"""Phase 17 T7: bounded coordinated pair replacement search.

T6 showed that single-trajectory replacements cannot escape the accepted
portfolios, but coordinated `select_unclipped` flips are positive.  This final
bounded search replaces two trajectory slots at once from every T3 variant and
gates the strongest training states.  Case 7 also repeats the pair search from
the all-unclipped start so that coordinated three-flag changes are represented.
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
from phase17_track_t6_selection import flag_starts  # noqa: E402

OUT_DIR = tt.ARTIFACTS / "track_t7"
MIN_REQUIRED_GAIN = 1500.0
MODULES = {7: t4c7, 10: t4c10}


def all_flag_start(pool: list[dict[str, Any]], start: list[int]) -> list[int]:
    return flag_starts(pool, start)[-1]


def candidate_states(
    index: int,
    pool: list[dict[str, Any]],
    start: list[int],
) -> list[list[int]]:
    count = len(pool)
    states: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    def add(state: list[int]) -> None:
        key = tuple(state)
        if key not in seen:
            seen.add(key)
            states.append(list(state))

    if len(start) == 2:
        for first, second in itertools.product(range(count), repeat=2):
            add([first, second])
        return states

    if len(start) == 3:
        starts = [list(start), all_flag_start(pool, start)]
        for base in starts:
            for slots in itertools.combinations(range(3), 2):
                for first, second in itertools.product(range(count), repeat=2):
                    state = list(base)
                    state[slots[0]] = first
                    state[slots[1]] = second
                    add(state)
        return states

    raise RuntimeError(f"unsupported trajectory count {len(start)}")


def shortlist_states(
    index: int,
    pool: list[dict[str, Any]],
    start: list[int],
    errors: np.ndarray,
    energies: np.ndarray,
    top: int,
) -> tuple[list[list[int]], list[dict[str, Any]], int]:
    k = tt.dims(index)[1]
    accepted_errors = tt.portfolio_from_hard_cache(errors, energies, start)
    accepted_score = float(tt.score(accepted_errors, k))
    baseline = tt.baseline_errors(index, tt.TRAIN_SEED, errors.shape[1])
    baseline_score = float(tt.score(baseline, k))

    states = candidate_states(index, pool, start)
    scored: list[tuple[float, list[int], np.ndarray]] = []
    for state in states:
        chosen_errors = tt.portfolio_from_hard_cache(errors, energies, state)
        gain = float(tt.score(chosen_errors, k) - accepted_score)
        scored.append((gain, state, chosen_errors))
    scored.sort(key=lambda item: (item[0], tuple(item[1])), reverse=True)

    rows: list[dict[str, Any]] = []
    for gain, state, chosen_errors in scored[:top]:
        chosen = [pool[position] for position in state]
        rows.append({
            "selected_positions": list(state),
            "selected": [item["name"] for item in chosen],
            "select_unclipped": [item["flag"] for item in chosen],
            "spec": tt.portfolio_spec(index, [item["config"] for item in chosen]),
            "training_score": float(tt.score(chosen_errors, k)),
            "training_gain_vs_v19": float(tt.score(chosen_errors, k) - baseline_score),
            "training_gain_vs_v20": float(gain),
        })
        print(
            f"T7 case {index}: train {gain:+.1f} flags "
            f"{rows[-1]['select_unclipped']} {rows[-1]['selected']}",
            flush=True,
        )
    return [state for _gain, state, _errors in scored[:top]], rows, len(states)


def gate(
    index: int,
    cache: tt.EvalCache,
    pool: list[dict[str, Any]],
    start: list[int],
    rows: list[dict[str, Any]],
    states_evaluated: int,
) -> dict[str, Any]:
    k = tt.dims(index)[1]
    base_configs = [pool[position]["config"] for position in start]
    base_spec = tt.portfolio_spec(index, base_configs)

    for row in rows:
        chosen = [pool[position] for position in row["selected_positions"]]
        seed_rows: list[dict[str, Any]] = []
        for seed in tt.GATE_SEEDS:
            errors = cache.errors(seed, 1000, [row["spec"], base_spec])
            report = tt.compare(errors[row["spec"]], errors[base_spec], k)
            seed_rows.append({
                "seed": int(seed), "frames": 1000, **report,
                "v19": tt.v19_report(index, seed, errors[row["spec"]]),
            })
            print(
                f"T7 case {index} flags {row['select_unclipped']} s{seed}: "
                f"vs v20 {report['gain']:+.1f} "
                f"CI=[{report['gain_ci_95'][0]:+.1f},{report['gain_ci_95'][1]:+.1f}]",
                flush=True,
            )
        errors = cache.errors(tt.FRESH_SEED, 300, [row["spec"], base_spec])
        fresh = tt.compare(errors[row["spec"]], errors[base_spec], k)
        fresh["seed"] = int(tt.FRESH_SEED)
        fresh["frames"] = 300
        fresh["v19"] = tt.v19_report(index, tt.FRESH_SEED, errors[row["spec"]])
        print(
            f"T7 case {index} flags {row['select_unclipped']} s{tt.FRESH_SEED}: "
            f"vs v20 {fresh['gain']:+.1f} "
            f"CI=[{fresh['gain_ci_95'][0]:+.1f},{fresh['gain_ci_95'][1]:+.1f}]",
            flush=True,
        )
        passed = all(
            item["gain"] >= MIN_REQUIRED_GAIN and item["gain_ci_95"][0] > 0.0
            for item in seed_rows
        ) and fresh["gain"] > 0.0 and fresh["gain_ci_95"][0] > 0.0
        row.update({
            "trajectories": [item["config"] for item in chosen],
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
        "base_configs": base_configs,
        "candidate_count": len(pool),
        "states_evaluated": states_evaluated,
        "results": rows,
        "finalist": finalist,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=sorted(MODULES), required=True)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--top", type=int, default=24)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    index = int(args.case)
    frames = int(args.frames) if args.frames is not None else tt.training_frames(index)
    out = args.out or OUT_DIR / f"pairs_N{index}.json"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pool, start = MODULES[index].variants()
    print(
        f"T7 case {index}: {len(pool)} variants; v20 start {start}",
        flush=True,
    )
    exe = tt.build_exe(index, tt.Registry(index), f"t4_N{index}")
    cache = tt.EvalCache(exe, index)
    specs = [variant["spec"] for variant in pool]
    errors, energies = cache.hards(tt.TRAIN_SEED, frames, specs)
    errors_matrix = np.stack([errors[spec] for spec in specs])
    energies_matrix = np.stack([energies[spec] for spec in specs])

    _states, rows, evaluated = shortlist_states(
        index, pool, start, errors_matrix, energies_matrix, args.top
    )
    report = gate(index, cache, pool, start, rows, evaluated)
    tt.write_json(out, report)
    print(
        f"Saved {out}; finalist="
        + (f"rank {report['results'].index(report['finalist']) + 1}"
           if report["finalist"] else "none"),
        flush=True,
    )


if __name__ == "__main__":
    main()
