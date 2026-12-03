#!/usr/bin/env python3
"""Phase 18 T4: shared-exact greedy portfolio search for a single case.

The candidate pool and greedy loop mirror the phase-17 T4 searches, but the
selection metric is the opt-in shared codeword likelihood.  Every K is gated
against the exact accepted decoder on identical cached frames.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import phase17_track_t as tt  # noqa: E402
import phase17_cpp_eval as ce  # noqa: E402
from baseline_cache import cache_path  # noqa: E402
from binary_io import read_hard  # noqa: E402
from real_bench import build_case  # noqa: E402

V20_CONFIGS = tt.ROOT / "artifacts" / "phase17" / "v20_rt_configs.json"
V21_MANIFEST = tt.ROOT / "submissions" / "v21" / "manifest.json"
V21_SOURCE = tt.ROOT / "submissions" / "v21" / "submission.cpp"
V21_REF_EXE = ce.WORK / "v21_reference.exe"
OUT_DIR = tt.ARTIFACTS / "phase18_t4"
R_TUNE_FILES: dict[int, tuple[str, ...]] = {
    5: ("r23_N1296_kspin_perbit_tune.json", "r23_N1296_kspin_joint_tune.json"),
    8: ("r23_N1944_tune.json",),
    11: ("r23_N3888_tune.json",),
}


def accepted_trajectories(index: int) -> tuple[list[dict[str, Any]], str]:
    trajectories = v21_accepted_trajectories(index)
    return trajectories, f"accepted v21 case {index}"


def r_candidates(index: int) -> list[dict[str, Any]]:
    """K-spin candidates from the accepted R-track tuning histories."""
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(config: dict[str, Any] | None, name: str) -> None:
        if not config:
            return
        cleaned = ce.clean_config(config)
        if float(cleaned["lambd"]) != 1.0:
            return
        key = tt.config_key(cleaned)
        if key in seen:
            return
        seen.add(key)
        candidates.append({**cleaned, "name": name})

    for filename in R_TUNE_FILES.get(index, ()):
        tune = json.loads((tt.ARTIFACTS / filename).read_text(encoding="utf-8"))
        stem = filename.removesuffix("_tune.json")
        add(tune.get("base_config"), f"{stem}_base")
        add(tune.get("best_config"), f"{stem}_best")
        for position, row in enumerate(tune.get("history", [])):
            add(row.get("config"), f"{stem}_h{position}")
    return candidates


def _v21_manifest() -> dict[str, Any]:
    return json.loads(V21_MANIFEST.read_text(encoding="utf-8"))


def _v21_reference_exe() -> Path:
    """Compile accepted v21 itself; do not use an untuned KSpin reference."""
    if not V21_REF_EXE.exists() or V21_REF_EXE.stat().st_mtime < V21_SOURCE.stat().st_mtime:
        ce.WORK.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [str(ce.COMPILER), "-std=c++17", "-O2", "-Wall", "-Wextra", "-pedantic",
             str(V21_SOURCE), "-o", str(V21_REF_EXE)],
            check=True,
        )
    return V21_REF_EXE


def v21_accepted_trajectories(index: int) -> list[dict[str, Any]]:
    cases = _v21_manifest()["cases"]
    trajectories = cases[index - 1].get("trajectories")
    if not isinstance(trajectories, list) or not trajectories:
        raise ValueError(f"v21 case {index} has no trajectories")
    return trajectories


def v21_baseline_errors(index: int, seed: int, frames: int) -> np.ndarray:
    """Per-frame information-bit errors from accepted v21 on identical frames.

    This intentionally does not compare against an untuned K-spin ``base_spec``
    or a stale v19-only cache.  It compiles ``submissions/v21/submission.cpp``
    and reconstructs exactly the same sliced cached frames used for candidates.
    """
    case = _v21_manifest()["cases"][index - 1]
    n, k, snr = int(case["n"]), int(case["k"]), float(case["snr"])
    cached = int(np.load(cache_path(ce.V19_CACHE, n, k, seed)).size)
    if not 1 <= frames <= cached:
        raise ValueError(f"case {index} seed {seed}: requested {frames}, cached {cached}")
    generated = build_case(
        n, k, cached, snr, seed, noise_scale=1.001120, llr_sigma="nominal"
    )
    answers = np.asarray(generated["answers"][:frames, :k], dtype=np.int8)
    input_path = ce.prepare_input(index, seed, frames, snr=snr)
    with tempfile.TemporaryDirectory(prefix=f"p22_v21_ref_N{index}_s{seed}_") as tmp:
        output_path = Path(tmp) / "decoded.txt"
        with input_path.open("rb") as fin, output_path.open("wb") as fout:
            subprocess.run([str(_v21_reference_exe())], stdin=fin, stdout=fout, check=True)
        hard = read_hard(output_path, frames, n)
    return np.count_nonzero(hard[:, :k] != answers, axis=1).astype(np.int64)


def kspin_clean(config: dict[str, Any]) -> dict[str, Any]:
    cleaned = ce.clean_config(config)
    # K-spin does not use parity_scale/lambd; exporter requires inert values.
    cleaned["lambd"] = 1.0
    cleaned["parity_scale"] = 1.0
    return cleaned


def variants(index: int) -> tuple[list[dict[str, Any]], list[int], str]:
    accepted, label = accepted_trajectories(index)
    raw: list[dict[str, Any]] = []

    def add(config: dict[str, Any], name: str, accepted_flag: int | None = None) -> None:
        for flag in (0, 1):
            cleaned = kspin_clean(config)
            cleaned["select_unclipped"] = flag
            raw.append({
                "name": name,
                "config": cleaned,
                "flag": flag,
                "start": accepted_flag is not None and flag == int(accepted_flag),
            })

    for position, trajectory in enumerate(accepted):
        cleaned = kspin_clean(trajectory)
        add(cleaned, f"accepted_traj{position}", int(cleaned["select_unclipped"]))
    candidate_pool = (
        r_candidates(index) if index in R_TUNE_FILES else tt.t3_candidates(index)
    )
    for candidate in candidate_pool:
        add(kspin_clean(candidate), str(candidate["name"]))

    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    start: list[int] = []
    for item in raw:
        config = kspin_clean(item["config"])
        config["select_unclipped"] = int(item["flag"])
        key = tt.config_key(config)
        if key in seen:
            continue
        seen.add(key)
        position = len(unique)
        unique.append({
            "name": f"{item['name']}_u{item['flag']}",
            "config": config,
            "flag": int(item["flag"]),
            "spec": tt.spec_for(index, config),
        })
        if item["start"]:
            start.append(position)
    if len(start) != len(accepted):
        raise RuntimeError(f"expected {len(accepted)} accepted trajectories, got {start}")
    return unique, start, label


def greedy_additions(
    index: int,
    cache: tt.EvalCache,
    pool: list[dict[str, Any]],
    start: list[int],
    frames: int,
    reference_errors: np.ndarray,
) -> tuple[list[list[int]], list[dict[str, Any]]]:
    k = tt.dims(index)[1]
    baseline_score = tt.score(reference_errors, k)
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
            "select_unclipped": [item["flag"] for item in chosen],
            "training_gain": float(gain),
            "training_errors": int(chosen_errors.sum()),
        }
        if added is not None:
            row["added"] = added["name"]
            row["added_select_unclipped"] = added["flag"]
        history.append(row)
        print(
            f"T4 case {index}: K={len(selected)} "
            f"{(added or {}).get('name', 'start')} "
            f"u{(added or {}).get('flag', '-')} train gain {gain:+.1f}",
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
            trials.append((
                float(tt.score(trial_errors, k) - baseline_score),
                position,
                trial_errors,
            ))
        if not trials:
            break
        _gain, position, _errors = max(trials, key=lambda item: (item[0], -item[1]))
        added = pool[position]
        selected.append(position)
        record(added)
    return selections, history


def gate(
    index: int,
    cache: tt.EvalCache,
    reference_cache: tt.EvalCache,
    pool: list[dict[str, Any]],
    selections: list[list[int]],
    history: list[dict[str, Any]],
    min_gain: float,
) -> dict[str, Any]:
    k = tt.dims(index)[1]
    base_configs = [pool[position]["config"] for position in selections[0]]
    base_spec = tt.portfolio_spec(index, base_configs)
    rows: list[dict[str, Any]] = []

    for selection, train_history in zip(selections, history):
        chosen = [pool[position] for position in selection]
        spec = tt.portfolio_spec(index, [item["config"] for item in chosen])
        seed_rows: list[dict[str, Any]] = []
        for seed in tt.GATE_SEEDS:
            errors = cache.errors(seed, 1000, spec)
            reference = reference_cache.errors(seed, 1000, base_spec)
            report = tt.compare(errors[spec], reference[base_spec], k)
            seed_rows.append({
                "seed": int(seed), "frames": 1000, **report,
                "v19": tt.v19_report(index, seed, errors[spec]),
                "v21": tt.compare(
                    errors[spec], v21_baseline_errors(index, seed, 1000), k
                ),
            })
            print(
                f"T4 case {index} K={len(selection)} s{seed}: vs accepted v21 "
                f"{seed_rows[-1]['v21']['gain']:+.1f} CI=[{seed_rows[-1]['v21']['gain_ci_95'][0]:+.1f},"
                f"{seed_rows[-1]['v21']['gain_ci_95'][1]:+.1f}]",
                flush=True,
            )
        errors = cache.errors(tt.FRESH_SEED, 300, spec)
        reference = reference_cache.errors(tt.FRESH_SEED, 300, base_spec)
        fresh = tt.compare(errors[spec], reference[base_spec], k)
        fresh["seed"] = int(tt.FRESH_SEED)
        fresh["frames"] = 300
        fresh["v19"] = tt.v19_report(index, tt.FRESH_SEED, errors[spec])
        fresh["v21"] = tt.compare(
            errors[spec], v21_baseline_errors(index, tt.FRESH_SEED, 300), k
        )
        print(
            f"T4 case {index} K={len(selection)} s{tt.FRESH_SEED}: vs accepted v21 "
            f"{fresh['v21']['gain']:+.1f} CI=[{fresh['v21']['gain_ci_95'][0]:+.1f},"
            f"{fresh['v21']['gain_ci_95'][1]:+.1f}]",
            flush=True,
        )
        passed = all(
            row["v21"]["gain"] >= min_gain and row["v21"]["gain_ci_95"][0] > 0.0
            for row in seed_rows
        ) and fresh["v21"]["gain"] > 0.0 and fresh["v21"]["gain_ci_95"][0] > 0.0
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
    finalist = max(
        eligible,
        key=lambda row: (
            min(item["v21"]["gain"] for item in row["gate_seeds"]),
            sum(item["v21"]["gain"] for item in row["gate_seeds"]),
            row["fresh_seed"]["v21"]["gain"],
            row["trajectory_count"],
        ),
    ) if eligible else None
    return {
        "case": index,
        "baseline": "accepted v21 (submissions/v21/submission.cpp)",
        "selection_metric": getattr(cache, "selection_metric", "legacy"),
        "training_seed": tt.TRAIN_SEED,
        "training_frames": tt.training_frames(index),
        "gate_rule": (
            f">= {min_gain:+.0f} vs accepted v21 on 2024/31337 at 1000 frames "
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
    parser.add_argument("--case", type=int, required=True)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument(
        "--selection-metric", choices=("legacy", "shared_exact"), default="shared_exact"
    )
    parser.add_argument("--min-gain", type=float, default=1500.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if not 1 <= args.case <= 12:
        raise ValueError(f"case must be 1..12, got {args.case}")
    frames = args.frames if args.frames is not None else tt.training_frames(args.case)
    out = args.out if args.out is not None else OUT_DIR / f"case{args.case}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    pool, start, label = variants(args.case)
    print(f"T4 case {args.case}: {len(pool)} variants; {label} start {start}", flush=True)
    exact = args.selection_metric == "shared_exact"
    tag = f"p18_t4_N{args.case}"
    registry = tt.Registry(args.case)
    registry.configs = [kspin_clean(accepted_trajectories(args.case)[0][0])]
    exe = tt.build_exe(args.case, registry, tag, args.selection_metric)
    cache = tt.EvalCache(exe, args.case)
    cache.selection_metric = args.selection_metric
    legacy_cache = cache
    reference_errors = tt.baseline_errors(args.case, tt.TRAIN_SEED, frames)
    if exact:
        legacy_exe = tt.build_exe(args.case, registry, f"{tag}_legacy")
        legacy_cache = tt.EvalCache(legacy_exe, args.case)
        base_configs = [pool[position]["config"] for position in start]
        base_spec = tt.portfolio_spec(args.case, base_configs)
        reference_errors = legacy_cache.errors(
            tt.TRAIN_SEED, frames, base_spec
        )[base_spec]

    selections, history = greedy_additions(
        args.case, cache, pool, start, frames, reference_errors
    )
    report = gate(
        args.case, cache, legacy_cache, pool, selections, history, args.min_gain
    )
    report["accepted_label"] = label
    tt.write_json(out, report)
    finalist = report["finalist"]
    if finalist is None:
        print(f"Saved {out}: no finalist", flush=True)
    else:
        print(
            f"Saved {out}: finalist K={finalist['trajectory_count']} "
            f"gains {[row['v21']['gain'] for row in finalist['gate_seeds']]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
