#!/usr/bin/env python3
"""Phase 17 Track T: fast frame-matched K-spin tuning and portfolios.

All comparisons use the exact real-bench frames cached from the accepted v19
binary in ``artifacts/baseline_cache_v19``.  Candidate trajectories are
evaluated with the unmodified Phase 17 exporter plus a research-only harness
that supports arbitrary trajectory overrides on identical frames.  The
exporter, validator, and final gate are never edited.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import phase15_common as pc  # noqa: E402
import phase17_cpp_eval as ce  # noqa: E402
from baseline_cache import cache_path  # noqa: E402

ROOT = TOOLS_DIR.parent
ARTIFACTS = ROOT / "artifacts" / "phase17"
V19_CACHE = ROOT / "artifacts" / "baseline_cache_v19"
GATE_SEEDS = (2024, 31337)
FRESH_SEED = 6060
TRAIN_SEED = 911
BOOTSTRAP_SEED = 5150
CHANGED_CASES = (10, 7, 4, 1)

T2_KEYS = ("tau", "xi", "delta", "dt", "beta", "g", "clip", "pair_gamma")
T2_GRID: dict[str, list[float]] = {
    "tau": [0.8, 0.9, 1.1, 1.25, 1.5],
    "xi": [0.75, 0.9, 1.15, 1.3],
    "delta": [2.9, 3.441, 3.9],
    "dt": [0.1, 0.25, 0.47, 0.7, 0.9],
    "beta": [0.0, 0.15, 0.317, 0.55, 0.8],
    "g": [0.9, 0.98, 1.08],
    "clip": [0.8, 1.4, 2.8, 5.0, 12.0],
    "pair_gamma": [0.0, 0.05, 0.1, 0.2],
}
BOUNDS = {"dt": (0.1, 0.9), "clip": (0.8, 12.0), "beta": (0.0, 0.8)}
WIDENED = {"dt": (0.05, 0.95), "clip": (0.6, 13.2), "beta": (-0.08, 0.88)}
T3_TAU_MULTIPLIERS = (0.8, 0.9, 1.1, 1.25, 1.5)
T3_PAIR_GAMMAS = (0.0, 0.1, 0.2)
T3_CLIP_MULTIPLIERS = (0.7, 1.4)
T3_DT_MULTIPLIERS = (0.85, 1.15)

_BASE_CONFIGS: dict[int, dict[str, Any]] = {}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def merge_json(path: Path, key: str, payload: dict[str, Any]) -> None:
    current = read_json(path) if path.exists() else {}
    current[key] = payload
    current["case"] = payload.get("case", current.get("case"))
    current["baseline"] = "artifacts/baseline_cache_v19"
    current["noise_scale"] = 1.001120
    current["llr_sigma"] = "nominal"
    write_json(path, current)


def case_info(index: int) -> dict[str, Any]:
    return ce.v19_manifest()["cases"][index - 1]


def dims(index: int) -> tuple[int, int, float]:
    case = case_info(index)
    return int(case["n"]), int(case["k"]), float(case["snr"])


def base_config(index: int, trajectory: int = 0) -> dict[str, Any]:
    if index not in _BASE_CONFIGS:
        _BASE_CONFIGS[index] = ce.clean_config(
            case_info(index)["trajectories"][trajectory]
        )
    return dict(_BASE_CONFIGS[index])


def training_frames(index: int) -> int:
    return 200 if index == 10 else 300


def baseline_errors(index: int, seed: int, frames: int | None = None) -> np.ndarray:
    n, k, _snr = dims(index)
    errors = np.load(cache_path(V19_CACHE, n, k, seed))
    if frames is not None:
        errors = errors[:frames]
    return np.asarray(errors, dtype=np.int64)


def score(errors: np.ndarray, k: int) -> float:
    return pc.score_from_errors(errors, k)


def compare(
    candidate: np.ndarray,
    reference: np.ndarray,
    k: int,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    low, high = pc.paired_bootstrap(
        reference, candidate, k, samples=1000, seed=seed,
    )
    reference_score = score(reference, k)
    candidate_score = score(candidate, k)
    return {
        "reference_score": reference_score,
        "candidate_score": candidate_score,
        "gain": candidate_score - reference_score,
        "gain_ci_95": [low, high],
        "reference_errors": int(np.asarray(reference).sum()),
        "candidate_errors": int(candidate.sum()),
    }


def v19_report(index: int, seed: int, errors: np.ndarray) -> dict[str, Any]:
    baseline = baseline_errors(index, seed, len(errors))
    return compare(errors, baseline, dims(index)[1])


def config_key(config: dict[str, Any]) -> str:
    return json.dumps(ce.clean_config(config), sort_keys=True)


def spec_for(index: int, config: dict[str, Any]) -> str:
    """Encode a trajectory as an override of the compiled v19 base trajectory."""
    base = base_config(index)
    cleaned = ce.clean_config(config)
    overrides: list[str] = []
    for key in ce.DEFAULT_TRAJ:
        value = cleaned[key]
        baseline = base[key]
        if key in ("joint_pairs", "select_unclipped"):
            if int(value) != int(baseline):
                overrides.append(f"{key}={int(value)}")
        elif not math.isclose(
            float(value), float(baseline), rel_tol=0.0, abs_tol=1e-12
        ):
            overrides.append(f"{key}={float(value):.17g}")
    if not overrides:
        return "0"
    return "0{" + ",".join(overrides) + "}"


def portfolio_spec(index: int, configs: list[dict[str, Any]]) -> str:
    return ",".join(spec_for(index, config) for config in configs)


class Registry:
    """One compiled base trajectory per case; overrides describe all candidates."""

    def __init__(self, index: int) -> None:
        self.configs = [base_config(index)]


class EvalCache:
    """Cache per-seed per-frame errors for trajectory specs."""

    def __init__(self, exe: Path, index: int) -> None:
        self.exe = exe
        self.index = index
        self.by_seed: dict[tuple[int, int], dict[str, np.ndarray]] = {}
        self.hards_by_seed: dict[
            tuple[int, int], dict[str, tuple[np.ndarray, np.ndarray]]
        ] = {}

    def errors(
        self,
        seed: int,
        frames: int,
        specs: list[str] | str,
        chunk_size: int = 64,
    ) -> dict[str, np.ndarray]:
        if isinstance(specs, str):
            specs = [specs]
        key = (seed, frames)
        bucket = self.by_seed.setdefault(key, {})
        pending = list(dict.fromkeys(spec for spec in specs if spec not in bucket))
        if pending:
            input_path = ce.prepare_input(self.index, seed, frames)
            for start in range(0, len(pending), chunk_size):
                chunk = pending[start:start + chunk_size]
                rows = ce.evaluate(self.exe, input_path, chunk)
                for spec, errors in zip(chunk, rows):
                    bucket[spec] = np.asarray(errors, dtype=np.int64)
        return {spec: bucket[spec] for spec in specs}

    def _hards_path(self, seed: int, frames: int, specs: list[str]) -> Path:
        payload = json.dumps(
            {"exe": self.exe.stem, "specs": specs}, sort_keys=True
        ).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()[:16]
        return ce.WORK / f"hards_N{self.index}_s{seed}_f{frames}_{digest}.npz"

    def hards(
        self,
        seed: int,
        frames: int,
        specs: list[str] | str,
        chunk_size: int = 1,
        max_workers: int | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return per-frame errors and exact energies for single trajectories."""
        if isinstance(specs, str):
            specs = [specs]
        key = (seed, frames)
        bucket = self.hards_by_seed.setdefault(key, {})
        pending = list(dict.fromkeys(spec for spec in specs if spec not in bucket))

        disk_path = self._hards_path(seed, frames, pending) if pending else None
        if disk_path and disk_path.exists():
            with np.load(disk_path) as stored:
                stored_errors = stored["errors"]
                stored_energies = stored["energies"]
            if stored_errors.shape[0] == len(pending) and stored_energies.shape[0] == len(pending):
                for spec, errors, energies in zip(pending, stored_errors, stored_energies):
                    bucket[spec] = (np.asarray(errors, dtype=np.int64), np.asarray(energies, dtype=float))
                pending = []

        if pending:
            input_path = ce.prepare_input(self.index, seed, frames)
            workers = max_workers or min(10, os.cpu_count() or 4)
            fresh_errors: list[np.ndarray] = []
            fresh_energies: list[np.ndarray] = []
            chunks = [pending[start:start + chunk_size] for start in range(0, len(pending), chunk_size)]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for chunk, result in zip(
                    chunks,
                    pool.map(
                        lambda part: ce.evaluate_hards(self.exe, input_path, part), chunks
                    ),
                ):
                    errors_part, energies_part = result
                    fresh_errors.extend(errors_part)
                    fresh_energies.extend(energies_part)
            disk_path = self._hards_path(seed, frames, pending)
            np.savez(
                disk_path,
                errors=np.stack(fresh_errors),
                energies=np.stack(fresh_energies),
            )
            for spec, errors, energies in zip(pending, fresh_errors, fresh_energies):
                bucket[spec] = (np.asarray(errors, dtype=np.int64), np.asarray(energies, dtype=float))

        errors = {spec: bucket[spec][0] for spec in specs}
        energies = {spec: bucket[spec][1] for spec in specs}
        return errors, energies


def build_exe(
    index: int, registry: Registry, tag: str, selection_metric: str | None = None
) -> Path:
    sets = [[config] for config in registry.configs]
    _manifest, _source, exe = ce.build_manifest(
        index, sets, tag, selection_metric=selection_metric
    )
    return exe


def coordinate_grid(start_config: dict[str, Any]) -> dict[str, list[float]]:
    start_tau = float(start_config["tau"])
    grid: dict[str, list[float]] = {}
    for param, values in T2_GRID.items():
        grid[param] = (
            [start_tau * factor for factor in values]
            if param == "tau" else list(values)
        )
    return grid


def widening_values(param: str, value: float) -> list[float]:
    if param not in BOUNDS:
        return []
    low, high = BOUNDS[param]
    wide_low, wide_high = WIDENED[param]
    if math.isclose(value, low, rel_tol=1e-9, abs_tol=1e-9):
        return [wide_low]
    if math.isclose(value, high, rel_tol=1e-9, abs_tol=1e-9):
        return [wide_high]
    return []


def same_value(first: float, second: float) -> bool:
    return math.isclose(first, second, rel_tol=1e-9, abs_tol=1e-9)


def run_t1() -> None:
    index = 1
    _n, k, _snr = dims(index)
    joint_config = base_config(index)
    perbit_config = ce.clean_config(joint_config)
    perbit_config["joint_pairs"] = 0
    joint_spec = spec_for(index, joint_config)
    perbit_spec = spec_for(index, perbit_config)
    exe = build_exe(index, Registry(index), "t1")
    cache = EvalCache(exe, index)
    rows = []
    for seed in GATE_SEEDS:
        errors = cache.errors(seed, 1000, [joint_spec, perbit_spec])
        joint_errors = errors[joint_spec]
        perbit_errors = errors[perbit_spec]
        joint_report = v19_report(index, seed, joint_errors)
        perbit_report = v19_report(index, seed, perbit_errors)
        versus = compare(perbit_errors, joint_errors, k)
        rows.append({
            "seed": seed,
            "frames": 1000,
            "joint": joint_report,
            "per_bit": perbit_report,
            "per_bit_vs_joint": versus,
        })
        print(
            f"T1 case 1 seed {seed}: joint {joint_report['gain']:+.1f}, "
            f"per-bit {perbit_report['gain']:+.1f}, versus {versus['gain']:+.1f} "
            f"CI=[{versus['gain_ci_95'][0]:+.1f},{versus['gain_ci_95'][1]:+.1f}]",
            flush=True,
        )
    keep = all(
        row["per_bit_vs_joint"]["gain"] >= 2000.0
        and row["per_bit_vs_joint"]["gain_ci_95"][0] > 0.0
        for row in rows
    )
    merge_json(ARTIFACTS / "tune_N1.json", "t1", {
        "case": index,
        "modes": rows,
        "keep_per_bit": bool(keep),
        "rule": "per-bit must gain >= +2000 over joint on both gate seeds with CI low > 0",
        "joint_config": joint_config,
        "per_bit_config": perbit_config,
    })


def t2_configs(index: int, starts: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for _label, start in starts:
        configs.append(ce.clean_config(start))
        for param in T2_KEYS:
            for value in coordinate_grid(start)[param]:
                candidate = ce.clean_config(start)
                candidate[param] = float(value)
                configs.append(candidate)
        for param in BOUNDS:
            for value in WIDENED[param]:
                candidate = ce.clean_config(start)
                candidate[param] = float(value)
                configs.append(candidate)
    return configs


def coordinate_search(
    index: int,
    cache: EvalCache,
    start_label: str,
    start: dict[str, Any],
    rounds: int,
) -> dict[str, Any]:
    k = dims(index)[1]
    frames = training_frames(index)
    baseline_train = baseline_errors(index, TRAIN_SEED, frames)
    baseline_score = score(baseline_train, k)
    config = ce.clean_config(start)
    current_spec = spec_for(index, config)
    current_errors = cache.errors(TRAIN_SEED, frames, current_spec)[current_spec]
    current_gain = score(current_errors, k) - baseline_score
    history: list[dict[str, Any]] = [{
        "round": 0, "param": "start", "value": None,
        "gain": current_gain, "config": ce.clean_config(config),
    }]
    widenings: list[dict[str, Any]] = []

    for round_index in range(1, rounds + 1):
        for param in T2_KEYS:
            values = list(coordinate_grid(start)[param])
            extras = widening_values(param, config[param])
            if extras:
                widenings.append({
                    "round": round_index, "param": param,
                    "current": config[param], "added": extras,
                })
            specs: dict[str, tuple[float, dict[str, Any], float, bool]] = {}
            seen: set[float] = set()
            for value in values + extras:
                if any(same_value(value, old) for old in seen):
                    continue
                seen.add(value)
                if same_value(value, config[param]):
                    continue
                candidate = ce.clean_config(config)
                candidate[param] = float(value)
                candidate_spec = spec_for(index, candidate)
                if candidate_spec == current_spec:
                    continue
                specs[candidate_spec] = (
                    float(value), candidate, value in extras,
                )
            if not specs:
                history.append({
                    "round": round_index, "param": param, "value": config[param],
                    "gain": current_gain, "config": ce.clean_config(config),
                })
                continue
            trial_errors = cache.errors(TRAIN_SEED, frames, list(specs))
            best_spec = max(
                specs,
                key=lambda spec: score(trial_errors[spec], k),
            )
            best_gain = score(trial_errors[best_spec], k) - baseline_score
            best_value, best_config, was_widened = specs[best_spec]
            improved = best_gain > current_gain
            if improved:
                current_gain = best_gain
                current_spec = best_spec
                current_errors = trial_errors[best_spec]
                config = best_config
            history.append({
                "round": round_index, "param": param,
                "value": best_value if improved else config[param],
                "gain": current_gain, "config": ce.clean_config(config),
                "best_trial_gain": best_gain, "widened_trial": bool(was_widened),
            })
            print(
                f"T2 case {index} {start_label} r{round_index} {param}: "
                f"gain {current_gain:+.1f} value {config[param]:g}",
                flush=True,
            )

    return {
        "start": start_label,
        "start_config": ce.clean_config(start),
        "best_config": ce.clean_config(config),
        "best_spec": current_spec,
        "best_errors": current_errors,
        "training_gain": current_gain,
        "training_report": v19_report(index, TRAIN_SEED, current_errors),
        "history": history,
        "widenings": widenings,
    }


def run_t2() -> None:
    for index in (10, 7, 1):
        base = base_config(index)
        starts: list[tuple[str, dict[str, Any]]] = [("v19", base)]
        if index in (7, 10):
            tau125 = ce.clean_config(base)
            tau125["tau"] = float(base["tau"]) * 1.25
            starts.append(("tau_x1_25", tau125))

        exe = build_exe(index, Registry(index), f"t2_N{index}")
        cache = EvalCache(exe, index)
        warm_specs = sorted({
            spec_for(index, config) for config in t2_configs(index, starts)
        })
        cache.errors(TRAIN_SEED, training_frames(index), warm_specs)

        runs = []
        for label, start in starts:
            result = coordinate_search(index, cache, label, start, rounds=1)
            gates = []
            for seed in GATE_SEEDS:
                row_errors = cache.errors(
                    seed, 1000, result["best_spec"]
                )[result["best_spec"]]
                gates.append({
                    "seed": seed, "frames": 1000,
                    **v19_report(index, seed, row_errors),
                })
            passed = all(
                row["gain"] >= 1500.0 and row["gain_ci_95"][0] > 0.0
                for row in gates
            )
            runs.append({
                "start": result["start"],
                "start_config": result["start_config"],
                "best_config": result["best_config"],
                "best_spec": result["best_spec"],
                "training_gain": result["training_gain"],
                "training_report": result["training_report"],
                "history": result["history"],
                "widenings": result["widenings"],
                "gate_seeds": gates,
                "gate_passed": bool(passed),
            })
            print(
                f"T2 case {index} {label}: gate " +
                " ".join(
                    f"s{row['seed']} {row['gain']:+.1f} "
                    f"CI=[{row['gain_ci_95'][0]:+.1f},{row['gain_ci_95'][1]:+.1f}]"
                    for row in gates
                ) + f" ({'PASS' if passed else 'FAIL'})",
                flush=True,
            )

        best_run = max(
            runs, key=lambda row: min(gate["gain"] for gate in row["gate_seeds"])
        )
        fresh_errors = cache.errors(
            FRESH_SEED, 300, best_run["best_spec"]
        )[best_run["best_spec"]]
        payload = {
            "case": index,
            "starting_trajectory": base,
            "training_seed": TRAIN_SEED,
            "training_frames": training_frames(index),
            "min_gain": 1500.0,
            "runs": runs,
            "best_config": best_run["best_config"],
            "best_spec": best_run["best_spec"],
            "best_start": best_run["start"],
            "best_gate_seeds": best_run["gate_seeds"],
            "gate_passed": bool(best_run["gate_passed"]),
            "fresh_seed": {
                "seed": FRESH_SEED, "frames": 300,
                **v19_report(index, FRESH_SEED, fresh_errors),
            },
        }
        merge_json(ARTIFACTS / f"tune_N{index}.json", "t2", payload)
        print(f"Saved T2 case {index}: best={best_run['best_config']}", flush=True)


def t3_candidates(index: int) -> list[dict[str, Any]]:
    base = base_config(index)
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(config: dict[str, Any], name: str) -> None:
        cleaned = ce.clean_config(config)
        key = config_key(cleaned)
        if key in seen:
            return
        seen.add(key)
        candidates.append({**cleaned, "name": name})

    add(base, "v19_base")
    for trajectory_index, trajectory in enumerate(case_info(index)["trajectories"]):
        add(trajectory, f"v19_traj{trajectory_index}")

    for tau_mult in T3_TAU_MULTIPLIERS:
        for pair_gamma in T3_PAIR_GAMMAS:
            for clip_mult in T3_CLIP_MULTIPLIERS:
                for dt_mult in T3_DT_MULTIPLIERS:
                    config = ce.clean_config(base)
                    config["tau"] = float(base["tau"]) * tau_mult
                    config["pair_gamma"] = float(pair_gamma)
                    config["clip"] = float(base["clip"]) * clip_mult
                    config["dt"] = float(base["dt"]) * dt_mult
                    add(config, (
                        f"tau{tau_mult:g}_pg{pair_gamma:g}"
                        f"_clip{clip_mult:g}_dt{dt_mult:g}"
                    ))

    tune_path = ARTIFACTS / f"tune_N{index}.json"
    if tune_path.exists():
        tune = read_json(tune_path)
        for run in tune.get("t2", {}).get("runs", []):
            add(run["best_config"], f"t2_{run['start']}_best")
            add(run["start_config"], f"t2_{run['start']}_start")
        if index == 1 and tune.get("t1", {}).get("keep_per_bit"):
            perbit = ce.clean_config(base)
            perbit["joint_pairs"] = 0
            add(perbit, "t1_per_bit")
    return candidates


def portfolio_from_hard_cache(
    errors: np.ndarray, energies: np.ndarray, selected: list[int]
) -> np.ndarray:
    """Exact energy selection from cached per-trajectory hards and energies."""
    positions = np.asarray(selected, dtype=np.int64)
    choices = np.argmin(energies[positions], axis=0)
    return errors[positions[choices], np.arange(errors.shape[1])]


def run_t3() -> None:
    for index in CHANGED_CASES:
        candidates = t3_candidates(index)
        exe = build_exe(index, Registry(index), f"t3_N{index}")
        cache = EvalCache(exe, index)
        frames = training_frames(index)
        k = dims(index)[1]
        baseline_train = baseline_errors(index, TRAIN_SEED, frames)
        baseline_score = score(baseline_train, k)

        variants: list[dict[str, Any]] = []
        for candidate in candidates:
            for flag in (0, 1):
                config = ce.clean_config(candidate)
                config["select_unclipped"] = flag
                variants.append({
                    "name": str(candidate["name"]),
                    "config": config,
                    "flag": flag,
                    "spec": spec_for(index, config),
                })

        specs = list(dict.fromkeys(variant["spec"] for variant in variants))
        hard_errors, hard_energies = cache.hards(TRAIN_SEED, frames, specs)
        errors_matrix = np.stack([hard_errors[variant["spec"]] for variant in variants])
        energies_matrix = np.stack([hard_energies[variant["spec"]] for variant in variants])
        variant_scores = np.asarray(
            [score(errors_matrix[position], k) for position in range(len(variants))]
        )

        best_position = int(np.argmax(variant_scores))
        best_variant = variants[best_position]
        best_name = str(best_variant["name"])
        best_config = dict(best_variant["config"])
        best_spec = str(best_variant["spec"])
        current_errors = errors_matrix[best_position]
        current_gain = float(variant_scores[best_position] - baseline_score)
        selected = [best_position]
        history: list[dict[str, Any]] = [{
            "step": 0,
            "selected": [best_name],
            "select_unclipped": [best_variant["flag"]],
            "trajectory_count": 1,
            "gain": current_gain,
        }]
        print(
            f"T3 case {index}: {len(candidates)} candidates "
            f"({len(variants)} variants), best single {best_name} "
            f"u{best_variant['flag']} gain {current_gain:+.1f}",
            flush=True,
        )

        while len(selected) < 6:
            trials: list[tuple[float, int, np.ndarray]] = []
            for position in range(len(variants)):
                if position in selected:
                    continue
                trial_errors = portfolio_from_hard_cache(
                    errors_matrix, energies_matrix, selected + [position]
                )
                trial_gain = score(trial_errors, k) - baseline_score
                trials.append((float(trial_gain), position, trial_errors))
            if not trials:
                break
            gain, next_position, next_errors = max(trials, key=lambda item: item[0])
            next_variant = variants[next_position]
            if gain < current_gain + 500.0:
                history.append({
                    "step": len(selected),
                    "selected": [variants[pos]["name"] for pos in selected],
                    "select_unclipped": [variants[pos]["flag"] for pos in selected],
                    "trajectory_count": len(selected),
                    "gain": current_gain,
                    "stopped": True,
                    "best_next_gain": gain,
                    "best_next_name": next_variant["name"],
                    "best_next_select_unclipped": next_variant["flag"],
                    "min_add": 500.0,
                })
                break
            selected.append(next_position)
            current_errors = next_errors
            current_gain = gain
            history.append({
                "step": len(selected) - 1,
                "selected": [variants[pos]["name"] for pos in selected],
                "select_unclipped": [variants[pos]["flag"] for pos in selected],
                "trajectory_count": len(selected),
                "gain": current_gain,
                "added": next_variant["name"],
                "added_select_unclipped": next_variant["flag"],
            })
            print(
                f"T3 case {index}: K={len(selected)} add {next_variant['name']} "
                f"u{next_variant['flag']} gain {current_gain:+.1f}",
                flush=True,
            )

        chosen_configs = [variants[pos]["config"] for pos in selected]
        chosen_spec = portfolio_spec(index, chosen_configs)
        verified = cache.errors(TRAIN_SEED, frames, chosen_spec)[chosen_spec]
        if not np.array_equal(verified, current_errors):
            raise RuntimeError(
                f"T3 case {index}: cached portfolio errors disagree with decoder"
            )

        selected_names = [str(variants[pos]["name"]) for pos in selected]
        selected_flags = [int(variants[pos]["flag"]) for pos in selected]
        gate_rows = []
        for seed in GATE_SEEDS:
            errors = cache.errors(seed, 1000, [chosen_spec, best_spec])
            chosen_errors = errors[chosen_spec]
            reference_errors = errors[best_spec]
            row = {
                "seed": seed, "frames": 1000,
                "v19": v19_report(index, seed, chosen_errors),
                "reference": compare(chosen_errors, reference_errors, k),
            }
            gate_rows.append(row)
            print(
                f"T3 case {index} gate s{seed}: portfolio-vs-single "
                f"{row['reference']['gain']:+.1f} "
                f"CI=[{row['reference']['gain_ci_95'][0]:+.1f},"
                f"{row['reference']['gain_ci_95'][1]:+.1f}] "
                f"vs-v19 {row['v19']['gain']:+.1f}",
                flush=True,
            )
        passed = all(
            row["reference"]["gain"] >= 1500.0
            and row["reference"]["gain_ci_95"][0] > 0.0
            for row in gate_rows
        )
        fresh_errors = cache.errors(FRESH_SEED, 300, chosen_spec)[chosen_spec]
        fresh_reference = cache.errors(FRESH_SEED, 300, best_spec)[best_spec]
        portfolio = {
            "case": index,
            "training_seed": TRAIN_SEED,
            "training_frames": frames,
            "candidate_count": len(candidates),
            "variant_count": len(variants),
            "best_single": {
                "name": best_name,
                "flag": best_variant["flag"],
                "config": best_config,
                "training_gain": float(variant_scores[best_position] - baseline_score),
            },
            "selected_names": selected_names,
            "selected_trajectories": [dict(config) for config in chosen_configs],
            "select_unclipped": selected_flags[-1],
            "select_unclipped_flags": selected_flags,
            "training_gain": current_gain,
            "history": history,
            "gate_seeds": gate_rows,
            "gate_passed": bool(passed),
            "fresh_seed": {
                "seed": FRESH_SEED, "frames": 300,
                "v19": v19_report(index, FRESH_SEED, fresh_errors),
                "reference": compare(fresh_errors, fresh_reference, k),
            },
            "rule": (
                "portfolio must gain >= +1500 over the best single trajectory "
                "on both gate seeds with CI low > 0"
            ),
        }
        write_json(ARTIFACTS / f"portfolio_N{index}.json", portfolio)
        merge_json(ARTIFACTS / f"tune_N{index}.json", "t3", {
            "case": index,
            "candidate_count": len(candidates),
            "variant_count": len(variants),
            "best_single_name": best_name,
            "best_single_select_unclipped": best_variant["flag"],
            "selected_names": selected_names,
            "trajectory_count": len(selected),
            "training_gain": current_gain,
            "gate_passed": bool(passed),
        })
        print(
            f"Saved portfolio_N{index}.json with {len(selected)} "
            f"trajectories; gate={passed}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("t1")
    sub.add_parser("t2")
    sub.add_parser("t3")
    sub.add_parser("all")
    args = parser.parse_args()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    if args.stage in ("t1", "all"):
        run_t1()
    if args.stage in ("t2", "all"):
        run_t2()
    if args.stage in ("t3", "all"):
        run_t3()


if __name__ == "__main__":
    main()
