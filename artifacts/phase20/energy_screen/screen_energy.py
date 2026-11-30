#!/usr/bin/env python3
"""Label-free exact-energy screen for wider trajectory diversity.

For each changed case, generate candidate trajectories by varying xi, delta,
beta, g, and tau (initial state) around the accepted v21 finalists.  On fresh
unlabeled frames, rank candidates by how often replacing one accepted
trajectory lowers the minimum exact energy over the six trajectories.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

TOOLS = Path(__file__).resolve().parents[3] / "tools"
sys.path.insert(0, str(TOOLS))

import phase17_cpp_eval as ce  # noqa: E402
import phase17_track_t as tt  # noqa: E402
from real_bench import build_case, write_answers, write_input  # noqa: E402

ROOT = TOOLS.parent
CASES = (1, 4, 7, 10)
SCREEN_SEEDS = (911, 1001, 1337)
FRAMES_PER_SEED = 1000
FINALISTS = ROOT / "artifacts/phase18/v21_build/finalist_configs.json"
OUT_DIR = ROOT / "artifacts/phase20/energy_screen"

KNOB_MULTIPLIERS = {
    "tau": (0.7, 0.85, 1.2, 1.4),
    "xi": (0.75, 0.9, 1.1, 1.25),
    "delta": (0.8, 0.9, 1.1, 1.2),
    "beta": (0.8, 0.9, 1.1, 1.2),
    "g": (0.94, 0.97, 1.02, 1.05),
}


def case_dims(case: int) -> tuple[int, int, float]:
    row = ce.v19_manifest()["cases"][case - 1]
    return int(row["n"]), int(row["k"]), float(row["snr"])


def accepted_configs(case: int) -> list[dict[str, Any]]:
    data = json.loads(FINALISTS.read_text(encoding="utf-8"))
    return [ce.clean_config(config) for config in data[str(case)]["trajectories"]]


def enumerate_candidates(case: int, base: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = {tt.config_key(config) for config in base}
    candidates: list[dict[str, Any]] = []
    for base_index, config in enumerate(base):
        for knob, multipliers in KNOB_MULTIPLIERS.items():
            for multiplier in multipliers:
                trial = dict(config)
                trial[knob] = round(float(config[knob]) * multiplier, 12)
                key = tt.config_key(trial)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(
                    {
                        "config": trial,
                        "base_index": base_index,
                        "knob": knob,
                        "multiplier": multiplier,
                        "spec": tt.spec_for(case, trial),
                        "config_key": key,
                    }
                )
    return candidates


def make_unlabeled_input(case: int, seed: int, frames: int) -> Path:
    n, k, snr = case_dims(case)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"unlabeled_N{case}_s{seed}_f{frames}.in"
    if path.exists():
        return path
    generated = build_case(
        n, k, frames, snr, seed, noise_scale=1.001120, llr_sigma="nominal"
    )
    body = OUT_DIR / f"unlabeled_N{case}_s{seed}_f{frames}.body"
    dummy_path = OUT_DIR / f"unlabeled_N{case}_s{seed}_f{frames}.dummy"
    write_input(generated, body)
    dummy = {
        "b": frames,
        "n": n,
        "answers": np.zeros((frames, n), dtype=np.int8),
    }
    write_answers(dummy, dummy_path)
    path.write_text(
        body.read_text(encoding="utf-8") + dummy_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return path


def evaluate_energies(
    exe: Path,
    input_path: Path,
    specs: list[str],
    frames: int,
    workers: int,
) -> np.ndarray:
    energies = np.empty((len(specs), frames), dtype=np.float64)
    chunks = [(start, [specs[start]]) for start in range(len(specs))]

    def work(item: tuple[int, list[str]]) -> tuple[int, np.ndarray]:
        start, chunk = item
        _errors, chunk_energies = ce.evaluate_hards(exe, input_path, chunk)
        return start, np.asarray(chunk_energies[0], dtype=np.float64)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start, values in pool.map(work, chunks):
            if values.size != frames:
                raise RuntimeError(f"expected {frames} energies, got {values.size}")
            energies[start] = values
    return energies


def screen_case(case: int, frames: int, seeds: tuple[int, ...], workers: int) -> dict[str, Any]:
    base = accepted_configs(case)
    base_specs = [tt.spec_for(case, config) for config in base]
    candidates = enumerate_candidates(case, base)
    all_specs = base_specs + [row["spec"] for row in candidates]
    exe = tt.build_exe(case, tt.Registry(case), f"p20_screen_N{case}", "shared_exact")

    energy_blocks: list[np.ndarray] = []
    for seed in seeds:
        input_path = make_unlabeled_input(case, seed, frames)
        energy_blocks.append(evaluate_energies(exe, input_path, all_specs, frames, workers))
        print(f"case {case} seed {seed}: evaluated {len(all_specs)} specs", flush=True)
    stacked = np.concatenate(energy_blocks, axis=1)
    base_energy = stacked[:6]
    cand_energy = stacked[6:]
    base_min = base_energy.min(axis=0)

    ranked: list[dict[str, Any]] = []
    for index, row in enumerate(candidates):
        candidate_energy = cand_energy[index]
        best: dict[str, Any] | None = None
        for replaced in range(6):
            remaining_min = np.delete(base_energy, replaced, axis=0).min(axis=0)
            new_min = np.minimum(remaining_min, candidate_energy)
            improvement = base_min - new_min
            count = int(np.count_nonzero(improvement > 1e-9))
            average = float(improvement.mean())
            entry = {
                "replaced": replaced,
                "improve_frames": count,
                "improve_fraction": count / float(stacked.shape[1]),
                "average_reduction": average,
            }
            if best is None or (
                entry["improve_fraction"],
                entry["average_reduction"],
            ) > (
                best["improve_fraction"],
                best["average_reduction"],
            ):
                best = entry
        if best is None:
            continue
        ranked.append({**row, **best})

    ranked.sort(
        key=lambda row: (
            row["improve_fraction"],
            row["average_reduction"],
        ),
        reverse=True,
    )
    for position, row in enumerate(ranked):
        row["rank"] = position + 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_DIR / f"screen_energies_N{case}.npz",
        base_specs=np.asarray(base_specs),
        candidate_specs=np.asarray([row["spec"] for row in candidates]),
        base_energy=base_energy,
        candidate_energy=cand_energy,
    )
    result = {
        "case": case,
        "seeds": list(seeds),
        "frames_per_seed": frames,
        "total_frames": int(stacked.shape[1]),
        "exe": str(exe),
        "candidate_count": len(candidates),
        "base_specs": base_specs,
        "top": ranked[:40],
    }
    print(
        f"case {case}: top improve_fraction={ranked[0]['improve_fraction']:.4f} "
        f"avg_reduction={ranked[0]['average_reduction']:.2f} "
        f"knob={ranked[0]['knob']} x{ranked[0]['multiplier']} "
        f"replace={ranked[0]['replaced']}",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, nargs="+", default=list(CASES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SCREEN_SEEDS))
    parser.add_argument("--frames", type=int, default=FRAMES_PER_SEED)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    results = [
        screen_case(case, args.frames, tuple(args.seeds), args.workers)
        for case in args.cases
    ]
    path = OUT_DIR / "energy_screen_results.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
