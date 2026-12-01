#!/usr/bin/env python3
"""Dump six final candidates, exact energies, and soft features on cached frames."""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[3] / "tools"
sys.path.insert(0, str(TOOLS))

import phase17_cpp_eval as ce  # noqa: E402
import phase17_track_t as tt  # noqa: E402
from baseline_cache import cache_path  # noqa: E402
from binary_io import read_hard  # noqa: E402
from real_bench import build_case  # noqa: E402

ROOT = TOOLS.parent
MAGIC = 0x50443139
CASES = (1, 4, 7, 10)
SEEDS = (911, 2024, 31337, 6060)
FRAMES = {
    911: {case: tt.training_frames(case) for case in CASES},
    2024: {case: 1000 for case in CASES},
    31337: {case: 1000 for case in CASES},
    6060: {case: 300 for case in CASES},
}
EXE = ROOT / "artifacts/phase19/candidate_scorer/v21_dump.exe"
OUT_DIR = ROOT / "artifacts/phase19/candidate_scorer/dumps"


def cached_answers(case: int, seed: int, frames: int) -> tuple[np.ndarray, int, int, float]:
    manifest_case = ce.v19_manifest()["cases"][case - 1]
    n, k, snr = int(manifest_case["n"]), int(manifest_case["k"]), float(manifest_case["snr"])
    cached = int(np.load(cache_path(ce.V19_CACHE, n, k, seed)).size)
    if not 1 <= frames <= cached:
        raise ValueError(f"case {case} seed {seed}: requested {frames}, cached {cached}")
    generated = build_case(
        n, k, cached, snr, seed, noise_scale=1.001120, llr_sigma="nominal"
    )
    return np.asarray(generated["answers"][:frames, :k], dtype=np.int8), n, k, snr


def read_dump(path: Path, frames: int, k: int, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    energies = np.empty((frames, count), dtype=np.float64)
    mean_abs = np.empty((frames, count), dtype=np.float64)
    sat_frac = np.empty((frames, count), dtype=np.float64)
    hards = np.empty((frames, count, k), dtype=np.int8)
    with path.open("rb") as handle:
        header = struct.unpack("<6i", handle.read(24))
        if header[0] != MAGIC or header[1] != 1:
            raise RuntimeError(f"bad dump header: {header}")
        if header[3] != k or header[4] != frames or header[5] != count:
            raise RuntimeError(f"dump header mismatch: {header}")
        for frame in range(frames):
            for traj in range(count):
                values = struct.unpack("<3d", handle.read(24))
                energies[frame, traj] = values[0]
                mean_abs[frame, traj] = values[1]
                sat_frac[frame, traj] = values[2]
                bits = np.frombuffer(handle.read(k), dtype=np.uint8)
                if bits.size != k:
                    raise RuntimeError(f"short candidate bits at {frame}/{traj}")
                hards[frame, traj] = bits.astype(np.int8)
        if handle.read(1):
            raise RuntimeError("trailing dump bytes")
    return energies, mean_abs, sat_frac, hards


def run_one(case: int, seed: int, frames: int) -> dict:
    answers, n, k, _snr = cached_answers(case, seed, frames)
    input_path = ce.prepare_input(case, seed, frames)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_path = OUT_DIR / f"dump_N{case}_s{seed}_f{frames}.bin"
    result_path = OUT_DIR / f"dump_N{case}_s{seed}_f{frames}.npz"

    env = os.environ.copy()
    env["TAP_DIAG_PATH"] = str(dump_path)
    with tempfile.TemporaryDirectory(prefix=f"p19_dump_N{case}_s{seed}_") as tmp:
        output_path = Path(tmp) / "decoded.txt"
        with input_path.open("rb") as fin, output_path.open("wb") as fout:
            subprocess.run([str(EXE)], stdin=fin, stdout=fout, env=env, check=True)
        decoded = read_hard(output_path, frames, n)

    energies, mean_abs, sat_frac, hards = read_dump(dump_path, frames, k, 6)
    errors = np.count_nonzero(hards != answers[:, None, :], axis=2).astype(np.int64)
    selected = np.argmin(energies, axis=1)
    selected_errors = errors[np.arange(frames), selected]
    oracle_errors = errors.min(axis=1)

    selected_hards = hards[np.arange(frames), selected]
    if not np.array_equal(selected_hards, decoded[:, :k]):
        raise RuntimeError(f"case {case} seed {seed}: dump selection != binary output")

    np.savez(
        result_path,
        case=np.int64(case),
        seed=np.int64(seed),
        frames=np.int64(frames),
        n=np.int64(n),
        k=np.int64(k),
        errors=errors,
        energy=energies,
        mean_abs=mean_abs,
        sat_frac=sat_frac,
        hards=hards,
        answers=answers.astype(np.int8),
        selected=selected.astype(np.int64),
        selected_errors=selected_errors,
        oracle_errors=oracle_errors,
    )

    realized_score = tt.score(selected_errors, k)
    oracle_score = tt.score(oracle_errors, k)
    return {
        "case": case,
        "seed": seed,
        "frames": frames,
        "realized_errors": int(selected_errors.sum()),
        "oracle_errors": int(oracle_errors.sum()),
        "oracle_minus_realized_score": oracle_score - realized_score,
        "result": str(result_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, nargs="+", default=list(CASES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()

    rows = []
    for seed in args.seeds:
        for case in args.cases:
            frames = FRAMES[seed][case]
            row = run_one(case, seed, frames)
            rows.append(row)
            print(
                f"N{case:<2} s{seed:<5} f{frames:<4} realized={row['realized_errors']:>6} "
                f"oracle={row['oracle_errors']:>6} gap={row['oracle_minus_realized_score']:>9,.0f}",
                flush=True,
            )
    summary = OUT_DIR / "dump_summary.json"
    summary.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {summary}")


if __name__ == "__main__":
    main()
