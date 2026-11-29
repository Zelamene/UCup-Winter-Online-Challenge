#!/usr/bin/env python3
"""Probe v21 nominal-SNR score versus check-row weight on one bench case."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

from binary_io import read_hard, run_binary, write_input  # noqa: E402
from real_bench import write_answers  # noqa: E402
from real_qam_channel import generate_llrs  # noqa: E402

NOISE_SCALE = 1.00112


def build_h(n: int, k: int, row_weight: int, rng: np.random.Generator) -> np.ndarray:
    m = n - k
    info_row_weight = row_weight - 1
    total = info_row_weight * m
    base, remainder = divmod(total, k)
    weights = np.full(k, base, dtype=np.int64)
    if remainder:
        weights[rng.permutation(k)[:remainder]] += 1

    demand = weights.copy()
    a = np.zeros((m, k), dtype=np.int8)
    for row in range(m):
        rows_left = m - row
        urgent = np.flatnonzero(demand == rows_left)
        if urgent.size > info_row_weight:
            raise RuntimeError("infeasible column demands")
        chosen = [int(v) for v in urgent]
        slots = info_row_weight - len(chosen)
        if slots:
            pool = np.flatnonzero(demand > 0)
            if urgent.size:
                pool = pool[~np.isin(pool, urgent)]
            probability = demand[pool].astype(np.float64)
            probability /= probability.sum()
            chosen.extend(int(v) for v in rng.choice(pool, slots, replace=False, p=probability))
        if len(chosen) != info_row_weight or len(set(chosen)) != info_row_weight:
            raise RuntimeError("duplicate info columns")
        a[row, chosen] = 1
        demand[chosen] -= 1
    if np.any(demand != 0):
        raise RuntimeError("unmet column demand")
    return np.concatenate((a, np.eye(m, dtype=np.int8)), axis=1).astype(np.int8)


def build_case(n: int, k: int, frames: int, snr: float, seed: int, row_weight: int) -> dict:
    rng = np.random.default_rng(seed)
    h = build_h(n, k, row_weight, rng)
    m = n - k
    a = h[:, :k]
    g = np.concatenate((np.eye(k, dtype=np.int8), a.T.astype(np.int8)), axis=1)
    info = rng.integers(0, 2, size=(frames, k), dtype=np.int8)
    parity = (info.astype(np.int16) @ a.T.astype(np.int16) % 2).astype(np.int8)
    answers = np.concatenate((info, parity), axis=1)
    llr = generate_llrs(
        answers,
        snr,
        rng,
        noise_scale=NOISE_SCALE,
        llr_sigma="nominal",
    )
    return {
        "n": n,
        "k": k,
        "b": frames,
        "snr_db": float(snr),
        "h": h,
        "g": g,
        "llr": llr,
        "answers": answers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--n", type=int, default=648)
    parser.add_argument("--k", type=int, default=324)
    parser.add_argument("--snr", type=float, default=6.0)
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--row-weights", type=int, nargs="+", default=[6, 7, 8, 9])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    results = []
    with tempfile.TemporaryDirectory(prefix="row_weight_probe_") as tmp:
        work = Path(tmp)
        for row_weight in args.row_weights:
            case = build_case(args.n, args.k, args.frames, args.snr, args.seed, row_weight)
            input_path = work / f"case_rw{row_weight}.in"
            answer_path = work / f"case_rw{row_weight}.a"
            output_path = work / f"case_rw{row_weight}.out"
            write_input(case, input_path)
            write_answers(case, answer_path)
            seconds = run_binary(args.binary, input_path, output_path)
            hard = read_hard(output_path, args.frames, args.n)
            errors = int(np.count_nonzero(hard[:, : args.k] != case["answers"][:, : args.k]))
            bits = args.frames * args.k
            ber = errors / bits
            score = -100_000.0 * math.log10(ber)
            result = {
                "row_weight": row_weight,
                "n": args.n,
                "k": args.k,
                "snr": args.snr,
                "frames": args.frames,
                "seed": args.seed,
                "errors": errors,
                "bits": bits,
                "ber": ber,
                "score": score,
                "seconds": round(seconds, 3),
            }
            results.append(result)
            print(
                f"rowW={row_weight}: errors={errors:6d} ber={ber:.5f} "
                f"score={score:,.0f} seconds={seconds:.2f}",
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
