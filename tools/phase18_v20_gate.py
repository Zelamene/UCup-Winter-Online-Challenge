#!/usr/bin/env python3
"""Gate two binaries against each other on identical bench frames.

Defaults compare a candidate with accepted v20 on seeds 2024/31337 at 1,000
frames.  Changed cases require a paired-bootstrap gain at least --min-gain with
a positive 95% lower bound; unchanged cases must be byte-identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

from binary_io import read_hard, run_binary, write_input  # noqa: E402
from real_bench import N_VALUES, RATE_SNR_DB, build_case  # noqa: E402

ROOT = TOOLS_DIR.parent
SCORE_SCALE = 100_000.0
NOISE_SCALE = 1.001120


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score_of(errors: int, total: int) -> float:
    ber = max(errors / total, 1.0 / total)
    return -SCORE_SCALE * math.log10(ber)


def paired_bootstrap_ci(
    base_errors: np.ndarray, cand_errors: np.ndarray, k: int, samples: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    frames = len(base_errors)
    total = frames * k
    indices = rng.integers(0, frames, size=(samples, frames))
    base_scores = np.array([
        score_of(int(base_errors[row].sum()), total) for row in indices
    ])
    cand_scores = np.array([
        score_of(int(cand_errors[row].sum()), total) for row in indices
    ])
    deltas = cand_scores - base_scores
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def run_case(binary: Path, case: dict, workdir: Path, tag: str) -> tuple[np.ndarray, bytes]:
    input_path = workdir / f"{tag}.in"
    output_path = workdir / f"{tag}.out"
    write_input(case, input_path)
    run_binary(binary, input_path, output_path)
    hard = read_hard(output_path, case["b"], case["n"])
    return hard, output_path.read_bytes()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-binary", type=Path, required=True)
    parser.add_argument("--candidate-binary", type=Path, required=True)
    parser.add_argument("--changed-cases", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2024, 31337])
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--min-gain", type=float, default=1500.0)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    changed = set(args.changed_cases)
    results: list[dict] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="phase18_gate_", dir=args.output.parent) as tmp:
        workdir = Path(tmp)
        for seed in args.seeds:
            case_index = 0
            seed_passed = True
            for n in N_VALUES:
                for rate, snr in RATE_SNR_DB:
                    case_index += 1
                    k = int(round(n * rate))
                    case = build_case(
                        n, k, args.frames, snr, seed,
                        noise_scale=NOISE_SCALE, llr_sigma="nominal",
                    )
                    base_hard, base_bytes = run_case(
                        args.base_binary, case, workdir, f"s{seed}_c{case_index}_base"
                    )
                    cand_hard, cand_bytes = run_case(
                        args.candidate_binary, case, workdir, f"s{seed}_c{case_index}_cand"
                    )
                    base_errors = np.count_nonzero(
                        base_hard[:, :k] != case["answers"][:, :k], axis=1
                    ).astype(np.int64)
                    cand_errors = np.count_nonzero(
                        cand_hard[:, :k] != case["answers"][:, :k], axis=1
                    ).astype(np.int64)
                    byte_identical = base_bytes == cand_bytes
                    total = args.frames * k
                    base_score = score_of(int(base_errors.sum()), total)
                    cand_score = score_of(int(cand_errors.sum()), total)
                    entry: dict = {
                        "seed": int(seed),
                        "case": case_index,
                        "n": int(n),
                        "k": int(k),
                        "frames": int(args.frames),
                        "changed": case_index in changed,
                        "byte_identical": byte_identical,
                        "baseline_score": base_score,
                        "candidate_score": cand_score,
                        "gain": cand_score - base_score,
                        "baseline_errors": int(base_errors.sum()),
                        "candidate_errors": int(cand_errors.sum()),
                    }
                    if case_index in changed:
                        low, high = paired_bootstrap_ci(
                            base_errors, cand_errors, k,
                            args.bootstrap_resamples, 5150 + int(seed) + case_index,
                        )
                        entry["gain_ci_95"] = [low, high]
                        entry["gate_passed"] = bool(
                            entry["gain"] >= args.min_gain and low > 0.0
                        )
                    else:
                        entry["gain_ci_95"] = None
                        entry["gate_passed"] = bool(byte_identical)
                    seed_passed = seed_passed and entry["gate_passed"]
                    results.append(entry)
                    print(
                        f"seed {seed} case {case_index:>2d} "
                        f"{'changed' if case_index in changed else 'same'}: "
                        f"{entry['gain']:+9.1f} "
                        f"CI={format(entry['gain_ci_95'], '')} "
                        f"({'PASS' if entry['gate_passed'] else 'FAIL'})",
                        flush=True,
                    )
            print(f"seed {seed}: {'PASS' if seed_passed else 'FAIL'}", flush=True)

    payload = {
        "base_binary": str(args.base_binary.resolve()),
        "base_sha256": sha256(args.base_binary),
        "candidate_binary": str(args.candidate_binary.resolve()),
        "candidate_sha256": sha256(args.candidate_binary),
        "changed_cases": sorted(changed),
        "seeds": args.seeds,
        "frames": args.frames,
        "min_gain": args.min_gain,
        "bootstrap_resamples": args.bootstrap_resamples,
        "noise_scale": NOISE_SCALE,
        "results": results,
        "all_passed": all(item["gate_passed"] for item in results),
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved {args.output}: all_passed={payload['all_passed']}")
    if not payload["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
