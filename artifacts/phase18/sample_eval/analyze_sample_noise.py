#!/usr/bin/env python3
"""Compare published sample headers/raw noise with the bench assumptions."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[3] / "tools"
sys.path.insert(0, str(TOOLS))

from real_qam_channel import theoretical_raw_ber  # noqa: E402

BENCH_NOISE_SCALE = 1.00112
NOMINAL_RATE_SNR = {324 / 648: 6.0, 432 / 648: 9.0, 486 / 648: 10.5}


def parse_case(path: Path, answer_path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        header = handle.readline().split()
        n, k, frames, snr = int(header[0]), int(header[1]), int(header[2]), float(header[3])
        m = n - k
        for _ in range(m):
            handle.readline()
        llr = np.empty((frames, n), dtype=np.float64)
        for frame in range(frames):
            llr[frame] = np.asarray(handle.readline().split(), dtype=np.float64)
        # Generator rows are not needed for raw-channel statistics.

    truth = np.empty((frames, n), dtype=np.int8)
    with answer_path.open("r", encoding="utf-8") as handle:
        for frame in range(frames):
            truth[frame] = np.asarray(handle.readline().split(), dtype=np.int8)

    hard = (llr < 0).astype(np.int8)
    all_errors = int(np.count_nonzero(hard != truth))
    info_errors = int(np.count_nonzero(hard[:, :k] != truth[:, :k]))
    parity_errors = all_errors - info_errors
    return {
        "case": path.stem,
        "n": n,
        "k": k,
        "rate": k / n,
        "frames": frames,
        "snr": snr,
        "all_errors": all_errors,
        "all_bits": frames * n,
        "info_errors": info_errors,
        "info_bits": frames * k,
        "parity_errors": parity_errors,
        "parity_bits": frames * (n - k),
        "raw_ber": all_errors / (frames * n),
        "info_raw_ber": info_errors / (frames * k),
        "parity_raw_ber": parity_errors / (frames * (n - k)),
        "llr_mean_abs": float(np.mean(np.abs(llr))),
    }


def invert_noise_scale(raw_ber: float, snr: float) -> float:
    lo, hi = 0.05, 5.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if theoretical_raw_ber(mid, snr) < raw_ber:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def invert_snr(raw_ber: float, noise_scale: float) -> float:
    lo, hi = 0.0, 30.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if theoretical_raw_ber(noise_scale, mid) < raw_ber:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--root-publish", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for case in sorted(args.directory.glob("*.in")):
        rows.append(parse_case(case, case.with_suffix(".a")))
    if args.root_publish is not None:
        rows.append(parse_case(args.root_publish, args.root_publish.with_suffix(".ans")))

    for row in rows:
        rate = row["rate"]
        nominal = next(
            (s for r, s in NOMINAL_RATE_SNR.items() if abs(rate - r) < 1e-9),
            None,
        )
        row["nominal_snr"] = nominal
        row["snr_delta_vs_nominal"] = row["snr"] - nominal if nominal is not None else None
        row["bench_raw_ber_at_header_snr"] = theoretical_raw_ber(
            BENCH_NOISE_SCALE, row["snr"]
        )
        row["bench_raw_ber_at_nominal_snr"] = (
            theoretical_raw_ber(BENCH_NOISE_SCALE, nominal) if nominal is not None else None
        )
        row["observed_to_bench_header_ratio"] = (
            row["raw_ber"] / row["bench_raw_ber_at_header_snr"]
        )
        row["effective_noise_scale"] = invert_noise_scale(row["raw_ber"], row["snr"])
        row["effective_snr_at_bench_scale"] = invert_snr(
            row["raw_ber"], BENCH_NOISE_SCALE
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    header = (
        f"{'case':>4} {'N':>5} {'R':>5} {'snr':>5} {'nom':>5} {'dSNR':>6} "
        f"{'rawBER':>9} {'bench@hdr':>9} {'bench@nom':>9} {'obs/bench':>9} {'effScale':>8}"
    )
    print(header)
    for row in rows:
        print(
            f"{row['case']:>4} {row['n']:>5} {row['rate']:>5.3f} {row['snr']:>5.1f} "
            f"{(row['nominal_snr'] or float('nan')):>5.1f} "
            f"{(row['snr_delta_vs_nominal'] or float('nan')):>6.1f} "
            f"{row['raw_ber']:>9.5f} {row['bench_raw_ber_at_header_snr']:>9.5f} "
            f"{(row['bench_raw_ber_at_nominal_snr'] or float('nan')):>9.5f} "
            f"{row['observed_to_bench_header_ratio']:>9.3f} "
            f"{row['effective_noise_scale']:>8.4f}"
        )


if __name__ == "__main__":
    main()
