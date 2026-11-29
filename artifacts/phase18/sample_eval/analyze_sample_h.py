#!/usr/bin/env python3
"""Compare published sample parity-check matrices with the bench ensemble."""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

from real_h_generator import generate_h, validate_h  # noqa: E402


def parse_h(path: Path) -> tuple[np.ndarray, int, int, float]:
    with path.open("r", encoding="utf-8") as handle:
        head = handle.readline().split()
        n, k, _frames, snr = int(head[0]), int(head[1]), int(head[2]), float(head[3])
        m = n - k
        h = np.empty((m, n), dtype=np.int8)
        for row in range(m):
            h[row] = np.asarray(handle.readline().split(), dtype=np.int8)
    return h, n, k, snr


def describe(h: np.ndarray, n: int, k: int) -> dict:
    m = n - k
    row_weights = h.sum(axis=1)
    info_weights = h[:, :k].sum(axis=0)
    parity = h[:, k:]
    return {
        "row_weight_counts": dict(sorted(collections.Counter(row_weights.tolist()).items())),
        "info_weight_min": int(info_weights.min()),
        "info_weight_max": int(info_weights.max()),
        "info_weight_mean": float(info_weights.mean()),
        "info_weight_std": float(info_weights.std()),
        "info_weight_counts": dict(
            sorted(collections.Counter(info_weights.tolist()).items())
        ),
        "parity_identity": bool(np.array_equal(parity, np.eye(m, dtype=np.int8))),
        "all_ones_in_info": int(np.count_nonzero(info_weights == m)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for case in sorted(args.directory.glob("*.in")):
        h, n, k, snr = parse_h(case)
        sample = describe(h, n, k)
        bench_h = generate_h(n, k / n, np.random.default_rng(2024), irregular=0.0)
        bench = describe(bench_h, n, k)
        rows.append(
            {
                "case": case.stem,
                "n": n,
                "k": k,
                "snr": snr,
                "sample": sample,
                "bench": bench,
                "same_info_weight_counts": sample["info_weight_counts"]
                == bench["info_weight_counts"],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(
        f"{'case':>4} {'N':>5} {'rate':>5} {'snr':>5} {'rowW':>7} "
        f"{'infoW_min':>9} {'infoW_max':>9} {'infoW_std':>10} {'sameBench':>9}"
    )
    for row in rows:
        s = row["sample"]
        print(
            f"{row['case']:>4} {row['n']:>5} {row['k'] / row['n']:>5.3f} "
            f"{row['snr']:>5.1f} {str(s['row_weight_counts']):>7} "
            f"{s['info_weight_min']:>9} {s['info_weight_max']:>9} "
            f"{s['info_weight_std']:>10.3f} {str(row['same_info_weight_counts']):>9}"
        )


if __name__ == "__main__":
    main()
