#!/usr/bin/env python3
"""Evaluate one explicit input/answer pair with a decoder binary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

from binary_io import read_hard, run_binary  # noqa: E402
from eval_publish_set import parse_header, score_from_errors  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--answer", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()

    n, k, frames, snr = parse_header(args.input)
    seconds = run_binary(args.binary, args.input, args.output)
    hard = read_hard(args.output, frames, n)
    truth = read_hard(args.answer, frames, n)
    errors = int(np.count_nonzero(hard[:, :k] != truth[:, :k]))
    bits = frames * k
    result = {
        "input": str(args.input),
        "answer": str(args.answer),
        "binary": str(args.binary),
        "n": n,
        "k": k,
        "frames": frames,
        "snr": snr,
        "errors": errors,
        "bits": bits,
        "ber": errors / bits,
        "score": score_from_errors(errors, bits),
        "seconds": round(seconds, 3),
    }
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
