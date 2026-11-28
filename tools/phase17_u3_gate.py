#!/usr/bin/env python3
"""U3 pilot gate: learned exact numpy decoder versus accepted v19 on case 4."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import phase15_common as pc  # noqa: E402
from unfold_kspin_torch import (  # noqa: E402
    KSpinUnfolded,
    decode_exact,
    load_v19_params,
)

ROOT = TOOLS_DIR.parent
DEFAULT_CACHE = ROOT / "artifacts" / "phase17" / "track_u" / "v19_cache"
DEFAULT_OUT = ROOT / "artifacts" / "phase17" / "u3_gate.json"


def info_columns(h: np.ndarray, k: int) -> np.ndarray:
    return np.array([np.flatnonzero(row[:k]) for row in h], dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "artifacts" / "phase17" / "unfold_N1296.pt")
    parser.add_argument("--case", type=int, default=4)
    parser.add_argument("--n", type=int, default=1296)
    parser.add_argument("--k", type=int, default=648)
    parser.add_argument("--snr", type=float, default=6.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2024, 31337])
    parser.add_argument("--fresh-seed", type=int, default=6060)
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--min-gain", type=float, default=2000.0)
    parser.add_argument("--v19-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--bootstrap-seed", type=int, default=5150)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    n, k, snr = int(args.n), int(args.k), float(args.snr)
    v19 = load_v19_params(args.case)
    model = KSpinUnfolded(k=k, base_params=v19, steps=50, dtype=torch.float64)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    params = model.effective_values()

    results = []
    for seed in [*args.seeds, args.fresh_seed]:
        workspace = pc.CaseWorkspace(
            n=n, k=k, seed=int(seed), frames=int(args.frames), snr=snr,
            cache_dir=Path(args.v19_cache),
        )
        hard = decode_exact(
            workspace.case["llr"], info_columns(workspace.case["h"], k), k,
            workspace.tables, params, steps=50,
        )
        errors = pc.per_frame_errors(hard, workspace.case)
        report = pc.gain_report(workspace, errors, args.bootstrap_seed)
        gain = float(report["gain"])
        low, high = report["gain_ci_95"]
        fresh = seed == args.fresh_seed
        gate_passed = bool(gain > 0.0) if fresh else bool(
            gain >= float(args.min_gain) and low > 0.0
        )
        entry = {
            "seed": int(seed),
            "role": "fresh" if fresh else "required",
            "frames": workspace.frames,
            **report,
            "gate_passed": gate_passed,
        }
        results.append(entry)
        print(
            f"seed {seed:>5d} ({entry['role']:>8s}): gain {gain:+10.2f} "
            f"CI=[{low:+.2f},{high:+.2f}] errors "
            f"{report['baseline_errors']}->{report['candidate_errors']} "
            f"{'PASS' if gate_passed else 'FAIL'}",
            flush=True,
        )

    all_passed = all(entry["gate_passed"] for entry in results)
    payload = {
        "version": "phase17-u3",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_step": checkpoint.get("step"),
        "baseline": "artifacts/phase17/v19_cache copied from phase12-tap-tuning/artifacts/baseline_cache_v19 (compiled v19 binary)",
        "required_seeds": args.seeds,
        "fresh_seed": args.fresh_seed,
        "frames": int(args.frames),
        "min_gain": float(args.min_gain),
        "ci_level": 0.95,
        "results": results,
        "all_passed": bool(all_passed),
        "recommendation": "PASS track U" if all_passed else "KILL track U",
    }
    pc.write_json(Path(args.output), payload)
    print(f"Saved {args.output}", flush=True)
    print(f"all_passed={all_passed}: {payload['recommendation']}", flush=True)
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
