#!/usr/bin/env python3
"""U2 trainer for the unfolded K-spin taps on case 4 (N=1296, K=648).

Training frames are always fresh: minibatch ``i`` uses
``real_bench.build_case(seed=1_000_000 + i, noise_scale=1.00112,
llr_sigma='nominal')``.  Every 50 minibatches the exact numpy decoder is run on
the fixed held-out seed 4242 and the best-held-out-BER checkpoint is written.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import phase15_common as pc  # noqa: E402
from qam_pairs import pair_tables  # noqa: E402
from real_bench import build_case  # noqa: E402
from unfold_kspin_torch import (  # noqa: E402
    KSpinUnfolded,
    decode_exact,
    load_v19_params,
)

ROOT = TOOLS_DIR.parent
DEFAULT_CACHE = ROOT / "artifacts" / "phase17" / "v19_cache"
DEFAULT_OUT = ROOT / "artifacts" / "phase17"


def info_columns(h: np.ndarray, k: int) -> np.ndarray:
    return np.array([np.flatnonzero(row[:k]) for row in h], dtype=np.int64)


def held_out_errors(
    workspace: pc.CaseWorkspace,
    k: int,
    params: dict,
    steps: int,
) -> tuple[np.ndarray, float]:
    hard = decode_exact(
        workspace.case["llr"], info_columns(workspace.case["h"], k), k,
        workspace.tables, params, steps=steps,
    )
    errors = pc.per_frame_errors(hard, workspace.case)
    ber = float(errors.sum()) / (workspace.frames * k)
    return errors, ber


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, default=4)
    parser.add_argument("--n", type=int, default=1296)
    parser.add_argument("--k", type=int, default=648)
    parser.add_argument("--snr", type=float, default=6.0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--minibatches", type=int, default=800)
    parser.add_argument("--start-step", type=int, default=0,
                        help="absolute step of the first minibatch in this invocation")
    parser.add_argument("--total-minibatches", type=int, default=None,
                        help="cosine horizon when continuing a previous run")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--settle-at", type=int, default=None,
                        help="minibatch at which kappa goes 4 -> 8 (default: half of run)")
    parser.add_argument("--kappa-early", type=float, default=4.0)
    parser.add_argument("--kappa-late", type=float, default=8.0)
    parser.add_argument("--tail-weight", type=float, default=0.2)
    parser.add_argument("--seed-start", type=int, default=1_000_000)
    parser.add_argument("--heldout-seed", type=int, default=4242)
    parser.add_argument("--heldout-frames", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--v19-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT / "unfold_N1296.pt")
    parser.add_argument("--report", type=Path, default=DEFAULT_OUT / "unfold_N1296.json")
    parser.add_argument("--init-checkpoint", type=Path, default=None,
                        help="latest checkpoint to continue from")
    parser.add_argument("--latest-checkpoint", type=Path, default=None,
                        help="where to write the end-of-segment state (may be resumed)")
    parser.add_argument("--best-checkpoint", type=Path, default=None,
                        help="held-out-best checkpoint whose metadata is preserved")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--anomaly", action="store_true", help="enable autograd anomaly detection")
    args = parser.parse_args()

    if args.anomaly:
        torch.autograd.set_detect_anomaly(True, check_nan=False)
    torch.set_num_threads(max(1, int(args.threads)))
    n, k, snr, steps = int(args.n), int(args.k), float(args.snr), int(args.steps)
    total = int(args.minibatches)
    start_step = int(args.start_step)
    total_steps = int(args.total_minibatches) if args.total_minibatches is not None else start_step + total
    if total_steps < start_step + total:
        raise ValueError("--total-minibatches must cover this segment")
    settle_at = int(args.settle_at) if args.settle_at is not None else total_steps // 2
    out_path = Path(args.output)
    report_path = Path(args.report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    v19 = load_v19_params(args.case)
    model = KSpinUnfolded(k=k, base_params=v19, steps=steps, dtype=torch.float64)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(args.lr))
    if args.init_checkpoint is not None:
        payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model_state_dict"])
        if "optimizer_state_dict" in payload:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        print(f"Initialised from {args.init_checkpoint} "
              f"(checkpoint step {payload.get('step', '?')})", flush=True)
    model.double()

    heldout = pc.CaseWorkspace(
        n=n, k=k, seed=int(args.heldout_seed), frames=int(args.heldout_frames),
        snr=snr, cache_dir=Path(args.v19_cache),
    )
    initial_errors, initial_ber = held_out_errors(
        heldout, k, model.effective_values(), steps
    )
    v19_errors = heldout.baseline_errors
    fresh = start_step == 0 and args.init_checkpoint is None
    if fresh and not np.array_equal(initial_errors, v19_errors):
        raise RuntimeError(
            "step-0 exact numpy decoder disagrees with the v19 binary cache "
            f"({int(initial_errors.sum())} vs {int(v19_errors.sum())} errors)"
        )
    print(
        f"step {start_step}: held-out BER {initial_ber:.9f} "
        f"({int(initial_errors.sum())} errors)"
        + (" matches v19 cache exactly" if fresh else ""),
        flush=True,
    )

    best_path = Path(args.best_checkpoint) if args.best_checkpoint is not None else out_path
    have_best = False
    if args.init_checkpoint is not None and best_path.exists():
        metadata = torch.load(best_path, map_location="cpu", weights_only=False)
        best_errors = int(metadata["heldout_errors"])
        best_step = int(metadata["step"])
        best_ber = float(metadata["heldout_ber"])
        best_effective = metadata["effective_params"]
        best_logs = metadata["log_params"]
        have_best = True
        print(
            f"Preserving global best: {best_errors} errors at step {best_step}", flush=True
        )
    if not have_best:
        best_errors = int(initial_errors.sum())
        best_step = start_step
        best_ber = initial_ber
        best_effective = model.effective_values()
        best_logs = model.log_values()
    heldout_curve = [{"step": start_step, "errors": int(initial_errors.sum()), "ber": initial_ber,
                      "v19_errors": int(v19_errors.sum()),
                      "v19_ber": float(v19_errors.sum()) / (heldout.frames * k)}]
    training_curve: list[dict] = []

    def save_best(step: int, errors: np.ndarray, ber: float) -> None:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "step": int(step),
                "heldout_errors": int(errors.sum()),
                "heldout_ber": float(ber),
                "effective_params": model.effective_values(),
                "log_params": model.log_values(),
                "base_params": v19,
                "case": {"n": n, "k": k, "snr": snr, "case_index": int(args.case)},
            },
            out_path,
        )

    if not have_best:
        save_best(start_step, initial_errors, initial_ber)

    started = time.perf_counter()
    for index in range(total):
        progress = (start_step + index) / max(1, total_steps - 1)
        lr = float(args.min_lr) + 0.5 * (float(args.lr) - float(args.min_lr)) * (
            1.0 + math.cos(math.pi * progress)
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        kappa = (
            float(args.kappa_early)
            if start_step + index < settle_at
            else float(args.kappa_late)
        )

        case = build_case(
            n, k, int(args.batch), snr, int(args.seed_start) + index,
            noise_scale=1.001120, llr_sigma="nominal",
        )
        h_info = info_columns(case["h"], k)
        tables = pair_tables(case["llr"], snr)
        L = torch.from_numpy(np.asarray(case["llr"], dtype=np.float64))
        H = torch.from_numpy(h_info)
        pair_tensors = tuple(torch.from_numpy(np.asarray(table, dtype=np.float64)) for table in tables)
        truth = torch.from_numpy(
            (1.0 - 2.0 * case["answers"][:, :k].astype(np.float64))
        )

        x_final, _hard, tail = model(
            L, H, pair_tensors, return_hard=False, return_tail=True
        )
        final_loss = F.softplus(-kappa * x_final * truth).mean()
        tail_loss = F.softplus(-kappa * tail * truth[None, :, :]).mean()
        loss = final_loss + float(args.tail_weight) * tail_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.clamp_to_base()

        training_curve.append({
            "step": start_step + index + 1,
            "loss": float(loss.detach()),
            "final_loss": float(final_loss.detach()),
            "tail_loss": float(tail_loss.detach()),
            "kappa": kappa,
            "lr": lr,
        })
        if (index + 1) % int(args.log_every) == 0:
            elapsed = time.perf_counter() - started
            print(
                f"step {start_step + index + 1:>4d}/{total_steps}: loss {float(loss.detach()):.6f} "
                f"kappa {kappa:g} lr {lr:.2e} elapsed {elapsed:.0f}s",
                flush=True,
            )

        if (start_step + index + 1) % int(args.eval_every) == 0 or index + 1 == total:
            errors, ber = held_out_errors(
                heldout, k, model.effective_values(), steps
            )
            count = int(errors.sum())
            heldout_curve.append({
                "step": start_step + index + 1,
                "errors": count,
                "ber": ber,
                "v19_errors": int(v19_errors.sum()),
                "v19_ber": float(v19_errors.sum()) / (heldout.frames * k),
            })
            improved = count < best_errors
            if improved:
                best_errors, best_step, best_ber = count, start_step + index + 1, ber
                best_effective = model.effective_values()
                best_logs = model.log_values()
                save_best(start_step + index + 1, errors, ber)
            print(
                f"  held-out step {start_step + index + 1:>4d}: BER {ber:.9f} ({count} errors) "
                f"best {best_errors} @ {best_step} "
                f"{'SAVED' if improved else ''}",
                flush=True,
            )

    elapsed = time.perf_counter() - started
    if args.latest_checkpoint is not None:
        latest_path = Path(args.latest_checkpoint)
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "step": start_step + total,
                "heldout_errors": int(errors.sum()),
                "heldout_ber": float(ber),
                "effective_params": model.effective_values(),
                "log_params": model.log_values(),
                "base_params": v19,
                "case": {"n": n, "k": k, "snr": snr, "case_index": int(args.case)},
            },
            latest_path,
        )
    payload = {
        "version": "phase17-u2",
        "case": int(args.case),
        "n": n,
        "k": k,
        "snr": snr,
        "steps": steps,
        "base_params": v19,
        "base_tau": float(v19["tau"]),
        "effective_params_50": best_effective,
        "class_multipliers": {
            "tau_cls": np.asarray(best_effective["tau_cls"]).tolist(),
            "xi_cls": np.asarray(best_effective["xi_cls"]).tolist(),
            "beta_cls": np.asarray(best_effective["beta_cls"]).tolist(),
        },
        "log_params": best_logs,
        "final_effective_params_50": model.effective_values(),
        "training_config": {
            "minibatches": total_steps,
            "segment_minibatches": total,
            "start_step": start_step,
            "batch": int(args.batch),
            "lr": float(args.lr),
            "min_lr": float(args.min_lr),
            "cosine_decay": True,
            "grad_clip": 1.0,
            "kappa_early": float(args.kappa_early),
            "kappa_late": float(args.kappa_late),
            "settle_at": int(settle_at),
            "tail_weight": float(args.tail_weight),
            "seed_start": int(args.seed_start),
            "noise_scale": 1.001120,
            "llr_sigma": "nominal",
            "log_clamp_radius": math.log(2.0),
        },
        "best": {"step": best_step, "errors": best_errors, "ber": best_ber},
        "step0_matches_v19": bool(fresh),
        "training_curve": training_curve,
        "heldout_curve": heldout_curve,
        "wall_seconds": round(elapsed, 3),
        "checkpoint": str(out_path.resolve()),
        "latest_checkpoint": (
            str(Path(args.latest_checkpoint).resolve())
            if args.latest_checkpoint is not None else None
        ),
    }
    pc.write_json(report_path, payload)
    print(
        f"Finished {total} minibatches in {elapsed:.1f}s; "
        f"best held-out BER {best_ber:.9f} at step {best_step}",
        flush=True,
    )
    print(f"Checkpoint: {out_path}", flush=True)
    print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
