#!/usr/bin/env python3
"""Wave 2 Case 4 prototype: nonlinear QAIA check force + low-DoF schedules.

Fast 1,000-frame BER screen on seeds 2024/31337 against accepted v21 Case 4
KSpin portfolio.  No BP, no per-edge state, no extra trajectories, 50 steps.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import phase15_common as pc  # noqa: E402
import phase17_cpp_eval as ce  # noqa: E402
import phase17_track_t as tt  # noqa: E402
from baseline_cache import cache_path  # noqa: E402
from phase18_t4_shared_exact import v21_baseline_errors  # noqa: E402

CASE = 4
OUT = ROOT / "artifacts/phase22/wave2_case4_prototype.json"
SEEDS = (2024, 31337)
FRAMES = 1000


def v21_case() -> dict[str, Any]:
    return json.loads((ROOT / "submissions/v21/manifest.json").read_text(encoding="utf-8"))["cases"][CASE - 1]


def workspace(seed: int, frames: int) -> pc.CaseWorkspace:
    case = v21_case()
    n, k, snr = int(case["n"]), int(case["k"]), float(case["snr"])
    cached = int(np.load(cache_path(ce.V19_CACHE, n, k, seed)).size)
    return pc.CaseWorkspace(n=n, k=k, seed=seed, frames=cached, snr=snr,
                            cache_dir=ce.V19_CACHE, frame_slice=frames)


def decode_portfolio(ws: pc.CaseWorkspace, overrides: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    case = v21_case()
    k = int(case["k"])
    hards = []
    energies = []
    for traj in case["trajectories"]:
        cfg = dict(traj)
        cfg.update(overrides)
        joint = int(cfg.get("joint_pairs", 0))
        hard = ws.sim.decode_kspin_batch(
            llr=ws.case["llr"],
            tau=cfg["tau"],
            xi=cfg["xi"],
            delta=cfg["delta"],
            dt=cfg["dt"],
            steps=50,
            beta=cfg.get("beta", 0.0),
            joint_pairs=joint,
            pair_gamma=float(cfg.get("pair_gamma", 0.0)),
            pair_tables=ws.tables if joint else None,
            g=cfg.get("g", 1.0),
            clip=float(cfg.get("clip", 1e30)),
            select_unclipped=int(cfg.get("select_unclipped", 0)),
            spin_shape=cfg.get("spin_shape", "linear"),
            spin_shape_param=float(cfg.get("spin_shape_param", 1.0)),
            check_saturation_kappa=float(cfg.get("check_saturation_kappa", 0.0)),
            momentum_gamma=float(cfg.get("momentum_gamma", 1.0)),
            midrun_perturbation=int(cfg.get("midrun_perturbation", 0)),
            midrun_step=int(cfg.get("midrun_step", 25)),
            midrun_threshold=float(cfg.get("midrun_threshold", 0.3)),
            midrun_pull=float(cfg.get("midrun_pull", 1.0)),
            pump_power=float(cfg.get("pump_power", 1.0)),
            tau_cls=cfg.get("tau_cls"),
            xi_cls=cfg.get("xi_cls"),
        )
        hards.append(hard)
        energies.append(pc.shared_exact_energy(ws, hard, joint))
    errors = np.stack([pc.per_frame_errors(h, ws.case) for h in hards]).astype(np.int64)
    en = np.stack(energies)
    choice = en.argmin(axis=0)
    selected = errors[choice, np.arange(errors.shape[1])]
    return selected, en


def variants() -> list[dict[str, Any]]:
    out = [{"name": "v21_baseline_K6", "overrides": {}}]
    for p in (0.3, 0.5, 0.7):
        out.append({"name": f"inner_power_{p:g}", "overrides": {"spin_shape": "power", "spin_shape_param": p}})
    for a in (2.0, 3.0, 4.0):
        out.append({"name": f"inner_tanh_{a:g}", "overrides": {"spin_shape": "tanh", "spin_shape_param": a}})
    for kappa in (1.5, 2.5, 4.0):
        out.append({"name": f"outer_tanh_kappa_{kappa:g}", "overrides": {"check_saturation_kappa": kappa}})
    for kappa in (1.5, 2.5, 4.0):
        out.append({
            "name": f"inner_power_0.5_outer_{kappa:g}",
            "overrides": {"spin_shape": "power", "spin_shape_param": 0.5, "check_saturation_kappa": kappa},
        })
    for gamma in (0.85, 0.9, 0.95, 0.99):
        out.append({"name": f"momentum_gamma_{gamma:g}", "overrides": {"momentum_gamma": gamma}})
    out.extend([
        {"name": "beta_schedule_decay", "overrides": {"beta_schedule": "decay"}},
        {"name": "g_ramp", "overrides": {"g_schedule": "ramp"}},
        {"name": "pump_power_0.6", "overrides": {"pump_power": 0.6}},
        {"name": "pump_power_1.8", "overrides": {"pump_power": 1.8}},
        {"name": "midrun_soft_pull", "overrides": {"midrun_perturbation": 1, "midrun_step": 25, "midrun_threshold": 0.3, "midrun_pull": 1.0}},
        {"name": "midrun_momentum_reset", "overrides": {"midrun_perturbation": 1, "midrun_step": 25, "midrun_threshold": 0.3, "midrun_pull": 0.0}},
        {"name": "tau_cls_asymmetric", "overrides": {"tau_cls": [1.0, 1.1]}},
        {"name": "xi_cls_asymmetric", "overrides": {"xi_cls": [1.0, 1.1]}},
    ])
    return out


def materialize_overrides(ov: dict[str, Any]) -> dict[str, Any]:
    """Convert named 2-3 knot schedules to explicit length-50 lists."""
    out = dict(ov)
    beta_sched = out.pop("beta_schedule", None)
    g_sched = out.pop("g_schedule", None)
    if beta_sched == "decay":
        # Need baseline beta from v21; fill in screen().
        out["beta_schedule_requested"] = "decay"
    if g_sched == "ramp":
        out["g_schedule_requested"] = "ramp"
    return out


def main() -> None:
    case = v21_case()
    k = int(case["k"])
    base_beta = [float(t.get("beta", 0.0)) for t in case["trajectories"]]
    results = []
    for variant in variants():
        ov = materialize_overrides(variant["overrides"])
        if ov.pop("beta_schedule_requested", None) == "decay":
            # Apply to all trajectories: scalar baseline -> 50-step cosine decay to 0.
            ov["beta"] = [max(0.0, b * (1.0 + np.cos(np.pi * np.arange(50) / 49.0)) / 2.0) for b in base_beta]
            # Per-trajectory schedules cannot differ inside one call; use global mean baseline.
            ov["beta"] = [float(np.mean(base_beta)) * (1.0 + np.cos(np.pi * np.arange(50) / 49.0)) / 2.0 for _ in range(50)]
        if ov.pop("g_schedule_requested", None) == "ramp":
            ov["g"] = [float(0.5 + 0.5 * np.arange(50) / 49.0) for _ in range(1)]
            ov["g"] = [0.5 + 0.5 * (step / 49.0) for step in range(50)]
        row = {"name": variant["name"], "overrides": ov, "seeds": []}
        for seed in SEEDS:
            ws = workspace(seed, FRAMES)
            cand, _energy = decode_portfolio(ws, ov)
            reference = v21_baseline_errors(CASE, seed, FRAMES)
            cmp = tt.compare(cand, reference, k)
            row["seeds"].append({"seed": seed, "frames": FRAMES, **cmp})
            print(f"{variant['name']} s{seed}: gain={cmp['gain']:+.1f} CI=[{cmp['gain_ci_95'][0]:+.1f},{cmp['gain_ci_95'][1]:+.1f}]", flush=True)
        results.append(row)
    payload = {"case": CASE, "frames": FRAMES, "seeds": list(SEEDS), "reference_v21_errors": {"2024": 19418, "31337": 18738}, "results": results}
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
