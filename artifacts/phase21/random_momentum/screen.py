#!/usr/bin/env python3
"""Random-momentum K-spin variants, scored by BER at 1,000 frames.

Python only, cases 7 and 10. Kill rule: < +1.5k on both training seeds => stop.
Only a pass justifies C++ work and a v22 gate.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / "tools"
import sys
sys.path.insert(0, str(TOOLS))

import phase15_common as pc  # noqa: E402
from bsb_vectorized import EPS, BatchedBSB  # noqa: E402
from real_bench import build_case  # noqa: E402

CASES = (7, 10)
SEEDS = (2024, 31337)
FRAMES = 1000
NOISE_SCALE = 1.001120
FINALISTS = ROOT / "artifacts/phase18/v21_build/finalist_configs.json"
OUT_DIR = ROOT / "artifacts/phase21/random_momentum"


def decode_kspin_random_y(sim, llr, cfg, tables, y0_scale=0.0, y0_seed=None):
    rates = np.asarray(llr, dtype=np.float64)
    b, _ = rates.shape
    k, cols, scatter = sim._kspin_topology()
    degree = int(cols.shape[1])
    steps = 50
    joint = int(cfg.get("joint_pairs", 0))
    if joint:
        a, bp, d = tables
        a, bp, d = a[:b, : k // 2], bp[:b, : k // 2], d[:b, : k // 2]
        channel_linear = np.empty((b, k), dtype=np.float64)
        channel_linear[:, 0::2] = 2.0 * a
        channel_linear[:, 1::2] = 2.0 * bp
        d_values = np.empty((b, k), dtype=np.float64)
        d_values[:, 0::2] = 2.0 * d
        d_values[:, 1::2] = 2.0 * d
        partner_index = np.arange(k, dtype=np.intp) ^ 1
    else:
        channel_linear = rates[:, :k].copy()
        d_values = None
        partner_index = None

    clip_value = float(cfg.get("clip", 1e30))
    g = float(cfg.get("g", 1.0))
    if not math.isfinite(clip_value):
        weights = rates[:, k : k + sim.m].copy()
    else:
        weights = g * clip_value * np.tanh(rates[:, k : k + sim.m] / clip_value)

    xi = float(cfg["xi"])
    delta = float(cfg["delta"])
    dt_val = float(cfg["dt"])
    beta_val = float(cfg.get("beta", 0.0))
    pair_gamma_value = float(cfg.get("pair_gamma", 0.0))
    init_tau = float(cfg["tau"])

    x = np.tanh(rates[:, :k] / init_tau).astype(np.float64, copy=True)
    if y0_scale and y0_scale > 0.0:
        rng = np.random.default_rng(y0_seed)
        y = rng.normal(0.0, float(y0_scale), size=x.shape).astype(np.float64)
    else:
        y = np.zeros_like(x)

    pref = np.ones((b, sim.m, degree + 1), dtype=np.float64)
    suff = np.ones((b, sim.m, degree + 1), dtype=np.float64)
    if beta_val != 0.0:
        pp = np.ones((b, sim.m, degree + 1), dtype=np.float64)
        qp = np.zeros((b, sim.m, degree + 1), dtype=np.float64)
        ps = np.ones((b, sim.m, degree + 1), dtype=np.float64)
        qs = np.zeros((b, sim.m, degree + 1), dtype=np.float64)

    for step in range(steps):
        soft = np.clip(x, -1.0, 1.0)
        soft = np.where(np.abs(soft) < EPS, np.where(soft >= 0.0, EPS, -EPS), soft)
        if d_values is not None:
            partner = soft[:, partner_index]
            field = channel_linear + d_values * partner
            if pair_gamma_value != 0.0:
                pair_d = d_values / 2.0
                field = field - 4.0 * pair_gamma_value * pair_d * pair_d * (1.0 - partner * partner) * soft
        else:
            field = channel_linear

        gathered = soft[:, cols]
        pref[:, :, 1:] = np.cumprod(gathered, axis=2)
        suff[:, :, :-1] = np.cumprod(gathered[:, :, ::-1], axis=2)[:, :, ::-1]
        excluded = pref[:, :, :degree] * suff[:, :, 1:]
        weighted = (weights[:, :, None] * excluded).reshape(b, -1) @ scatter

        force = field + weighted
        if beta_val != 0.0:
            q = gathered * gathered
            u = 1.0 - q
            for index in range(degree):
                pp[:, :, index + 1] = pp[:, :, index] * q[:, :, index]
                qp[:, :, index + 1] = qp[:, :, index] * q[:, :, index] + pp[:, :, index] * u[:, :, index]
            for index in range(degree - 1, -1, -1):
                ps[:, :, index] = ps[:, :, index + 1] * q[:, :, index]
                qs[:, :, index] = qs[:, :, index + 1] * q[:, :, index] + ps[:, :, index + 1] * u[:, :, index]
            per_edge = qp[:, :, :degree] * ps[:, :, 1:] + pp[:, :, :degree] * qs[:, :, 1:]
            reaction = (beta_val * weights[:, :, None] * weights[:, :, None] * gathered * per_edge).reshape(b, -1) @ scatter
            force = force - reaction

        schedule = step / (steps - 1) if steps > 1 else 0.0
        pump = -(delta - schedule) * x
        y = y + dt_val * (pump + xi * force)
        x_new = x + dt_val * y
        clipped = np.abs(x_new) > 1.0
        if np.any(clipped):
            x_new[clipped] = np.where(x_new[clipped] >= 0.0, 1.0, -1.0)
            y[clipped] = 0.0
        x = x_new

    info_bits = (x < 0.0).astype(np.int8)
    hard = np.empty((b, rates.shape[1]), dtype=np.int8)
    hard[:, :k] = info_bits
    hard[:, k:] = np.bitwise_xor.reduce(info_bits[:, cols], axis=2)
    return hard


class _Shim:
    def __init__(self, case, tables):
        self.case = case
        self.tables = tables
        self.frames = len(case["llr"])


def case_params(case_index):
    n, k = {7: (1944, 972), 10: (3888, 1944)}[case_index]
    return n, k, 6.0


def load_finalists(case_index):
    data = json.loads(FINALISTS.read_text(encoding="utf-8"))
    return [dict(cfg) for cfg in data[str(case_index)]["trajectories"]]


def build_context(case_index, seed, frames):
    n, k, snr = case_params(case_index)
    case = build_case(n, k, frames, snr, seed, noise_scale=NOISE_SCALE, llr_sigma="nominal")
    sim = BatchedBSB(case["h"])
    tables = pc.build_pair_tables(case["llr"], float(snr))
    shim = _Shim(case, tables)
    configs = load_finalists(case_index)
    ws = pc.CaseWorkspace.__new__(pc.CaseWorkspace)
    ws.n, ws.k, ws.seed, ws.frames, ws.snr = n, k, seed, frames, snr
    ws.cache_dir = pc.V19_CACHE
    ws.frame_slice = frames
    ws._case = case
    ws._sim = sim
    ws._baseline = np.zeros(frames, dtype=np.int64)
    ws._tables = tables
    base_hards = [pc.decode_kspin(ws, cfg) for cfg in configs]
    base_energies = np.stack([pc.shared_exact_energy(shim, h, True) for h in base_hards], axis=0)
    base_sel = base_energies.argmin(axis=0)
    base_selected = base_hards[0].copy()
    for t in range(1, len(base_hards)):
        mask = base_sel == t
        if np.any(mask):
            base_selected[mask] = base_hards[t][mask]
    base_err = pc.per_frame_errors(base_selected, case)
    return {
        "case": case, "sim": sim, "tables": tables, "shim": shim,
        "configs": configs, "base_hards": base_hards, "base_err": base_err,
        "k": k,
    }


def eval_variant(ctx, y0_scales, y0_seed_base):
    case, sim, tables, shim = ctx["case"], ctx["sim"], ctx["tables"], ctx["shim"]
    configs, base_hards, base_err, k = ctx["configs"], ctx["base_hards"], ctx["base_err"], ctx["k"]
    hards = []
    for t, cfg in enumerate(configs):
        scale = float(y0_scales[t]) if t < len(y0_scales) else 0.0
        if scale <= 0.0:
            hards.append(base_hards[t])
        else:
            seed = y0_seed_base + 1009 * t + 17 * ctx["case"]["seed"]
            hards.append(decode_kspin_random_y(sim, case["llr"], cfg, tables, y0_scale=scale, y0_seed=seed))
    energies = np.stack([pc.shared_exact_energy(shim, h, True) for h in hards], axis=0)
    sel = energies.argmin(axis=0)
    selected = hards[0].copy()
    for t in range(1, len(hards)):
        mask = sel == t
        if np.any(mask):
            selected[mask] = hards[t][mask]
    cand_err = pc.per_frame_errors(selected, case)
    gain = pc.score_from_errors(cand_err, k) - pc.score_from_errors(base_err, k)
    lo, hi = pc.paired_bootstrap(base_err, cand_err, k, samples=1000, seed=5150 + ctx["case"]["seed"] + ctx["k"])
    return {
        "gain": gain, "ci95": [lo, hi],
        "baseline_errors": int(base_err.sum()),
        "candidate_errors": int(cand_err.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--frames", type=int, default=FRAMES)
    ap.add_argument("--max-variants", type=int, default=0)
    args = ap.parse_args()
    seeds = tuple(args.seeds)
    frames = args.frames

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Build contexts once (base decode is expensive)
    contexts = {}
    for case_index in CASES:
        for seed in seeds:
            print(f"building context case {case_index} seed {seed} frames {frames}", flush=True)
            contexts[(case_index, seed)] = build_context(case_index, seed, frames)

    # Focused stage-1 set: broad global scales plus one-slot variants at the
    # middle scale.  Stage 2 can refine the scale if stage 1 finds a pass.
    variants = []
    for s in [0.01, 0.03, 0.1, 0.3, 1.0]:
        variants.append({"name": f"all_y0_{s:g}", "scales": [s]*6, "seed_base": 91001})
    for slot in range(6):
        sc = [0.0]*6; sc[slot] = 0.1
        variants.append({"name": f"slot{slot}_y0_0.1", "scales": sc, "seed_base": 92001 + slot})
    if args.max_variants:
        variants = variants[:args.max_variants]

    results = []
    for vi, v in enumerate(variants):
        print(f"\n=== {vi+1}/{len(variants)} {v['name']} ===", flush=True)
        t0 = time.time()
        row = {"name": v["name"], "scales": v["scales"], "seed_base": v["seed_base"]}
        for case_index in CASES:
            case_rows = []
            for seed in seeds:
                r = eval_variant(contexts[(case_index, seed)], v["scales"], v["seed_base"])
                r["seed"] = seed
                case_rows.append(r)
                print(f"  case {case_index} seed {seed}: gain={r['gain']:+.1f} CI=[{r['ci95'][0]:+.1f},{r['ci95'][1]:+.1f}] base={r['baseline_errors']} cand={r['candidate_errors']}", flush=True)
            row[f"case{case_index}"] = case_rows
            gains = [r["gain"] for r in case_rows]
            row[f"min_gain_case{case_index}"] = min(gains)
            row[f"pass_kill_case{case_index}"] = min(gains) >= 1500.0
        row["elapsed_s"] = time.time() - t0
        row["pass_kill_either"] = row["pass_kill_case7"] or row["pass_kill_case10"]
        results.append(row)
        print(f"  -> c7 min {row['min_gain_case7']:+.1f} pass={row['pass_kill_case7']} | c10 min {row['min_gain_case10']:+.1f} pass={row['pass_kill_case10']} | {row['elapsed_s']:.1f}s", flush=True)
        summary = {"seeds": list(seeds), "frames": frames, "kill_rule": "< +1500 on both training seeds => stop (per case)", "results": results}
        (OUT_DIR / "random_momentum_screen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    any_pass = any(r["pass_kill_either"] for r in results)
    print("\nany_pass=", any_pass, flush=True)


if __name__ == "__main__":
    main()
