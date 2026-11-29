#!/usr/bin/env python3
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for case in (1, 4, 7, 10):
    p = ROOT / f"artifacts/phase19/candidate_scorer/dumps/dump_N{case}_s911_f{300 if case != 10 else 200}.npz"
    with np.load(p) as d:
        e = d["energy"]
        m = d["mean_abs"]
        s = d["sat_frac"]
        err = d["errors"]
    print(f"case {case}: E range {e.min():.1f}..{e.max():.1f}, std {e.std():.1f}")
    print("  mean_abs", np.round(m.mean(axis=0), 3), "sat", np.round(s.mean(axis=0), 3))
    print("  errors/traj", err.sum(axis=0), "oracle", err.min(axis=1).sum(), "exact", err[np.arange(e.shape[0]), np.argmin(e,axis=1)].sum())
