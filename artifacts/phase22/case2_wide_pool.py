#!/usr/bin/env python3
"""Build and cache a wider case-2 K-spin pool on seed 911.

Parallel Phase 22 companion to offline Phase 22 selection work.  It does not
touch Phase 22 selection dumps.  Output is ready for tomorrow's greedy
shared-exact search on cached per-trajectory results.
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

import phase17_cpp_eval as ce  # noqa: E402
import phase17_track_t as tt  # noqa: E402

CASE = 2
SEED = 911
FRAMES = 300
OUT_DIR = ROOT / "artifacts/phase22"
PARAM_GRIDS = {
    "tau": (0.5, 0.75, 1.0, 1.5, 2.0),
    "dt": (0.5, 0.75, 1.0, 1.25, 1.5),
    "clip": (0.5, 0.75, 1.0, 1.5, 2.0),
    "pair_gamma": (0.0, 0.02, 0.05, 0.1),
    "beta": (0.5, 0.75, 1.0, 1.5, 2.0),
    "g": (0.5, 0.75, 1.0, 1.25, 1.5),
}


def base_config() -> dict[str, Any]:
    base = ce.clean_config(tt.case_info(CASE)["trajectories"][0])
    base["mode"] = "kspin"
    # K-spin exporter requires these fields to stay at their inert values.
    base["lambd"] = 1.0
    base["parity_scale"] = 1.0
    return base


def wide_pool() -> list[dict[str, Any]]:
    base = base_config()
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(config: dict[str, Any], name: str) -> None:
        cleaned = ce.clean_config(config)
        key = tt.config_key(cleaned)
        if key in seen:
            return
        seen.add(key)
        pool.append({**cleaned, "name": name, "mode": "kspin"})

    add(base, "case2_base_kspin")

    # Mix per-bit and joint-pair variants across the requested knobs.
    for param, multipliers in PARAM_GRIDS.items():
        start = float(base.get(param, 0.0 if param == "pair_gamma" else 1.0))
        if param == "pair_gamma":
            values = list(multipliers)
        else:
            values = [start * float(mult) for mult in multipliers]
        for value in values:
            for joint_pairs in (0, 1):
                cfg = dict(base)
                cfg[param] = value
                cfg["joint_pairs"] = joint_pairs
                add(cfg, f"{param}_{value:g}_j{joint_pairs}")

    return pool


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pool = wide_pool()
    registry = tt.Registry(CASE)
    registry.configs = [base_config()]
    exe = tt.build_exe(CASE, registry, "p22_case2_wide", selection_metric="shared_exact")
    cache = tt.EvalCache(exe, CASE)
    cache.selection_metric = "shared_exact"
    specs = list(dict.fromkeys(tt.spec_for(CASE, {k: v for k, v in cfg.items() if k != "name"}) for cfg in pool))
    errors, energies = cache.hards(SEED, FRAMES, specs)

    err_matrix = np.stack([errors[spec] for spec in specs])
    energy_matrix = np.stack([energies[spec] for spec in specs])

    pool_json = OUT_DIR / "case2_wide_pool.json"
    pool_json.write_text(json.dumps(pool, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    np.savez(
        OUT_DIR / "case2_wide_pool_seed911.npz",
        specs=np.array(specs),
        errors=err_matrix,
        energies=energy_matrix,
        seed=np.int64(SEED),
        frames=np.int64(FRAMES),
        case=np.int64(CASE),
    )
    print(f"pool={len(pool)} unique_specs={len(specs)} frames={FRAMES} seed={SEED}")
    print(f"wrote {pool_json}")
    print(f"wrote {OUT_DIR / 'case2_wide_pool_seed911.npz'}")


if __name__ == "__main__":
    main()
