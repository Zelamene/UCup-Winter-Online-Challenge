#!/usr/bin/env python3
"""Greedily stack energy-screen replacements using cached per-frame energies.

The screen stored exact energies for the six v21 trajectories and all 120
candidate trajectories on 3,000 unlabeled frames per case.  This script
repeatedly swaps in the candidate that most lowers the six-trajectory minimum,
allowing us to build more diverse portfolios without re-decoding.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[3] / "tools"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from screen_energy import accepted_configs, enumerate_candidates  # noqa: E402

ROOT = TOOLS.parent
OUT_DIR = ROOT / "artifacts/phase20/energy_screen"


def score_set(energies: np.ndarray, indices: list[int], current_min: np.ndarray) -> dict:
    new_min = energies[indices].min(axis=0)
    improvement = current_min - new_min
    count = int(np.count_nonzero(improvement > 1e-9))
    return {
        "indices": list(indices),
        "improve_fraction": count / float(improvement.size),
        "average_reduction": float(improvement.mean()),
    }


def greedy(case: int, max_swaps: int = 4) -> dict:
    data = np.load(OUT_DIR / f"screen_energies_N{case}.npz", allow_pickle=True)
    base_specs = [str(value) for value in data["base_specs"]]
    candidate_specs = [str(value) for value in data["candidate_specs"]]
    energies = np.concatenate([data["base_energy"], data["candidate_energy"]], axis=0)
    specs = base_specs + candidate_specs

    base = accepted_configs(case)
    candidates = enumerate_candidates(case, base)
    config_by_spec = {row["spec"]: row["config"] for row in candidates}

    current = list(range(6))
    slots = {index: index for index in current}
    current_min = energies[current].min(axis=0)
    steps = []
    for _ in range(max_swaps):
        best = None
        for add in range(6, energies.shape[0]):
            if add in current:
                continue
            for drop in current:
                trial = [i for i in current if i != drop] + [add]
                result = score_set(energies, trial, current_min)
                key = (result["improve_fraction"], result["average_reduction"])
                if best is None or key > best[0]:
                    best = (key, drop, add, result)
        if best is None:
            break
        _, drop, add, result = best
        drop_slot = slots[drop]
        current = [i for i in current if i != drop] + [add]
        slots[add] = drop_slot
        del slots[drop]
        current_min = energies[current].min(axis=0)
        steps.append(
            {
                "drop": drop,
                "drop_slot": drop_slot,
                "drop_spec": specs[drop],
                "add": add,
                "add_spec": specs[add],
                "add_config": config_by_spec.get(specs[add]),
                "improve_fraction": result["improve_fraction"],
                "average_reduction": result["average_reduction"],
            }
        )

    return {
        "case": case,
        "frames": int(energies.shape[1]),
        "initial_min": float(energies[:6].min(axis=0).mean()),
        "final_min": float(current_min.mean()),
        "final_specs": [specs[i] for i in current],
        "steps": steps,
    }


def main() -> None:
    results = [greedy(case) for case in (1, 4, 7, 10)]
    for row in results:
        print(f"case {row['case']}: mean-min {row['initial_min']:.2f} -> {row['final_min']:.2f}")
        for step in row["steps"]:
            print(
                f"  drop={step['drop']} add={step['add']} "
                f"frac={step['improve_fraction']:.4f} "
                f"avg={step['average_reduction']:.2f} {step['add_spec']}"
            )
    path = OUT_DIR / "stacked_replacements.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
