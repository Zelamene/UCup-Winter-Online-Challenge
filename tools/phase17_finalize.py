#!/usr/bin/env python3
"""Assemble the Phase 17 Track T decision summary and candidate manifest."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import phase15_common as pc  # noqa: E402

ROOT = TOOLS_DIR.parent
ARTIFACTS = ROOT / "artifacts" / "phase17"
V19_MANIFEST = ROOT / "artifacts" / "phase16_case_manifest_v19.json"
CHANGED = (1, 4, 7, 10)
FINAL_MIN_GAIN = 1500.0


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean_config(config: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "tau", "xi", "lambd", "delta", "energy_lambda", "dt", "beta",
        "joint_pairs", "pair_gamma", "pair_scale", "g", "clip",
        "select_unclipped",
    )
    return {key: config[key] for key in keys if key in config}


def v19_trajectories(index: int) -> list[dict[str, Any]]:
    manifest = read_json(V19_MANIFEST)
    return [
        clean_config(trajectory)
        for trajectory in manifest["cases"][index - 1]["trajectories"]
    ]


def v19_gate_rows() -> list[dict[str, Any]]:
    return [
        {
            "seed": seed,
            "frames": 1000,
            "gain": 0.0,
            "gain_ci_95": [0.0, 0.0],
            "candidate_errors": None,
        }
        for seed in (2024, 31337)
    ]


def option_from_t1(tune: dict[str, Any] | None) -> dict[str, Any] | None:
    t1 = (tune or {}).get("t1")
    if not t1 or not t1.get("keep_per_bit"):
        return None
    cfg = v19_trajectories(1)[0]
    cfg["joint_pairs"] = 0
    rows = []
    for row in t1["modes"]:
        perbit = row["per_bit"]
        rows.append({
            "seed": row["seed"], "frames": perbit["frames"],
            "gain": perbit["gain"], "gain_ci_95": perbit["gain_ci_95"],
            "candidate_errors": perbit["candidate_errors"],
        })
    return {
        "source": "t1_per_bit",
        "trajectories": [cfg],
        "gate_seeds": rows,
        "fresh_seed": None,
        "candidate_gate_passed": True,
        "rule": t1["rule"],
    }


def option_from_t2(tune: dict[str, Any] | None) -> dict[str, Any] | None:
    t2 = (tune or {}).get("t2")
    if not t2 or not t2.get("gate_passed"):
        return None
    return {
        "source": f"t2_{t2.get('best_start', 'v19')}",
        "trajectories": [clean_config(t2["best_config"])],
        "gate_seeds": t2["best_gate_seeds"],
        "fresh_seed": t2.get("fresh_seed"),
        "candidate_gate_passed": True,
        "rule": "+1500 vs v19 on both gate seeds with CI low > 0",
    }


def option_from_t3(portfolio: dict[str, Any] | None) -> dict[str, Any] | None:
    if not portfolio or not portfolio.get("gate_passed"):
        return None
    rows = []
    for row in portfolio["gate_seeds"]:
        versus_v19 = row.get("v19", row)
        versus_reference = row.get("reference", {})
        rows.append({
            "seed": row["seed"],
            "frames": row["frames"],
            "gain": versus_v19["gain"],
            "gain_ci_95": versus_v19["gain_ci_95"],
            "candidate_errors": versus_v19["candidate_errors"],
            "reference_gain": versus_reference.get("gain"),
            "reference_gain_ci_95": versus_reference.get("gain_ci_95"),
        })
    return {
        "source": "t3_portfolio",
        "trajectories": [clean_config(cfg) for cfg in portfolio["selected_trajectories"]],
        "select_unclipped": portfolio["select_unclipped"],
        "select_unclipped_flags": portfolio.get("select_unclipped_flags"),
        "gate_seeds": rows,
        "fresh_seed": portfolio.get("fresh_seed"),
        "candidate_gate_passed": True,
        "rule": portfolio["rule"],
    }


def minimum_gain(option: dict[str, Any]) -> float:
    return min(float(row["gain"]) for row in option["gate_seeds"])


def final_gate_acceptable(option: dict[str, Any]) -> bool:
    return all(
        float(row["gain"]) >= FINAL_MIN_GAIN
        and float(row["gain_ci_95"][0]) > 0.0
        for row in option["gate_seeds"]
    )


def fresh_gate_acceptable(option: dict[str, Any]) -> bool:
    fresh = option.get("fresh_seed")
    if fresh is None:
        return option["source"] == "v19_accepted"
    if not isinstance(fresh, dict):
        return False
    report = fresh.get("v19", fresh)
    try:
        gain = float(report["gain"])
        low = float(report["gain_ci_95"][0])
    except (KeyError, TypeError, ValueError, IndexError):
        return False
    return gain >= FINAL_MIN_GAIN and low > 0.0


def choose_option(index: int) -> dict[str, Any]:
    tune = read_json(ARTIFACTS / f"tune_N{index}.json") if (ARTIFACTS / f"tune_N{index}.json").exists() else None
    portfolio = read_json(ARTIFACTS / f"portfolio_N{index}.json") if (ARTIFACTS / f"portfolio_N{index}.json").exists() else None
    baseline = {
        "source": "v19_accepted",
        "trajectories": v19_trajectories(index),
        "gate_seeds": v19_gate_rows(),
        "fresh_seed": None,
        "candidate_gate_passed": True,
        "rule": "accepted v19 baseline retained; no Track T candidate cleared the final gate",
    }
    candidates = []
    for candidate in (
        option_from_t1(tune) if index == 1 else None,
        option_from_t2(tune),
        option_from_t3(portfolio),
    ):
        if candidate:
            candidates.append(candidate)
    accepted = [
        row for row in candidates
        if final_gate_acceptable(row) and fresh_gate_acceptable(row)
    ]
    options = [baseline] + accepted
    chosen = max(options, key=lambda row: (minimum_gain(row), -len(row["trajectories"])))
    return {
        "case": index,
        "chosen": chosen,
        "options_considered": [
            {
                "source": row["source"],
                "trajectory_count": len(row["trajectories"]),
                "minimum_gain": minimum_gain(row),
                "candidate_gate_passed": row["candidate_gate_passed"],
                "final_gate_acceptable": final_gate_acceptable(row),
                "fresh_gate_acceptable": fresh_gate_acceptable(row),
                "gate_seeds": row["gate_seeds"],
            }
            for row in [baseline] + candidates
        ],
    }


def build_manifest(
    decisions: list[dict[str, Any]], output: Path, configs_out: Path
) -> None:
    by_case = {int(row["case"]): row for row in decisions}
    configs: dict[str, Any] = {}
    for index in CHANGED:
        chosen = by_case[index]["chosen"]
        if chosen["source"] == "v19_accepted":
            continue
        trajectories = [clean_config(cfg) for cfg in chosen["trajectories"]]
        configs[str(index)] = {
            "mode": "kspin",
            "combine": "energy",
            "dt": float(trajectories[0]["dt"]),
            "steps": 50,
            "trajectories": trajectories,
            "note": f"Phase 17 Track T selected {chosen['source']}",
        }
    pc.write_json(configs_out, configs)
    subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "phase17_build_manifest.py"),
            "--base", str(V19_MANIFEST),
            "--configs", str(configs_out),
            "--output", str(output),
            "--version", "phase17_track_t_candidate",
        ],
        check=True,
        cwd=ROOT,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-out", type=Path, default=ARTIFACTS / "candidate_manifest.json")
    parser.add_argument("--configs-out", type=Path, default=ARTIFACTS / "track_t_configs.json")
    parser.add_argument("--summary-out", type=Path, default=ARTIFACTS / "track_t_summary.json")
    parser.add_argument("--runtime", type=Path, default=ARTIFACTS / "runtime_estimate.json")
    args = parser.parse_args()

    decisions = [choose_option(index) for index in CHANGED]
    changed_cases = [
        int(row["case"])
        for row in decisions
        if row["chosen"]["source"] != "v19_accepted"
    ]
    build_manifest(decisions, args.manifest_out, args.configs_out)
    runtime_path = args.runtime
    if not runtime_path.exists():
        runtime_path = ARTIFACTS / "final" / "runtime.json"
    runtime = read_json(runtime_path) if runtime_path.exists() else None
    final_gate_path = ARTIFACTS / "final" / "final_gate.json"
    if not final_gate_path.exists():
        final_gate_path = ARTIFACTS / "final_gate.json"
    final_gate = read_json(final_gate_path) if final_gate_path.exists() else None
    runtime_by_case = {}
    if runtime:
        runtime_by_case = {int(row["case"]): row for row in runtime["cases"]}
    stage_gates: dict[str, Any] = {
        "t1_keep_per_bit": None,
        "t2_gate_passed": {},
        "t3_gate_passed": {},
    }
    t1_path = ARTIFACTS / "tune_N1.json"
    if t1_path.exists():
        stage_gates["t1_keep_per_bit"] = read_json(t1_path).get("t1", {}).get("keep_per_bit")
    for index in (10, 7, 1):
        tune_path = ARTIFACTS / f"tune_N{index}.json"
        if tune_path.exists():
            stage_gates["t2_gate_passed"][str(index)] = read_json(tune_path).get(
                "t2", {}
            ).get("gate_passed")
    for index in CHANGED:
        portfolio_path = ARTIFACTS / f"portfolio_N{index}.json"
        if portfolio_path.exists():
            stage_gates["t3_gate_passed"][str(index)] = read_json(portfolio_path).get(
                "gate_passed"
            )
    summary = {
        "phase": 17,
        "track": "T",
        "baseline": "artifacts/baseline_cache_v19",
        "baseline_score": 2_081_900,
        "noise_scale": 1.001120,
        "llr_sigma": "nominal",
        "bootstrap_samples": 1000,
        "gate_seeds": [2024, 31337],
        "fresh_seed": 6060,
        "changed_cases": changed_cases,
        "retained_v19_cases": [
            index for index in CHANGED if index not in changed_cases
        ],
        "stage_gates": stage_gates,
        "cases": [],
        "manifest": str(args.manifest_out.resolve()),
        "manifest_configs": str(args.configs_out.resolve()),
        "runtime_estimate": runtime,
        "runtime_estimate_path": str(runtime_path.resolve()) if runtime else None,
        "final_gate": final_gate,
        "final_gate_path": str(final_gate_path.resolve()) if final_gate else None,
        "final_gate_passed": bool(final_gate and final_gate.get("all_passed")),
        "all_candidate_gates_passed": all(
            row["chosen"]["candidate_gate_passed"]
            and final_gate_acceptable(row["chosen"])
            and fresh_gate_acceptable(row["chosen"])
            for row in decisions
            if int(row["case"]) in changed_cases
        ),
        "runtime_under_60s": bool(runtime and runtime["all_passed"]),
    }
    for decision in decisions:
        index = decision["case"]
        chosen = decision["chosen"]
        summary["cases"].append({
            "case": index,
            "best_source": chosen["source"],
            "best_config": chosen["trajectories"],
            "gate_numbers": chosen["gate_seeds"],
            "fresh_seed": chosen["fresh_seed"],
            "candidate_gate_passed": chosen["candidate_gate_passed"],
            "final_gate_acceptable": final_gate_acceptable(chosen),
            "fresh_gate_acceptable": fresh_gate_acceptable(chosen),
            "improved_over_v19": chosen["source"] != "v19_accepted",
            "runtime_estimate": runtime_by_case.get(index),
            "options_considered": decision["options_considered"],
        })
    pc.write_json(args.summary_out, summary)
    print(f"Wrote {args.manifest_out}")
    print(f"Wrote {args.summary_out}")


if __name__ == "__main__":
    main()
