#!/usr/bin/env python3
"""Search case 1 K-spin portfolios that clear the final fresh-seed gate."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import phase14_fresh_seed_check as fresh  # noqa: E402
import phase15_common as pc  # noqa: E402
import phase17_cpp_eval as ce  # noqa: E402
import phase17_track_t as tt  # noqa: E402

INDEX = 1
FRESH_SEED = 6060
FRESH_FRAMES = 300
GATE_SEEDS = (2024, 31337)
GATE_FRAMES = 1000
BOOTSTRAP_SEED = 5150
MIN_GAIN = 1500.0
SNR_OFFSETS = (-0.3, 0.0, 0.3)
ROBUST_FRAMES = 100


def fresh_report(base: np.ndarray, cand: np.ndarray, k: int) -> dict[str, Any]:
    low, high = fresh.paired_bootstrap_ci(base, cand, k, 1000, FRESH_SEED + INDEX)
    gain = float(tt.score(cand, k) - tt.score(base, k))
    return {
        "gain": gain,
        "gain_ci_95": [float(low), float(high)],
        "candidate_errors": int(cand.sum()),
        "reference_errors": int(base.sum()),
        "passed": bool(gain >= MIN_GAIN and low > 0.0),
    }


def gate_report(seed: int, base: np.ndarray, cand: np.ndarray, k: int) -> dict[str, Any]:
    low, high = pc.paired_bootstrap(
        base, cand, k, samples=1000, seed=BOOTSTRAP_SEED
    )
    gain = float(tt.score(cand, k) - tt.score(base, k))
    return {
        "seed": seed,
        "frames": int(len(base)),
        "gain": gain,
        "gain_ci_95": [float(low), float(high)],
        "candidate_errors": int(cand.sum()),
        "reference_errors": int(base.sum()),
        "passed": bool(gain >= MIN_GAIN and low > 0.0),
    }


def robustness_report(
    exe: Path,
    specs: list[str],
    offset: float,
    base_snr: float,
    k: int,
) -> dict[str, Any]:
    """Point gain versus v19 at one offset SNR, as the final gate checks."""
    input_path = ce.prepare_input(
        INDEX, FRESH_SEED, ROBUST_FRAMES, snr=base_snr + offset
    )
    errors, energies = ce.evaluate_hards(exe, input_path, specs + ["0"])
    count = len(specs)
    e_mat = np.stack(errors[:count])
    n_mat = np.stack(energies[:count])
    cand = tt.portfolio_from_hard_cache(e_mat, n_mat, list(range(count)))
    base = np.asarray(errors[count], dtype=np.int64)
    gain = float(tt.score(cand, k) - tt.score(base, k))
    return {
        "offset_db": offset,
        "snr": base_snr + offset,
        "gain": gain,
        "candidate_errors": int(cand.sum()),
        "reference_errors": int(base.sum()),
        "passed": bool(gain > 0.0),
    }


def main() -> None:
    n, k, base_snr = tt.dims(INDEX)
    candidates = tt.t3_candidates(INDEX)
    variants: list[dict[str, Any]] = []
    for candidate in candidates:
        for flag in (0, 1):
            config = ce.clean_config(candidate)
            config["select_unclipped"] = flag
            variants.append({
                "name": str(candidate["name"]),
                "flag": flag,
                "config": config,
                "spec": tt.spec_for(INDEX, config),
            })
    specs = list(dict.fromkeys(variant["spec"] for variant in variants))

    exe = tt.build_exe(INDEX, tt.Registry(INDEX), "case1_fresh_search")
    cache = tt.EvalCache(exe, INDEX)
    fresh_errors, fresh_energies = cache.hards(FRESH_SEED, FRESH_FRAMES, specs)
    errors_matrix = np.stack([fresh_errors[spec] for spec in specs])
    energies_matrix = np.stack([fresh_energies[spec] for spec in specs])
    baseline_fresh = tt.baseline_errors(INDEX, FRESH_SEED, FRESH_FRAMES)
    baseline_score = float(tt.score(baseline_fresh, k))

    scored_pairs: list[tuple[float, int, int]] = []
    for left, right in itertools.combinations(range(len(variants)), 2):
        cand = tt.portfolio_from_hard_cache(errors_matrix, energies_matrix, [left, right])
        gain = float(tt.score(cand, k) - baseline_score)
        if gain >= MIN_GAIN:
            scored_pairs.append((gain, left, right))
    scored_pairs.sort(reverse=True)

    single_leaders = sorted(
        range(len(variants)),
        key=lambda pos: float(tt.score(errors_matrix[pos], k)),
        reverse=True,
    )[:24]
    pair_leaders = sorted(
        {pos for _gain, left, right in scored_pairs[:24] for pos in (left, right)}
    )
    triple_pool = sorted(set(single_leaders) | set(pair_leaders))
    scored_triples: list[tuple[float, int, int, int]] = []
    for combo in itertools.combinations(triple_pool, 3):
        cand = tt.portfolio_from_hard_cache(errors_matrix, energies_matrix, list(combo))
        gain = float(tt.score(cand, k) - baseline_score)
        if gain >= MIN_GAIN:
            scored_triples.append((gain, *combo))
    scored_triples.sort(reverse=True)

    candidates_to_check: list[list[int]] = []
    for gain, left, right in scored_pairs[:120]:
        candidates_to_check.append([left, right])
    for gain, left, right, third in scored_triples[:120]:
        candidates_to_check.append([left, right, third])
    deduped: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for positions in candidates_to_check:
        key = tuple(positions)
        if key not in seen:
            seen.add(key)
            deduped.append(positions)

    fresh_passes: list[dict[str, Any]] = []
    for positions in deduped:
        cand = tt.portfolio_from_hard_cache(errors_matrix, energies_matrix, positions)
        report = fresh_report(baseline_fresh, cand, k)
        if report["passed"]:
            fresh_passes.append({
                "positions": positions,
                "names": [variants[pos]["name"] for pos in positions],
                "flags": [variants[pos]["flag"] for pos in positions],
                "configs": [variants[pos]["config"] for pos in positions],
                "specs": [variants[pos]["spec"] for pos in positions],
                "fresh": report,
            })

    gate_specs = sorted(
        {spec for row in fresh_passes for spec in row["specs"]}
    )
    gate_errors: dict[int, dict[str, np.ndarray]] = {}
    gate_energies: dict[int, dict[str, np.ndarray]] = {}
    if gate_specs:
        for seed in GATE_SEEDS:
            errors_by_spec, energies_by_spec = cache.hards(seed, GATE_FRAMES, gate_specs)
            gate_errors[seed] = errors_by_spec
            gate_energies[seed] = energies_by_spec

    finalists: list[dict[str, Any]] = []
    for row in fresh_passes:
        reports: list[dict[str, Any]] = []
        for seed in GATE_SEEDS:
            positions = row["positions"]
            e_mat = np.stack([gate_errors[seed][row["specs"][i]] for i in range(len(positions))])
            n_mat = np.stack([gate_energies[seed][row["specs"][i]] for i in range(len(positions))])
            cand = tt.portfolio_from_hard_cache(e_mat, n_mat, list(range(len(positions))))
            baseline = tt.baseline_errors(INDEX, seed, GATE_FRAMES)
            reports.append(gate_report(seed, baseline, cand, k))
        if all(item["passed"] for item in reports):
            robust_reports = [
                robustness_report(exe, row["specs"], offset, float(base_snr), int(k))
                for offset in SNR_OFFSETS
            ]
            if not all(item["passed"] for item in robust_reports):
                continue
            finalist = dict(row)
            finalist["gate_seeds"] = reports
            finalist["robustness"] = robust_reports
            finalist["minimum_gain"] = min(
                [row["fresh"]["gain"]] + [item["gain"] for item in reports]
            )
            finalists.append(finalist)

    finalists.sort(key=lambda item: item["minimum_gain"], reverse=True)
    output = TOOLS_DIR.parent / "artifacts" / "phase17" / "case1_fresh_search.json"
    payload = {
        "case": INDEX,
        "variant_count": len(variants),
        "fresh_seed": FRESH_SEED,
        "fresh_frames": FRESH_FRAMES,
        "gate_seeds": list(GATE_SEEDS),
        "gate_frames": GATE_FRAMES,
        "bootstrap_seeds": {
            "gate": BOOTSTRAP_SEED,
            "fresh": FRESH_SEED + INDEX,
        },
        "snr_offsets": list(SNR_OFFSETS),
        "robust_frames": ROBUST_FRAMES,
        "min_gain": MIN_GAIN,
        "pair_candidates": len(scored_pairs),
        "triple_candidates": len(scored_triples),
        "fresh_pass_count": len(fresh_passes),
        "finalist_count": len(finalists),
        "finalists": finalists,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved {output}")
    print(f"fresh_passes={len(fresh_passes)} finalists={len(finalists)}")
    for row in finalists[:5]:
        print(
            f"names={row['names']} flags={row['flags']} "
            f"fresh={row['fresh']['gain']:+.1f} "
            f"gate={[round(item['gain'], 1) for item in row['gate_seeds']]} "
            f"robust={[round(item['gain'], 1) for item in row['robustness']]}"
        )


if __name__ == "__main__":
    main()
