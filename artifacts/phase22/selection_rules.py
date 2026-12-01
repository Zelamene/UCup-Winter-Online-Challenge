#!/usr/bin/env python3
"""Phase 22 offline selection-rule evaluation on saved six-candidate dumps.

No decoding is performed here.  Inputs are Phase 19 ``.npz`` dumps with
``hards`` (frames, 6, K info bits), ``energy`` (frames, 6), ``answers``
(frames, K info bits), ``k``, ``case``, ``seed``, ``frames``, ``selected`` and
``selected_errors``.

BER counts wrong information bits only; parity bits do not count.

Bit convention checked against v21 C++:
  hard info bit 1 <=> spin -1 <=> shared-exact spin ``1 - 2*hard``.
R0 reproduces v21 by taking first-strict-minimum energy exactly.
R1 voting is performed directly on information bits, so no spin sign ambiguity
is involved.  R3/R4 use candidate-to-candidate Hamming distance.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import phase15_common as pc  # noqa: E402
import phase17_track_t as tt  # noqa: E402

CASES = (1, 4, 7, 10)
TRAIN_SEED = 911
GATE_SEEDS = (2024, 31337, 6060)
PASS_GAIN = 2000.0
T_GRID = (0.5, 1.0, 2.0, 4.0, 8.0, math.inf)
ALPHA_GRID = (0.0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
DUMP_DIR = ROOT / "artifacts/phase19/candidate_scorer/dumps"
OUT_DIR = ROOT / "artifacts/phase22"


@dataclass(frozen=True)
class Rule:
    name: str
    kind: str
    T: float = 2.0
    alpha: float = 0.0


def _as_hards(hards: np.ndarray) -> np.ndarray:
    hards = np.asarray(hards)
    if hards.ndim != 3:
        raise ValueError(f"hards must be (frames, candidates, k), got {hards.shape}")
    return (hards != 0).astype(np.int8)


def _energy(energy: np.ndarray) -> np.ndarray:
    energy = np.asarray(energy, dtype=np.float64)
    if energy.ndim != 2:
        raise ValueError(f"energy must be (frames, candidates), got {energy.shape}")
    return energy


def _tie_argmin(energy: np.ndarray) -> np.ndarray:
    return energy.argmin(axis=1)


def _weights(energy: np.ndarray, T: float) -> np.ndarray:
    e = _energy(energy)
    if math.isinf(T):
        return np.ones_like(e, dtype=np.float64)
    if T <= 0.0 or not math.isfinite(T):
        raise ValueError(f"T must be positive finite or inf, got {T}")
    shifted = e - e.min(axis=1, keepdims=True)
    return np.exp(-shifted / float(T))


def _hamming_matrix(row: np.ndarray) -> np.ndarray:
    m = row.shape[0]
    dist = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        dist[i] = np.count_nonzero(row[i] != row, axis=1)
    return dist


def _weighted_medoid_frame(row: np.ndarray, weights: np.ndarray) -> int:
    m = row.shape[0]
    dist = _hamming_matrix(row).astype(np.float64)
    scores = np.empty(m, dtype=np.float64)
    for i in range(m):
        mask = np.arange(m) != i
        denom = weights[mask].sum()
        num = (weights[mask] * dist[i, mask]).sum()
        scores[i] = num / denom if denom > 0.0 else num
    best = int(np.argmin(scores))
    # Exact ties resolve to the energy-argmin candidate, handled by caller.
    return best


def _weighted_vote(hards: np.ndarray, weights: np.ndarray, tie_bits: np.ndarray) -> np.ndarray:
    f, _m, k = hards.shape
    hf = hards.astype(np.float64)
    one = np.einsum("fm,fmk->fk", weights, hf, optimize=True)
    total = weights.sum(axis=1, keepdims=True)
    zero = total - one
    one_wins = one > zero
    tie = one == zero
    bits = np.where(one_wins, np.int8(1), np.int8(0)).astype(np.int8)
    if np.any(tie):
        bits[tie] = tie_bits[tie]
    return bits


def _r1b_vote(hards: np.ndarray, weights: np.ndarray, tie_bits: np.ndarray) -> np.ndarray:
    """Weighted vote with duplicate candidate codewords merged per frame."""
    f, _m, k = hards.shape
    out = np.empty((f, k), dtype=np.int8)
    for frame in range(f):
        row = hards[frame]
        w = weights[frame]
        unique, inverse = np.unique(row, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        merged = np.zeros(unique.shape[0], dtype=np.float64)
        np.add.at(merged, inverse, w)
        # Reuse weighted vote on a single frame with merged duplicates.
        out[frame] = _weighted_vote(
            unique[None, :, :],
            merged[None, :],
            tie_bits[frame : frame + 1],
        )[0]
    return out


def apply_rule(
    hards: np.ndarray,
    energy: np.ndarray,
    rule: str | Rule,
    T: float = 2.0,
    alpha: float = 0.0,
) -> np.ndarray:
    """Apply a named selection/combination rule and return info bits."""
    h = _as_hards(hards)
    e = _energy(energy)
    if h.shape[0] != e.shape[0] or h.shape[1] != e.shape[1]:
        raise ValueError(f"hards/energy shape mismatch: {h.shape} vs {e.shape}")
    if isinstance(rule, Rule):
        name = rule.name
        kind = rule.kind
        T = rule.T
        alpha = rule.alpha
    else:
        name = rule
        kind = rule.split("_", 1)[0]
        if name.startswith("R2_T"):
            kind = "R2"
            T = _parse_T(name.removeprefix("R2_T"))
        elif name.startswith("R4_a"):
            kind = "R4"
            alpha = float(name.removeprefix("R4_a"))
        elif name == "R1b":
            kind = "R1b"
        elif name in ("R1", "R1b", "R2", "R3", "R4"):
            kind = name

    f, m, _k = h.shape
    tie_index = _tie_argmin(e)
    tie_bits = h[np.arange(f), tie_index]

    if kind == "R0":
        return tie_bits.copy()

    if kind == "R1":
        w = _weights(e, T)
        return _weighted_vote(h, w, tie_bits)

    if kind == "R1b":
        w = _weights(e, T)
        return _r1b_vote(h, w, tie_bits)

    if kind == "R2":
        w = _weights(e, T)
        return _weighted_vote(h, w, tie_bits)

    if kind == "R3":
        w = _weights(e, T)
        out = np.empty_like(tie_bits)
        for frame in range(f):
            scores = np.empty(m, dtype=np.float64)
            dist = _hamming_matrix(h[frame]).astype(np.float64)
            weights = w[frame]
            for i in range(m):
                mask = np.arange(m) != i
                denom = weights[mask].sum()
                num = (weights[mask] * dist[i, mask]).sum()
                scores[i] = num / denom if denom > 0.0 else num
            # Exact ties resolve to energy-argmin.
            if np.any(scores == scores.min()):
                winners = np.flatnonzero(scores == scores.min())
                best = winners[np.argmin(e[frame, winners])]
            else:
                best = int(np.argmin(scores))
            out[frame] = h[frame, best]
        return out

    if kind == "R4":
        out = np.empty_like(tie_bits)
        for frame in range(f):
            dist = _hamming_matrix(h[frame]).astype(np.float64)
            dist_to_others = dist.sum(axis=1)  # self-distance is zero
            scores = e[frame] + float(alpha) * dist_to_others
            winners = np.flatnonzero(scores == scores.min())
            best = winners[np.argmin(e[frame, winners])] if len(winners) else int(np.argmin(scores))
            out[frame] = h[frame, best]
        return out

    raise ValueError(f"unknown rule {rule!r} (kind={kind!r})")


def _parse_T(text: str) -> float:
    if text.lower() in ("inf", "infinity", "∞"):
        return math.inf
    return float(text)


def _label_T(T: float) -> str:
    if math.isinf(T):
        return "inf"
    return f"{T:g}"


def rule_name(kind: str, T: float = 2.0, alpha: float = 0.0) -> str:
    if kind in ("R1", "R1b"):
        return f"{kind}_T{_label_T(T)}"
    if kind == "R2":
        return f"R2_T{_label_T(T)}"
    if kind == "R4":
        return f"R4_a{alpha:g}"
    return kind


def candidate_rules() -> list[Rule]:
    rules = [Rule("R0", "R0"), Rule("R1_T2", "R1", T=2.0), Rule("R1b_T2", "R1b", T=2.0)]
    for T in T_GRID:
        rules.append(Rule(rule_name("R2", T), "R2", T=T))
    rules.append(Rule("R3", "R3", T=2.0))
    for alpha in ALPHA_GRID:
        rules.append(Rule(rule_name("R4", alpha=alpha), "R4", alpha=alpha))
    return rules


def per_frame_errors(bits: np.ndarray, answers: np.ndarray) -> np.ndarray:
    bits = _as_hards(bits[:, None, :]).reshape(bits.shape)
    answers = (answers != 0).astype(np.int8)
    if bits.shape != answers.shape:
        raise ValueError(f"bits/answers shape mismatch: {bits.shape} vs {answers.shape}")
    return np.count_nonzero(bits != answers, axis=1).astype(np.int64)


def score(errors: np.ndarray, k: int) -> float:
    return pc.score_from_errors(np.asarray(errors, dtype=np.int64), k)


def distinct_counts(hards: np.ndarray) -> np.ndarray:
    h = _as_hards(hards)
    out = np.empty(h.shape[0], dtype=np.int64)
    for frame in range(h.shape[0]):
        out[frame] = np.unique(h[frame], axis=0).shape[0]
    return out


def load_dump(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        data = {key: z[key] for key in z.files}
    if "answers" not in data:
        raise RuntimeError(f"{path}: missing answers; regenerate with patched dump_candidates.py")
    return data


def find_dump(case: int, seed: int, dump_dir: Path = DUMP_DIR) -> Path:
    matches = sorted(dump_dir.glob(f"dump_N{case}_s{seed}_f*.npz"))
    if len(matches) != 1:
        raise RuntimeError(f"case {case} seed {seed}: expected one dump, got {matches}")
    return matches[0]


def _r0_check(data: dict[str, np.ndarray], bits: np.ndarray) -> dict[str, Any]:
    h = _as_hards(data["hards"])
    selected = data["selected"].astype(np.int64)
    f = h.shape[0]
    selected_bits = h[np.arange(f), selected]
    reproduced = np.array_equal(bits, selected_bits)
    errors = per_frame_errors(bits, data["answers"])
    err_match = np.array_equal(errors, data["selected_errors"].astype(np.int64))
    return {"reproduces_v21_to_bit": bool(reproduced and err_match)}


def evaluate(data: dict[str, np.ndarray], rule: Rule) -> np.ndarray:
    bits = apply_rule(data["hards"], data["energy"], rule)
    return per_frame_errors(bits, data["answers"])


def reference_errors(data: dict[str, np.ndarray]) -> np.ndarray:
    return per_frame_errors(apply_rule(data["hards"], data["energy"], Rule("R0", "R0")), data["answers"])


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if math.isfinite(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, float):
        return value if math.isfinite(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def cmd_diagnose(args: argparse.Namespace) -> None:
    rows = []
    for case in args.cases:
        for seed in args.seeds:
            data = load_dump(find_dump(case, seed, args.dump_dir))
            h = _as_hards(data["hards"])
            answers = (data["answers"] != 0).astype(np.int8)
            k = int(data["k"])
            e = _energy(data["energy"])
            r0_bits = apply_rule(h, e, Rule("R0", "R0"))
            r1_bits = apply_rule(h, e, Rule("R1_T2", "R1", T=2.0))
            r1b_bits = apply_rule(h, e, Rule("R1b_T2", "R1b", T=2.0))
            majority_bits = apply_rule(h, e, Rule("R2_Tinf", "R2", T=math.inf))
            r0_err = per_frame_errors(r0_bits, answers)
            r1_err = per_frame_errors(r1_bits, answers)
            r1b_err = per_frame_errors(r1b_bits, answers)
            maj_err = per_frame_errors(majority_bits, answers)
            cand_err = np.count_nonzero(h != answers[:, None, :], axis=2).astype(np.int64)
            selected = e.argmin(axis=1)
            realized = cand_err[np.arange(len(r0_err)), selected]
            oracle = cand_err.min(axis=1)
            k_score = k
            realized_score = score(realized, k_score)
            oracle_score = score(oracle, k_score)
            base_score = score(r0_err, k_score)
            r1_score = score(r1_err, k_score)
            changed = np.any(r1_bits != r0_bits, axis=1)
            helps = changed & (r1_err < r0_err)
            hurts = changed & (r1_err > r0_err)
            neutral = changed & (r1_err == r0_err)
            groups = []
            dc = distinct_counts(h)
            for d in range(1, 7):
                mask = dc == d
                if not np.any(mask):
                    groups.append({"distinct": d, "frames": 0})
                    continue
                r0_g = r0_err[mask]
                r1_g = r1_err[mask]
                oracle_g = oracle[mask]
                realized_g = realized[mask]
                groups.append({
                    "distinct": d,
                    "frames": int(mask.sum()),
                    "r0_errors": int(r0_g.sum()),
                    "r1_errors": int(r1_g.sum()),
                    "oracle_errors": int(oracle_g.sum()),
                    "r0_score": score(r0_g, k_score),
                    "r1_score": score(r1_g, k_score),
                    "oracle_score": score(oracle_g, k_score),
                    "oracle_gap_score": score(oracle_g, k_score) - score(r0_g, k_score),
                    "r1_gain_score": score(r1_g, k_score) - score(r0_g, k_score),
                    "mean_r0_errors": float(r0_g.mean()),
                    "mean_r1_errors": float(r1_g.mean()),
                    "mean_oracle_errors": float(oracle_g.mean()),
                })
            some_zero_not_chosen = (oracle == 0) & (realized > 0)
            rows.append({
                "case": int(data["case"]),
                "seed": int(data["seed"]),
                "frames": int(data["frames"]),
                "k": k,
                "r0_errors": int(r0_err.sum()),
                "r1_errors": int(r1_err.sum()),
                "r1b_errors": int(r1b_err.sum()),
                "majority_errors": int(maj_err.sum()),
                "oracle_errors": int(oracle.sum()),
                "r0_score": base_score,
                "r1_score": r1_score,
                "oracle_score": oracle_score,
                "oracle_gap_score": oracle_score - base_score,
                "r1_gain_score": r1_score - base_score,
                "r1b_gain_score": score(r1b_err, k_score) - base_score,
                "majority_gain_score": score(maj_err, k_score) - base_score,
                "some_candidate_zero_errors_not_chosen": int(some_zero_not_chosen.sum()),
                "r1_recovers_zero_error_frame": int(((r0_err > 0) & (r1_err == 0)).sum()),
                "every_candidate_wrong": int((oracle > 0).sum()),
                "every_candidate_wrong_but_vote_reduces_bit_errors": int(((oracle > 0) & (r1_err < r0_err)).sum()),
                "vote_changes_output": int(changed.sum()),
                "vote_helps": int(helps.sum()),
                "vote_hurts": int(hurts.sum()),
                "vote_neutral_change": int(neutral.sum()),
                "distinct_groups": groups,
            })
    out = args.out or OUT_DIR / "diagnostics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_jsonable(rows), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} rows={len(rows)}")


def cmd_gate(args: argparse.Namespace) -> None:
    rules = candidate_rules()
    all_rows = []
    r0_ok = True
    for case in args.cases:
        train = load_dump(find_dump(case, args.train_seed, args.dump_dir))
        k = int(train["k"])
        ref_train = reference_errors(train)
        train_gains = []
        for rule in rules:
            err = evaluate(train, rule)
            train_gains.append((score(err, k) - score(ref_train, k), rule))
        train_gains.sort(key=lambda item: (-item[0], item[1].name))
        chosen_gain, chosen_rule = train_gains[0]
        r0_bits = apply_rule(train["hards"], train["energy"], Rule("R0", "R0"))
        r0_ok = r0_ok and _r0_check(train, r0_bits)["reproduces_v21_to_bit"]

        seed_rows = []
        for seed in args.gate_seeds:
            data = load_dump(find_dump(case, seed, args.dump_dir))
            k = int(data["k"])
            ref = reference_errors(data)
            err = evaluate(data, chosen_rule)
            cmp = tt.compare(err, ref, k)
            passed = cmp["gain"] >= args.pass_gain and cmp["gain_ci_95"][0] > 0.0
            seed_rows.append({"seed": int(seed), "frames": int(data["frames"]), **cmp, "pass": bool(passed)})
            r0_seed_bits = apply_rule(data["hards"], data["energy"], Rule("R0", "R0"))
            r0_ok = r0_ok and _r0_check(data, r0_seed_bits)["reproduces_v21_to_bit"]
        case_passed = all(row["pass"] for row in seed_rows)
        all_rows.append({
            "case": int(case),
            "chosen_rule": chosen_rule.name,
            "chosen_rule_kind": chosen_rule.kind,
            "chosen_T": chosen_rule.T,
            "chosen_alpha": chosen_rule.alpha,
            "train_seed": int(args.train_seed),
            "train_gain_score": float(chosen_gain),
            "train_ranked": [
                {"rule": r.name, "train_gain_score": float(g)} for g, r in train_gains
            ],
            "gate_seeds": seed_rows,
            "case_passed": bool(case_passed),
        })

    out = {
        "metric": "BER score gain; wrong information bits / information bits; parity bits do not count",
        "reference": "v21 R0 argmin shared-exact energy",
        "train_seed_only_selection": int(args.train_seed),
        "gate_seeds": [int(s) for s in args.gate_seeds],
        "pass_gain": float(args.pass_gain),
        "r0_reproduces_v21_to_bit": bool(r0_ok),
        "changed_cases": args.cases,
        "any_pass": bool(all(row["case_passed"] for row in all_rows)),
        "rows": all_rows,
    }
    out_path = args.out or OUT_DIR / "gate.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_jsonable(out), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} any_pass={out['any_pass']} r0_ok={r0_ok}")
    if not r0_ok:
        raise SystemExit(2)


def cmd_sanity(args: argparse.Namespace) -> None:
    """Compare regenerated dump summary with Phase 19 oracle_gap_all_seeds.json."""
    summary_path = args.dump_dir / "dump_summary.json"
    reference_path = args.reference
    rows = json.loads(summary_path.read_text(encoding="utf-8"))
    ref = json.loads(reference_path.read_text(encoding="utf-8"))
    ref_by_key = {(int(r["case"]), int(r["seed"])): r for r in ref}
    problems = []
    seen = set()
    for row in rows:
        key = (int(row["case"]), int(row["seed"]))
        seen.add(key)
        expected = ref_by_key.get(key)
        if expected is None:
            problems.append(f"missing reference for {key}")
            continue
        checks = [
            ("realized_errors", int(row["realized_errors"]), int(expected["realized_errors"])),
            ("oracle_errors", int(row["oracle_errors"]), int(expected["oracle_errors"])),
            ("oracle_minus_realized_score", float(row["oracle_minus_realized_score"]), float(expected["oracle_minus_realized_score"])),
        ]
        for name, got, want in checks:
            if isinstance(got, float):
                ok = math.isclose(got, want, rel_tol=0.0, abs_tol=args.abs_tol)
            else:
                ok = got == want
            if not ok:
                problems.append(f"{key} {name}: got {got} want {want}")
    expected_keys = set(ref_by_key)
    if args.cases:
        expected_keys = {k for k in expected_keys if k[0] in args.cases}
    if args.seeds:
        expected_keys = {k for k in expected_keys if k[1] in args.seeds}
    missing = expected_keys - seen
    for key in sorted(missing):
        problems.append(f"missing generated dump for {key}")
    out = {"problems": problems, "ok": not problems, "checked": len(rows)}
    out_path = args.out or OUT_DIR / "sanity_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    if problems:
        raise SystemExit(2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("diagnose", help="Phase 22 Step 2 diagnostics on saved dumps")
    p.add_argument("--cases", type=int, nargs="+", default=list(CASES))
    p.add_argument("--seeds", type=int, nargs="+", default=[911, 2024, 31337, 6060])
    p.add_argument("--dump-dir", type=Path, default=DUMP_DIR)
    p.add_argument("--out", type=Path, default=None)
    p.set_defaults(func=cmd_diagnose)

    p = sub.add_parser("gate", help="Seed-911 rule selection + 2024/31337/6060 gate")
    p.add_argument("--cases", type=int, nargs="+", default=list(CASES))
    p.add_argument("--train-seed", type=int, default=TRAIN_SEED)
    p.add_argument("--gate-seeds", type=int, nargs="+", default=list(GATE_SEEDS))
    p.add_argument("--dump-dir", type=Path, default=DUMP_DIR)
    p.add_argument("--pass-gain", type=float, default=PASS_GAIN)
    p.add_argument("--out", type=Path, default=None)
    p.set_defaults(func=cmd_gate)

    p = sub.add_parser("sanity", help="Stop if regenerated dumps do not match Phase 19 oracle gaps")
    p.add_argument("--dump-dir", type=Path, default=DUMP_DIR)
    p.add_argument("--reference", type=Path, default=ROOT / "artifacts/phase19/candidate_scorer/oracle_gap_all_seeds.json")
    p.add_argument("--cases", type=int, nargs="+", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--abs-tol", type=float, default=1e-6)
    p.add_argument("--out", type=Path, default=None)
    p.set_defaults(func=cmd_sanity)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
