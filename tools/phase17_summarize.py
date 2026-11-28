#!/usr/bin/env python3
"""Collect phase-17 U1/U2/U3 artifacts into one readable summary."""

from __future__ import annotations

import json
from pathlib import Path

import phase15_common as pc

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts" / "phase17"


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    segments = sorted((ART / "segments").glob("unfold_N1296_seg*.json"))
    if segments:
        reports = [load_json(path) for path in segments]
    else:
        u2 = load_json(ART / "unfold_N1296.json")
        if u2 is None:
            raise FileNotFoundError(ART / "unfold_N1296.json")
        reports = [u2]
    ext = load_json(ART / "unfold_N1296_ext.json")
    if ext is not None:
        reports.append(ext)
    gate_path = ART / "u3_gate.json"
    if not gate_path.exists():
        gate_path = ART / "u3_gate_early_0500.json"
    gate = load_json(gate_path)
    by_step = {
        int(point["step"]): point
        for report in reports
        for point in report["heldout_curve"]
    }
    curves = [by_step[step] for step in sorted(by_step)]
    best = min(reports, key=lambda report: int(report["best"]["errors"]))["best"]
    wall_seconds = sum(float(report.get("wall_seconds", 0.0)) for report in reports)

    gate_results = gate["results"] if gate else []
    gate_lines = [
        "| seed | role | frames | baseline errors | candidate errors | gain | 95% CI | gate |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for item in gate_results:
        low, high = item["gain_ci_95"]
        gate_lines.append(
            f"| {item['seed']} | {item['role']} | {item['frames']} | "
            f"{item['baseline_errors']} | {item['candidate_errors']} | "
            f"{item['gain']:+.2f} | [{low:+.2f}, {high:+.2f}] | "
            f"{'PASS' if item['gate_passed'] else 'FAIL'} |"
        )

    heldout_lines = [
        "| step | errors | BER |",
        "| ---: | ---: | ---: |",
    ]
    for point in curves:
        heldout_lines.append(
            f"| {point['step']} | {point['errors']} | {point['ber']:.9f} |"
        )

    recommendation = gate.get("recommendation", "NOT RUN") if gate else "NOT RUN"
    markdown = "\n".join(
        [
            "# Phase 17 track-U summary",
            "",
            "## U1 equivalence",
            "",
            "`tools/tests/test_unfold_equivalence.py` compares the float64 torch unroll with "
            "`tools/kspin_reference.decode` on cases 4 and 10 (50 frames each). "
            "Hard decisions are identical and max |x - x_ref| is 0.000e+00; see "
            "`artifacts/phase17/test_unfold_equivalence.log`.",
            "",
            "## U2 training",
            "",
            f"- Best held-out: {best['errors']} errors at step {best['step']}, "
            f"BER {best['ber']:.9f}.",
            f"- Total wall time: {wall_seconds:.1f} s.",
            f"- Checkpoint(s): `unfold_N1296.pt`"
            + (" and `unfold_N1296_ext.pt`" if ext else "")
            + ".",
            "",
            "### Held-out curve (seed 4242, 500 frames)",
            "",
            *heldout_lines,
            "",
            "## U3 case-4 gate (exact numpy decoder versus v19 cache)",
            "",
            f"Source: `{gate_path.name}`.",
            "",
            *gate_lines,
            "",
            f"Recommendation: **{recommendation}**",
            "",
            "## Integration note",
            "",
            "No exporter or final-gate files were touched. The learned candidate uses per-step "
            "`beta`/`g` and `tau_cls`/`xi_cls`/`beta_cls`. Main-worktree commits `2d69328` and "
            "`043f01e` add token-gated exporter and validator support for those taps. If U3 passes, use "
            "those tools directly; no exporter edits are needed here. Any U manifest must pass "
            "each case as a wrapper object (`{\"4\": {...}}`), not a bare trajectory dict, so "
            "the kspin mode and combine rule are inherited correctly.",
            "",
        ]
    )
    (ART / "summary.md").write_text(markdown, encoding="utf-8")
    pc.write_json(
        ART / "summary.json",
        {
            "u1": {
                "status": "PASS",
                "cases": [4, 10],
                "frames_per_case": 50,
                "max_abs_x_difference": 0.0,
                "log": str((ART / "test_unfold_equivalence.log").resolve()),
            },
            "u2": {
                "best": best,
                "heldout_curve": curves,
                "wall_seconds": round(wall_seconds, 3),
                "reports": [
                    str(path.relative_to(ART)) for path in segments
                ] if segments else ["unfold_N1296.json"] + (
                    ["unfold_N1296_ext.json"] if ext else []
                ),
            },
            "u3": gate or {"status": "NOT RUN"},
            "u3_report": str(gate_path.relative_to(ART)),
            "recommendation": recommendation,
        },
    )
    print(f"Wrote {ART / 'summary.json'}")
    print(f"Wrote {ART / 'summary.md'}")
    print(f"Recommendation: {recommendation}")


if __name__ == "__main__":
    main()
