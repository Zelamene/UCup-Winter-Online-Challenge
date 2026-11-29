#!/usr/bin/env python3
"""Run the phase-18 acceptance checklist against accepted v20.

The phase-17 final gate supplies compile, source-size, unit tests, offline
isolation, public output, validator, unchanged-case identity, three-way bit
identity, robustness, guard, and runtime checks.  Its built candidate is then
gated directly against the accepted v20 binary on seeds 2024/31337 at 1,000
frames and fresh 6060 at 300 frames, all on identical bench frames.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


def run_step(
    name: str,
    command: list[str],
    output_dir: Path,
    log_name: str,
    json_output: Path | None,
    timeout: float,
) -> dict[str, Any]:
    print(f"\n== {name} ==", flush=True)
    started = time.perf_counter()
    log_path = output_dir / log_name
    result: subprocess.CompletedProcess[str] | None = None
    for attempt in (1, 2):
        attempt_started = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as handle:
            try:
                result = subprocess.run(
                    command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                    text=True, timeout=timeout,
                )
                break
            except subprocess.TimeoutExpired:
                handle.write(f"attempt {attempt} timed out after {timeout:.0f}s\n")
                if attempt == 1:
                    print(f"attempt 1 timed out; retrying once", flush=True)
                    continue
                result = None
                break
        _ = attempt_started
    tail: list[str] = []
    if log_path.exists():
        tail = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-20:]
    ok = result is not None and result.returncode == 0
    if ok and json_output is not None:
        try:
            payload = json.loads(json_output.read_text(encoding="utf-8"))
            ok = bool(payload.get("all_passed", False))
        except (OSError, ValueError) as exc:
            ok = False
            tail.append(f"could not read {json_output}: {exc}")
    elapsed = round(time.perf_counter() - started, 3)
    print("\n".join(tail[-8:]), flush=True)
    return {
        "name": name,
        "command": command,
        "ok": bool(ok),
        "returncode": None if result is None else result.returncode,
        "seconds": elapsed,
        "log": str(log_path),
        "tail": tail[-20:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--v20-binary", type=Path, required=True)
    parser.add_argument(
        "--v20-manifest", type=Path,
        default=ROOT / "artifacts" / "phase17" / "manifest_rt_v2.json",
    )
    parser.add_argument(
        "--v20-judge-result", type=Path,
        default=ROOT / "submissions" / "v20_rt" / "judge_result.json",
    )
    parser.add_argument("--changed-cases", type=int, nargs="+", required=True)
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "artifacts" / "phase18" / "final",
    )
    parser.add_argument("--min-gain", type=float, default=1500.0)
    args = parser.parse_args()

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    base_out = out / "phase17_checks"
    candidate = base_out / "candidate.exe"
    steps: list[dict[str, Any]] = []
    py = sys.executable

    steps.append(run_step(
        "phase-17 checklist with v20 as the base",
        [
            py, "tools/phase17_final_gate.py",
            "--manifest", str(args.manifest.resolve()),
            "--source", str(args.source.resolve()),
            "--v19-binary", str(args.v20_binary.resolve()),
            "--changed-cases", *[str(value) for value in args.changed_cases],
            "--output-dir", str(base_out),
            "--base-manifest", str(args.v20_manifest.resolve()),
            "--judge-result", str(args.v20_judge_result.resolve()),
            "--min-gain", str(args.min_gain),
        ],
        out, "phase17_checks.log", base_out / "final_gate.json", 10800.0,
    ))

    v20_1000 = out / "v20_gate_1000.json"
    steps.append(run_step(
        f"gate seeds 2024 and 31337 vs v20 (>= {args.min_gain:+.0f})",
        [
            py, "tools/phase18_v20_gate.py",
            "--base-binary", str(args.v20_binary.resolve()),
            "--candidate-binary", str(candidate),
            "--changed-cases", *[str(value) for value in args.changed_cases],
            "--seeds", "2024", "31337", "--frames", "1000",
            "--min-gain", str(args.min_gain),
            "--output", str(v20_1000),
        ],
        out, "v20_gate_1000.log", v20_1000, 7200.0,
    ))

    v20_fresh = out / "v20_fresh_6060.json"
    steps.append(run_step(
        "fresh seed 6060 vs v20 (positive gain and CI low)",
        [
            py, "tools/phase18_v20_gate.py",
            "--base-binary", str(args.v20_binary.resolve()),
            "--candidate-binary", str(candidate),
            "--changed-cases", *[str(value) for value in args.changed_cases],
            "--seeds", "6060", "--frames", "300", "--min-gain", "0",
            "--output", str(v20_fresh),
        ],
        out, "v20_fresh_6060.log", v20_fresh, 3600.0,
    ))

    gate_payload = json.loads(v20_1000.read_text(encoding="utf-8"))
    fresh_payload = json.loads(v20_fresh.read_text(encoding="utf-8"))
    changed = set(args.changed_cases)
    total_gains = {
        int(seed): round(sum(
            float(item["gain"]) for item in gate_payload["results"]
            if int(item["seed"]) == int(seed) and int(item["case"]) in changed
        ), 3)
        for seed in gate_payload["seeds"]
    }
    fresh_total = round(sum(
        float(item["gain"]) for item in fresh_payload["results"]
        if int(item["case"]) in changed
    ), 3)
    payload = {
        "manifest": str(args.manifest.resolve()),
        "source": str(args.source.resolve()),
        "v20_binary": str(args.v20_binary.resolve()),
        "changed_cases": sorted(changed),
        "min_gain": args.min_gain,
        "total_gate_gains_vs_v20": total_gains,
        "fresh_total_gain_vs_v20": fresh_total,
        "steps": steps,
        "all_passed": all(item["ok"] for item in steps),
    }
    gate_path = out / "final_gate.json"
    gate_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Saved {gate_path}: all_passed={payload['all_passed']}")
    if not payload["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
