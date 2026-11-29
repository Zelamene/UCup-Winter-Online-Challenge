#!/usr/bin/env python3
"""Collect finalists and build the phase-18 v21 manifest and source."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
V20_MANIFEST = ROOT / "artifacts" / "phase17" / "manifest_rt_v2.json"


def run(command: list[str]) -> None:
    print("+ " + " ".join(str(item) for item in command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--version", default="v21")
    args = parser.parse_args()

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    configs = out / "finalist_configs.json"
    manifest = out / "manifest.json"
    source = out / "submission.cpp"
    py = sys.executable

    run([
        py, "tools/phase18_collect_finalists.py",
        *[
            item
            for path in args.result
            for item in ("--result", str(path.resolve()))
        ],
        "--output", str(configs),
    ])
    run([
        py, "tools/phase17_build_manifest.py",
        "--base", str(V20_MANIFEST),
        "--configs", str(configs),
        "--version", args.version,
        "--output", str(manifest),
    ])
    run([
        py, "tools/export_submission_cpp_v3.py",
        "--manifest", str(manifest),
        "--output", str(source),
    ])

    data = json.loads(manifest.read_text(encoding="utf-8"))
    summary = {
        "manifest": str(manifest),
        "source": str(source),
        "source_bytes": source.stat().st_size,
        "source_sha256": sha256(source),
        "changed_cases": sorted(data.get("changed_cases", [])),
        "selection_metrics": sorted({
            str(case.get("selection_metric", "legacy")) for case in data["cases"]
        }),
        "version": args.version,
    }
    summary_path = out / "build_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
