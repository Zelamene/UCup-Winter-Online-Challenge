#!/usr/bin/env python3
"""Build a candidate binary from the first N greedy energy-screen swaps."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[3] / "tools"
sys.path.insert(0, str(TOOLS))

import phase17_cpp_eval as ce  # noqa: E402

ROOT = TOOLS.parent
V21_MANIFEST = ROOT / "submissions/v21/manifest.json"
STACKED = ROOT / "artifacts/phase20/energy_screen/stacked_replacements.json"
OUT_DIR = ROOT / "artifacts/phase20/energy_screen"
EXPORTER = TOOLS / "export_submission_cpp_v3.py"
DIMS = {1: 648, 4: 1296, 7: 1944, 10: 3888}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swaps", type=int, default=2)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    tag = args.tag or f"stack{args.swaps}"

    rows = json.loads(STACKED.read_text(encoding="utf-8"))
    manifest = json.loads(V21_MANIFEST.read_text(encoding="utf-8"))
    picks = []
    for row in rows:
        case = row["case"]
        case_json = next(item for item in manifest["cases"] if item["n"] == DIMS[case])
        applied = []
        for step in row["steps"][: args.swaps]:
            slot = int(step["drop_slot"])
            config = ce.clean_config(step["add_config"])
            case_json["trajectories"][slot] = config
            applied.append(
                {
                    "slot": slot,
                    "config": config,
                    "spec": step["add_spec"],
                    "improve_fraction": step["improve_fraction"],
                    "average_reduction": step["average_reduction"],
                }
            )
        picks.append({"case": case, "swaps": applied})

    manifest_path = OUT_DIR / f"candidate_manifest_{tag}.json"
    source_path = OUT_DIR / f"candidate_{tag}.cpp"
    exe_path = OUT_DIR / f"candidate_{tag}.exe"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, str(EXPORTER), "--manifest", str(manifest_path), "--output", str(source_path)],
        check=True,
    )
    subprocess.run(
        [
            str(ce.COMPILER),
            "-std=c++17", "-O2", "-Wall", "-Wextra", "-pedantic",
            str(source_path), "-o", str(exe_path),
        ],
        check=True,
    )
    picks_path = OUT_DIR / f"candidate_picks_{tag}.json"
    picks_path.write_text(json.dumps(picks, indent=2) + "\n", encoding="utf-8")
    print(f"built {exe_path}")
    print(f"picks {picks_path}")


if __name__ == "__main__":
    main()
