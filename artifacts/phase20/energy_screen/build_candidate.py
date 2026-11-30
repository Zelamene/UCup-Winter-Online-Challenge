#!/usr/bin/env python3
"""Build a candidate binary from the top energy-screen replacement per case."""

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
RESULTS = ROOT / "artifacts/phase20/energy_screen/energy_screen_results.json"
OUT_DIR = ROOT / "artifacts/phase20/energy_screen"
EXPORTER = TOOLS / "export_submission_cpp_v3.py"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--tag", default="top1")
    args = parser.parse_args()

    rows = json.loads(RESULTS.read_text(encoding="utf-8"))
    manifest = json.loads(V21_MANIFEST.read_text(encoding="utf-8"))
    picks = []
    for row in rows:
        case = row["case"]
        top = row["top"][args.rank - 1]
        replaced = int(top["replaced"])
        config = ce.clean_config(top["config"])
        case_json = next(item for item in manifest["cases"] if item["n"] == {1:648,4:1296,7:1944,10:3888}[case])
        if len(case_json["trajectories"]) != 6:
            raise RuntimeError(f"case {case}: expected six trajectories")
        case_json["trajectories"][replaced] = config
        picks.append(
            {
                "case": case,
                "rank": args.rank,
                "replaced": replaced,
                "config": config,
                "spec": top["spec"],
                "improve_fraction": top["improve_fraction"],
                "average_reduction": top["average_reduction"],
            }
        )

    manifest_path = OUT_DIR / f"candidate_manifest_{args.tag}.json"
    source_path = OUT_DIR / f"candidate_{args.tag}.cpp"
    exe_path = OUT_DIR / f"candidate_{args.tag}.exe"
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
    picks_path = OUT_DIR / f"candidate_picks_{args.tag}.json"
    picks_path.write_text(json.dumps(picks, indent=2) + "\n", encoding="utf-8")
    print(f"built {exe_path}")
    print(f"picks {picks_path}")


if __name__ == "__main__":
    main()
