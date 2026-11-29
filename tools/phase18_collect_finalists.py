#!/usr/bin/env python3
"""Collect phase-18 shared-exact T4 finalists into a build_manifest config file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    configs: dict[str, dict[str, Any]] = {}
    for path in args.result:
        report = json.loads(path.read_text(encoding="utf-8"))
        finalist = report.get("finalist")
        if finalist is None:
            print(f"skip case {report.get('case')}: no finalist in {path}")
            continue
        case = int(report["case"])
        trajectories = finalist["trajectories"]
        if not 1 <= len(trajectories) <= 6:
            raise ValueError(f"case {case}: {len(trajectories)} trajectories")
        configs[str(case)] = {
            "mode": "kspin",
            "combine": "energy",
            "selection_metric": "shared_exact",
            "trajectories": trajectories,
            "note": f"v21 shared-exact case {case}",
        }

    if not configs:
        raise SystemExit("no finalists to collect")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(configs, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Saved {args.output}: cases {sorted(map(int, configs))}")


if __name__ == "__main__":
    main()
