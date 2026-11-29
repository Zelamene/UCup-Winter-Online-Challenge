#!/usr/bin/env python3
"""Compile the diagnostic v21 dump binary with the strict gate flags."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[3] / "tools"
sys.path.insert(0, str(TOOLS))

import phase17_cpp_eval as ce  # noqa: E402

ROOT = TOOLS.parent
SOURCE = ROOT / "artifacts/phase19/candidate_scorer/v21_dump.cpp"
EXE = ROOT / "artifacts/phase19/candidate_scorer/v21_dump.exe"


def main() -> None:
    command = [
        str(ce.COMPILER),
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-pedantic",
        "-DTAP_DIAG=1",
        str(SOURCE),
        "-o",
        str(EXE),
    ]
    subprocess.run(command, check=True)
    print(f"built {EXE}")


if __name__ == "__main__":
    main()
