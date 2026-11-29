#!/usr/bin/env python3
"""Fast frame-matched C++ evaluation harness for Phase 17 Track T.

The accepted v19 exporter is used unmodified to emit decoder code.  This module
then patches only the generated ``main`` so one compiled binary can evaluate
many K-spin trajectories/portfolios on the same input and report per-frame
information-bit errors.  No exporter, validator, submission or final-gate file
is modified.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from baseline_cache import cache_path  # noqa: E402
from binary_io import write_input  # noqa: E402
from real_bench import build_case, write_answers  # noqa: E402

ROOT = TOOLS_DIR.parent
ARTIFACTS = ROOT / "artifacts" / "phase17"
V19_CACHE = ROOT / "artifacts" / "baseline_cache_v19"
WORK = ARTIFACTS / "cpp"
EXPORTER = TOOLS_DIR / "export_submission_cpp_v3.py"
V19_MANIFEST = ROOT / "artifacts" / "phase16_case_manifest_v19.json"
COMPILER = Path(
    r"C:\Users\shazi\Downloads\UCup-Winter-Online-Challenge\artifacts\build\w64devkit\bin\g++.exe"
)
DEFAULT_TRAJ = {
    "tau": 2.976, "xi": 1.0, "lambd": 1.0, "delta": 3.441,
    "dt": 0.47, "beta": 0.317, "g": 0.98, "clip": 2.8,
    "pair_gamma": 0.0, "pair_scale": 1.0, "energy_lambda": 1.0,
    "joint_pairs": 1, "select_unclipped": 0,
}


def clean_config(config: dict[str, Any]) -> dict[str, Any]:
    result = dict(DEFAULT_TRAJ)
    for key in DEFAULT_TRAJ:
        if key in config:
            result[key] = config[key]
    for key in ("joint_pairs", "select_unclipped"):
        result[key] = int(result[key])
    for key in (
        "tau", "xi", "lambd", "delta", "dt", "beta", "g", "clip",
        "pair_gamma", "pair_scale", "energy_lambda",
    ):
        result[key] = float(result[key])
    return result


def v19_manifest() -> dict[str, Any]:
    return json.loads(V19_MANIFEST.read_text(encoding="utf-8"))


def eval_case(
    index: int,
    trajectory_sets: list[list[dict[str, Any]]],
    note: str,
    selection_metric: str | None = None,
) -> dict[str, Any]:
    case = dict(v19_manifest()["cases"][index - 1])
    trajectories = [clean_config(traj) for traj in trajectory_sets[0]]
    case["trajectories"] = trajectories
    case["dt"] = float(trajectories[0]["dt"])
    case["mode"] = "kspin"
    case["combine"] = "energy"
    case["steps"] = 50
    case["note"] = note
    if selection_metric is not None:
        case["selection_metric"] = selection_metric
    return case


def build_manifest(
    index: int,
    trajectory_sets: list[list[dict[str, Any]]],
    tag: str,
    selection_metric: str | None = None,
) -> tuple[Path, Path, Path]:
    WORK.mkdir(parents=True, exist_ok=True)
    manifest = v19_manifest()
    manifest["cases"] = [
        eval_case(
            index, [trajectories], f"phase17 {tag} config {position}", selection_metric
        )
        for position, trajectories in enumerate(trajectory_sets)
    ]
    manifest["version"] = f"phase17_eval_{tag}"
    manifest["phase"] = 17
    digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    stem = f"N{index}_{tag}_{digest}"
    manifest_path = WORK / f"{stem}_manifest.json"
    source_path = WORK / f"{stem}_raw.cpp"
    harness_path = WORK / f"{stem}_harness.cpp"
    exe_path = WORK / f"{stem}.exe"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    subprocess.run(
        [sys.executable, str(EXPORTER), "--manifest", str(manifest_path), "--output", str(source_path)],
        check=True,
    )
    harness_path.write_text(patch_main(source_path.read_text(encoding="utf-8")), encoding="utf-8")
    if not exe_path.exists() or exe_path.stat().st_mtime < harness_path.stat().st_mtime:
        subprocess.run(
            [
                str(COMPILER), "-std=c++17", "-O2", "-Wall", "-Wextra", "-pedantic",
                str(harness_path), "-o", str(exe_path),
            ],
            check=True,
        )
    return manifest_path, harness_path, exe_path


def patch_main(source: str) -> str:
    """Patch generated main to decode requested config indices and emit errors."""
    if "#include <cstdlib>" not in source:
        marker = "#include <cstdint>\n"
        if marker not in source:
            raise RuntimeError("cannot find include marker in generated source")
        source = source.replace(marker, marker + "#include <cstdlib>\n", 1)
    if "#include <string>" not in source:
        marker = "#include <iostream>\n"
        if marker not in source:
            raise RuntimeError("cannot find iostream marker in generated source")
        source = source.replace(marker, marker + "#include <string>\n", 1)
    if "#include <iomanip>" not in source:
        marker = "#include <iostream>\n"
        if marker not in source:
            raise RuntimeError("cannot find iostream marker in generated source")
        source = source.replace(marker, marker + "#include <iomanip>\n", 1)
    exact_metric = "static double shared_exact_energy(" in source
    per_case_metric = "int shared_exact_energy;" in source

    old_main = "int main() {"
    helpers = """static bool apply_traj_override(
    TrajectoryConfig& cfg, const std::string& key, double value
) {
    if (key == "tau") cfg.tau = value;
    else if (key == "xi") cfg.xi = value;
    else if (key == "lambd") cfg.lambd = value;
    else if (key == "delta") cfg.delta = value;
    else if (key == "energy_lambda") cfg.energy_lambda = value;
    else if (key == "dt") cfg.dt = value;
    else if (key == "beta") cfg.beta = value;
    else if (key == "parity_scale") cfg.parity_scale = value;
    else if (key == "joint_pairs") cfg.joint_pairs = static_cast<int>(value);
    else if (key == "pair_gamma") cfg.pair_gamma = value;
    else if (key == "pair_scale") cfg.pair_scale = value;
    else if (key == "g") cfg.g = value;
    else if (key == "clip") cfg.clip = value;
    else if (key == "select_unclipped") cfg.select_unclipped = static_cast<int>(value);
    else return false;
    return true;
}

static std::vector<std::string> split_top_level(const std::string& text) {
    std::vector<std::string> parts;
    int depth = 0;
    size_t start = 0;
    for (size_t index = 0; index < text.size(); ++index) {
        const char ch = text[index];
        if (ch == '{') ++depth;
        else if (ch == '}') --depth;
        else if (ch == ',' && depth == 0) {
            parts.push_back(text.substr(start, index - start));
            start = index + 1;
        }
    }
    parts.push_back(text.substr(start));
    return parts;
}

"""
    new_main = """int main(int argc, char** argv) {
    std::vector<std::string> config_specs;
    for (int argument = 1; argument < argc; ++argument) {
        config_specs.push_back(argv[argument]);
    }
    bool hards_mode = false;
    if (!config_specs.empty() && config_specs[0] == "--hards") {
        hards_mode = true;
        config_specs.erase(config_specs.begin());
    }
    if (config_specs.empty()) config_specs.push_back("0");
"""
    if source.count(old_main) != 1:
        raise RuntimeError("unexpected main signature in generated source")
    source = source.replace(old_main, helpers + new_main, 1)

    old_answers = """    int unused = 0;
    for (int row = 0; row < k; ++row) {
        for (int col = 0; col < n; ++col) {
            std::cin >> unused;
        }
    }
    static_cast<void>(unused);
"""
    new_answers = """    int unused = 0;
    for (int row = 0; row < k; ++row) {
        for (int col = 0; col < n; ++col) {
            std::cin >> unused;
        }
    }
    static_cast<void>(unused);
    std::vector<std::vector<int>> answers(
        static_cast<size_t>(b), std::vector<int>(static_cast<size_t>(n))
    );
    for (int sample = 0; sample < b; ++sample) {
        for (int col = 0; col < n; ++col) {
            std::cin >> answers[static_cast<size_t>(sample)][static_cast<size_t>(col)];
        }
    }
"""
    if old_answers not in source:
        raise RuntimeError("unexpected answers block in generated source")
    source = source.replace(old_answers, new_answers, 1)

    count_match = re.search(r"static const CaseConfig CASES\[(\d+)\]", source)
    if count_match is None:
        raise RuntimeError("cannot find generated CASES array")
    config_count = int(count_match.group(1))
    source = source[:count_match.start()] + (
        f"static constexpr int CONFIG_COUNT = {config_count};\n"
    ) + source[count_match.start():]

    start = source.index("    const CaseConfig* active = &FALLBACK;")
    end = source.index("    const bool case_kspin =", start)
    new_dispatch = """    for (size_t spec_index = 0; spec_index < config_specs.size(); ++spec_index) {
        const std::string& spec = config_specs[spec_index];
        std::vector<TrajectoryConfig> selected_trajectories;
        for (const std::string& part : split_top_level(spec)) {
            if (part.empty()) {
                std::cerr << "bad config spec " << spec << "\\n";
                return 2;
            }
            const size_t brace = part.find('{');
            const std::string id_part = brace == std::string::npos
                ? part : part.substr(0, brace);
            const int trajectory_id = std::stoi(id_part);
            if (trajectory_id < 0 || trajectory_id >= CONFIG_COUNT) {
                std::cerr << "bad config index " << trajectory_id << "\\n";
                return 2;
            }
            const CaseConfig& source = CASES[static_cast<size_t>(trajectory_id)];
            TrajectoryConfig trajectory = source.trajectories[0];
            if (brace != std::string::npos) {
                if (part.back() != '}') {
                    std::cerr << "bad override spec " << part << "\\n";
                    return 2;
                }
                const std::string body = part.substr(brace + 1, part.size() - brace - 2);
                for (const std::string& assignment : split_top_level(body)) {
                    const size_t equals = assignment.find('=');
                    if (equals == std::string::npos) {
                        std::cerr << "bad override " << assignment << "\\n";
                        return 2;
                    }
                    const std::string key = assignment.substr(0, equals);
                    const double value = std::stod(assignment.substr(equals + 1));
                    if (!apply_traj_override(trajectory, key, value)) {
                        std::cerr << "unknown override " << key << "\\n";
                        return 2;
                    }
                }
            }
            selected_trajectories.push_back(trajectory);
        }
        CaseConfig selected_case = CASES[0];
        selected_case.count = static_cast<int>(selected_trajectories.size());
        selected_case.trajectories = selected_trajectories.data();
        selected_case.combine = Combine::Energy;
        const CaseConfig* active = &selected_case;
        std::vector<int> frame_errors;
        frame_errors.reserve(static_cast<size_t>(b));

        if (hards_mode) {
            if (selected_trajectories.size() != 1) {
                std::cerr << "hards mode requires a single trajectory\\n";
                return 2;
            }
            const TrajectoryConfig& cfg = selected_trajectories[0];
            std::vector<double> softs(static_cast<size_t>(k));
            std::vector<int> hard_errors;
            std::vector<double> hard_energies;
            hard_errors.reserve(static_cast<size_t>(b));
            hard_energies.reserve(static_cast<size_t>(b));
            for (int sample = 0; sample < b; ++sample) {
                const std::vector<double>& row = llr[static_cast<size_t>(sample)];
                std::vector<PairTables> frame_tables;
                bool frame_joint = false;
                if (cfg.joint_pairs == 1) {
                    double bad_fraction = 0.0;
                    frame_tables.push_back(build_pair_tables(row, active->snr, bad_fraction, true));
                    frame_joint = bad_fraction <= 0.001;
                }
                const std::vector<double>* pair_linear =
                    frame_joint ? &frame_tables[0].linear : nullptr;
                const std::vector<double>* pair_d =
                    frame_joint ? &frame_tables[0].d : nullptr;
                std::vector<int> info_hards = run_kspin_trajectory(
                    row, k, info_starts, info_cols, cfg, softs, pair_linear, pair_d
                );
                const std::vector<double> weights = kspin_parity_weights(
                    row, k, m, cfg.g, cfg.clip
                );
                const double energy = __HARD_ENERGY_EXPR__;
                int errors = 0;
                for (int col = 0; col < k; ++col) {
                    if (info_hards[static_cast<size_t>(col)]
                        != answers[static_cast<size_t>(sample)][static_cast<size_t>(col)]) {
                        ++errors;
                    }
                }
                hard_errors.push_back(errors);
                hard_energies.push_back(energy);
            }
            std::cout << spec_index;
            for (int value : hard_errors) std::cout << ' ' << value;
            std::cout << "\\nE " << spec_index;
            std::cout << std::setprecision(17);
            for (double value : hard_energies) std::cout << ' ' << value;
            std::cout << '\\n';
            continue;
        }

"""
    legacy_hard_energy_expr = """kspin_energy_score(
                        info_hards, row, k, info_starts, info_cols, weights,
                        pair_linear, pair_d, cfg.select_unclipped
                    )"""
    exact_hard_energy_expr = """shared_exact_energy(
                        encode_kspin_parity(info_hards, k, info_starts, info_cols),
                        frame_joint ? frame_tables[0].linear : row,
                        frame_joint ? &frame_tables[0].d : nullptr
                    )"""
    if exact_metric and per_case_metric:
        hard_energy_expr = (
            "(active->shared_exact_energy\n"
            "                        ? " + exact_hard_energy_expr
            + "\n                        : " + legacy_hard_energy_expr + ")"
        )
    elif exact_metric:
        hard_energy_expr = exact_hard_energy_expr
    else:
        hard_energy_expr = legacy_hard_energy_expr
    new_dispatch = new_dispatch.replace("__HARD_ENERGY_EXPR__", hard_energy_expr)
    source = source[:start] + new_dispatch + source[end:]

    output_start = source.index("        for (int col = 0; col < n; ++col) {\n            std::cout << decided")
    output_end = source.index("    return 0;\n}", output_start)
    new_output = """        int errors = 0;
        for (int col = 0; col < k; ++col) {
            if (decided[static_cast<size_t>(col)] != answers[static_cast<size_t>(sample)][static_cast<size_t>(col)]) {
                ++errors;
            }
        }
        frame_errors.push_back(errors);
    }
    std::cout << spec_index;
    for (int value : frame_errors) std::cout << ' ' << value;
    std::cout << '\\n';
}
"""
    source = source[:output_start] + new_output + source[output_end:]
    if "int main(" not in source or "<cstdlib>" not in source:
        raise RuntimeError("patch failed sanity check")
    return source


def prepare_input(index: int, seed: int, frames: int, snr: float | None = None) -> Path:
    """Build judge input matching the first ``frames`` cached v19 frames.

    The real-bench generator consumes a seed-dependent number of RNG draws for
    the requested frame count, so a 100-frame case is not the first 100 frames
    of a 1000-frame case.  Always generate the cached frame count and slice.
    """
    WORK.mkdir(parents=True, exist_ok=True)
    case = v19_manifest()["cases"][index - 1]
    n, k = int(case["n"]), int(case["k"])
    if snr is None:
        snr = float(case["snr"])
    cached = int(np.load(cache_path(V19_CACHE, n, k, seed)).size)
    if not 1 <= frames <= cached:
        raise ValueError(f"case {index} seed {seed}: requested {frames}, cached {cached}")
    snr_tag = f"snr{float(snr):.6f}".replace(".", "p")
    path = WORK / f"input_N{index}_s{seed}_f{frames}_c{cached}_{snr_tag}.txt"
    if path.exists():
        return path
    generated = build_case(
        n, k, cached, snr, seed,
        noise_scale=1.001120, llr_sigma="nominal",
    )
    sliced = dict(generated)
    sliced["b"] = frames
    sliced["llr"] = generated["llr"][:frames]
    sliced["answers"] = generated["answers"][:frames]
    body = path.with_suffix(".body.txt")
    answers = path.with_suffix(".answers.txt")
    write_input(sliced, body)
    write_answers(sliced, answers)
    path.write_text(body.read_text(encoding="utf-8") + answers.read_text(encoding="utf-8"), encoding="utf-8")
    return path


def evaluate(
    exe: Path,
    input_path: Path,
    specs: list[str] | int,
) -> list[np.ndarray]:
    """Evaluate trajectory specs such as ``"3"`` or ``"3,7,12"``."""
    if isinstance(specs, int):
        specs = [str(index) for index in range(specs)]
    specs = [str(spec) for spec in specs]
    if not specs:
        raise ValueError("no trajectory specs requested")
    args = [str(exe)] + specs
    with Path(input_path).open("rb") as handle:
        completed = subprocess.run(args, stdin=handle, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"{Path(exe).name} exited {completed.returncode}: {completed.stderr[-1000:]}"
        )
    rows: dict[int, np.ndarray] = {}
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        values = [int(value) for value in line.split()]
        rows[int(values[0])] = np.asarray(values[1:], dtype=np.int64)
    if sorted(rows) != list(range(len(specs))):
        raise RuntimeError(f"expected {len(specs)} result rows, got {sorted(rows)}")
    frames = len(rows[0])
    if any(len(row) != frames for row in rows.values()):
        raise RuntimeError("result rows have inconsistent frame counts")
    return [rows[index] for index in range(len(specs))]


def evaluate_hards(
    exe: Path,
    input_path: Path,
    specs: list[str] | int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return single-trajectory errors and exact energy scores per frame."""
    if isinstance(specs, int):
        specs = [str(index) for index in range(specs)]
    specs = [str(spec) for spec in specs]
    if not specs:
        raise ValueError("no trajectory specs requested")
    args = [str(exe), "--hards"] + specs
    with Path(input_path).open("rb") as handle:
        completed = subprocess.run(args, stdin=handle, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"{Path(exe).name} hards mode exited {completed.returncode}: "
            f"{completed.stderr[-1000:]}"
        )
    error_rows: dict[int, np.ndarray] = {}
    energy_rows: dict[int, np.ndarray] = {}
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        values = line.split()
        if values[0] == "E":
            index = int(values[1])
            energy_rows[index] = np.asarray([float(value) for value in values[2:]])
        else:
            index = int(values[0])
            error_rows[index] = np.asarray([int(value) for value in values[1:]], dtype=np.int64)
    expected = list(range(len(specs)))
    if sorted(error_rows) != expected or sorted(energy_rows) != expected:
        raise RuntimeError(
            f"expected {len(specs)} hards/energy rows, got "
            f"{sorted(error_rows)} and {sorted(energy_rows)}"
        )
    frames = len(error_rows[0])
    if any(len(error_rows[index]) != frames for index in expected):
        raise RuntimeError("inconsistent hards row lengths")
    if any(len(energy_rows[index]) != frames for index in expected):
        raise RuntimeError("inconsistent energy row lengths")
    return [error_rows[index] for index in expected], [energy_rows[index] for index in expected]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    build = sub.add_parser("build")
    build.add_argument("--case", type=int, required=True)
    build.add_argument("--configs", type=Path, required=True)
    build.add_argument("--tag", required=True)
    build.set_defaults(func="build")
    evaluate_parser = sub.add_parser("evaluate")
    evaluate_parser.add_argument("--exe", type=Path, required=True)
    evaluate_parser.add_argument("--input", type=Path, required=True)
    evaluate_parser.add_argument("--specs", nargs="+", required=True)
    evaluate_parser.add_argument("--output", type=Path, required=True)
    evaluate_parser.set_defaults(func="evaluate")
    args = parser.parse_args()
    if args.func == "build":
        payload = json.loads(Path(args.configs).read_text(encoding="utf-8"))
        sets = payload["configs"] if isinstance(payload, dict) else payload
        print(json.dumps(build_manifest(args.case, sets, args.tag), default=str))
    else:
        rows = evaluate(args.exe, args.input, args.specs)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, np.stack(rows))
        print(f"Saved {args.output} shape={np.stack(rows).shape}")


if __name__ == "__main__":
    main()
