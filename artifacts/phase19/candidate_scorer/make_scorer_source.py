#!/usr/bin/env python3
"""Create a candidate C++ source with the seed-911 fitted scorer."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "submissions/v21/submission.cpp"
PARAMS = ROOT / "artifacts/phase19/candidate_scorer/scorer_params_seed911.json"
OUTPUT = ROOT / "artifacts/phase19/candidate_scorer/v21_scorer.cpp"

ANCHOR = "using std::size_t;\n"
SELECT_ANCHOR = (
    "            std::vector<int> selected_info = info_hards[0];\n"
    "            if (active->shared_exact_energy) {\n"
)


def cpp_double(value: float) -> str:
    return repr(float(value))


def scorer_block(params: dict[int, dict]) -> str:
    defaults = {
        case: {"params": [0.0] * 8}
        for case in range(1, 13)
    }
    defaults.update({int(row["case"]): row for row in params})

    lines = [
        "struct ScorerParams {\n",
        "    double offset[6];\n",
        "    double w_mean;\n",
        "    double w_sat;\n",
        "};\n",
        "\n",
        "static const ScorerParams SCORERS[12] = {\n",
    ]
    for case in range(1, 13):
        row = defaults[case]
        values = row["params"]
        offsets = ", ".join(cpp_double(value) for value in values[:6])
        lines.append(
            f"    {{ {{ {offsets} }}, {cpp_double(values[6])}, {cpp_double(values[7])} }},\n"
        )
    lines.extend(
        [
            "};\n",
            "\n",
            "static const ScorerParams* scorer_for(int n, int k) {\n",
            "    switch (n) {\n",
            "        case 648:\n",
            "            if (k == 324) return &SCORERS[0];\n",
            "            break;\n",
            "        case 1296:\n",
            "            if (k == 648) return &SCORERS[3];\n",
            "            break;\n",
            "        case 1944:\n",
            "            if (k == 972) return &SCORERS[6];\n",
            "            break;\n",
            "        case 3888:\n",
            "            if (k == 1944) return &SCORERS[9];\n",
            "            break;\n",
            "        default:\n",
            "            break;\n",
            "    }\n",
            "    return nullptr;\n",
            "}\n",
            "\n",
        ]
    )
    return "".join(lines)


def selection_block() -> str:
    return r'''            std::vector<int> selected_info = info_hards[0];
            const ScorerParams* scorer = scorer_for(n, k);
            if (scorer != nullptr) {
                const std::vector<double>& metric_linear =
                    frame_joint ? frame_tables[0].linear : row;
                const std::vector<double>* metric_d =
                    frame_joint ? &frame_tables[0].d : nullptr;
                std::vector<int> best_hard = encode_kspin_parity(
                    info_hards[0], k, info_starts, info_cols);
                double abs_sum = 0.0;
                int saturated = 0;
                for (int col = 0; col < k; ++col) {
                    const double ax = std::fabs(softs[0][static_cast<size_t>(col)]);
                    abs_sum += ax;
                    if (ax >= 0.999) ++saturated;
                }
                double best_score =
                    shared_exact_energy(best_hard, metric_linear, metric_d)
                    + scorer->offset[0]
                    + scorer->w_mean * (abs_sum / static_cast<double>(k))
                    + scorer->w_sat * (static_cast<double>(saturated) / static_cast<double>(k));
                for (int index = 1; index < active->count; ++index) {
                    std::vector<int> hard = encode_kspin_parity(
                        info_hards[index], k, info_starts, info_cols);
                    double soft_sum = 0.0;
                    int soft_saturated = 0;
                    for (int col = 0; col < k; ++col) {
                        const double ax = std::fabs(softs[index][static_cast<size_t>(col)]);
                        soft_sum += ax;
                        if (ax >= 0.999) ++soft_saturated;
                    }
                    const double value =
                        shared_exact_energy(hard, metric_linear, metric_d)
                        + scorer->offset[index]
                        + scorer->w_mean * (soft_sum / static_cast<double>(k))
                        + scorer->w_sat * (static_cast<double>(soft_saturated) / static_cast<double>(k));
                    if (value < best_score) {
                        best_score = value;
                        best_hard = std::move(hard);
                    }
                }
                for (int col = 0; col < k; ++col) {
                    selected_info[col] = best_hard[col];
                }
            } else if (active->shared_exact_energy) {
'''


def main() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    if text.count(ANCHOR) != 1:
        raise RuntimeError("struct anchor not unique")
    text = text.replace(ANCHOR, ANCHOR + scorer_block(json.loads(PARAMS.read_text())), 1)
    if text.count(SELECT_ANCHOR) != 1:
        raise RuntimeError(f"selection anchor count = {text.count(SELECT_ANCHOR)}")
    text = text.replace(SELECT_ANCHOR, selection_block(), 1)
    OUTPUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
