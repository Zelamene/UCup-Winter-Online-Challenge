#!/usr/bin/env python3
"""Create a diagnostic copy of v21 that dumps final candidate state.

The emitted file is binary and separate from stdout, so judge-format output is
unchanged. Selection code is untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "submissions/v21/submission.cpp"
OUTPUT = ROOT / "artifacts/phase19/candidate_scorer/v21_dump.cpp"

INCLUDE_ANCHOR = "#include <cstdint>\n"
INCLUDE_ADD = "#include <cstdio>\n#include <cstdlib>\n"

INSERT_ANCHOR = "    std::vector<int> selected_info = info_hards[0];\n"

DUMP_BLOCK = r'''#ifdef TAP_DIAG
    if (const char* diag_path = std::getenv("TAP_DIAG_PATH")) {
        static bool diag_header_written = false;
        std::FILE* diag = std::fopen(diag_path, diag_header_written ? "ab" : "wb");
        if (diag != nullptr) {
            if (!diag_header_written) {
                const int32_t magic = 0x50443139;
                const int32_t version = 1;
                std::fwrite(&magic, sizeof(int32_t), 1, diag);
                std::fwrite(&version, sizeof(int32_t), 1, diag);
                std::fwrite(&n, sizeof(int32_t), 1, diag);
                std::fwrite(&k, sizeof(int32_t), 1, diag);
                std::fwrite(&b, sizeof(int32_t), 1, diag);
                std::fwrite(&active->count, sizeof(int32_t), 1, diag);
                diag_header_written = true;
            }
            const std::vector<double>& metric_linear =
                frame_joint ? frame_tables[0].linear : row;
            const std::vector<double>* metric_d =
                frame_joint ? &frame_tables[0].d : nullptr;
            for (int index = 0; index < active->count; ++index) {
                const std::vector<int> hard = encode_kspin_parity(
                    info_hards[index], k, info_starts, info_cols);
                const double energy =
                    shared_exact_energy(hard, metric_linear, metric_d);
                double abs_sum = 0.0;
                int saturated = 0;
                for (int col = 0; col < k; ++col) {
                    const double ax = std::fabs(softs[index][static_cast<size_t>(col)]);
                    abs_sum += ax;
                    if (ax >= 0.999) ++saturated;
                }
                const double mean_abs = abs_sum / static_cast<double>(k);
                const double sat_frac =
                    static_cast<double>(saturated) / static_cast<double>(k);
                std::fwrite(&energy, sizeof(double), 1, diag);
                std::fwrite(&mean_abs, sizeof(double), 1, diag);
                std::fwrite(&sat_frac, sizeof(double), 1, diag);
                for (int col = 0; col < k; ++col) {
                    const uint8_t bit =
                        info_hards[index][static_cast<size_t>(col)] ? 1 : 0;
                    std::fwrite(&bit, sizeof(uint8_t), 1, diag);
                }
            }
            std::fflush(diag);
            std::fclose(diag);
        }
    }
#endif

'''


def main() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    if INCLUDE_ANCHOR not in text:
        raise RuntimeError("include anchor not found")
    text = text.replace(INCLUDE_ANCHOR, INCLUDE_ANCHOR + INCLUDE_ADD, 1)
    if text.count(INSERT_ANCHOR) != 1:
        raise RuntimeError(f"expected one insertion anchor, got {text.count(INSERT_ANCHOR)}")
    text = text.replace(INSERT_ANCHOR, DUMP_BLOCK + INSERT_ANCHOR, 1)
    OUTPUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
