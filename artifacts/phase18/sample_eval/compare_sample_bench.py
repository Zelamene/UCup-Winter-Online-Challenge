#!/usr/bin/env python3
"""Compare published-sample v21 BER with the nominal local bench prediction."""

from __future__ import annotations

import collections
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CASE_INDEX = {
    (648, 324): 1,
    (648, 432): 2,
    (648, 486): 3,
    (1296, 648): 4,
    (1296, 864): 5,
    (1296, 972): 6,
    (1944, 972): 7,
    (1944, 1296): 8,
    (1944, 1458): 9,
    (3888, 1944): 10,
    (3888, 2592): 11,
    (3888, 2916): 12,
}
NOMINAL_SNR = {
    1: 6.0,
    2: 9.0,
    3: 10.5,
    4: 6.0,
    5: 9.0,
    6: 10.5,
    7: 6.0,
    8: 9.0,
    9: 10.5,
    10: 6.0,
    11: 9.0,
    12: 10.5,
}


def main() -> None:
    rows = json.loads(
        (ROOT / "artifacts/phase18/sample_eval/v21_publish_eval.json").read_text()
    )["cases"]
    gate = json.loads(
        (ROOT / "artifacts/phase18/final_v21/v20_gate_1000.json").read_text()
    )["results"]

    totals = collections.defaultdict(lambda: [0, 0])
    for row in gate:
        totals[row["case"]][0] += row["candidate_errors"]
        totals[row["case"]][1] += row["frames"] * row["k"]
    bench_ber = {case: errors / bits for case, (errors, bits) in totals.items()}
    bench_score = {
        case: -100_000.0 * math.log10(ber) for case, ber in bench_ber.items()
    }

    print(
        f"{'case':>4} {'bench':>5} {'snr':>5} {'dSNR':>5} {'err':>7} "
        f"{'sampleBER':>10} {'benchBER':>9} {'ratio':>7} {'sampleScore':>11} "
        f"{'benchScore':>10} {'dScore':>9}"
    )
    for row in rows:
        case = CASE_INDEX[(row["n"], row["k"])]
        snr = row["snr"]
        nominal = NOMINAL_SNR[case]
        ber = row["v21"]["ber"]
        base_ber = bench_ber[case]
        score = row["v21"]["score"]
        base_score = bench_score[case]
        print(
            f"{row['case']:>4} {case:>5} {snr:>5.1f} {snr - nominal:>+5.1f} "
            f"{row['v21']['errors']:>7} {ber:>10.5f} {base_ber:>9.5f} "
            f"{ber / base_ber:>7.2f} {score:>11.0f} {base_score:>10.0f} "
            f"{score - base_score:>+9.0f}"
        )

    # Aggregate by bench case, because each case has three published SNRs.
    print("\nAggregated by bench case (3 published SNRs each):")
    groups = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])
    for row in rows:
        case = CASE_INDEX[(row["n"], row["k"])]
        group = groups[case]
        group[0] += row["v21"]["errors"]
        group[1] += row["v21"]["bits"]
        group[2] += row["snr"]
        group[3] += row["v21"]["score"]
    print(
        f"{'bench':>5} {'meanSNR':>8} {'err':>8} {'sampleBER':>10} "
        f"{'benchBER':>9} {'ratio':>7} {'meanScore':>10} {'benchScore':>10}"
    )
    for case, (errors, bits, snr_sum, score_sum) in sorted(groups.items()):
        ber = errors / bits
        print(
            f"{case:>5} {snr_sum / 3:>8.3f} {errors:>8} {ber:>10.5f} "
            f"{bench_ber[case]:>9.5f} {ber / bench_ber[case]:>7.2f} "
            f"{score_sum / 3:>10.0f} {bench_score[case]:>10.0f}"
        )


if __name__ == "__main__":
    main()
