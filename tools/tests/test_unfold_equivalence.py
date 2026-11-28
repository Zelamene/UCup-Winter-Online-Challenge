#!/usr/bin/env python3
"""U1 equivalence: torch unrolled K-spin must match the frozen v19 reference."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from kspin_reference import decode as scalar_decode  # noqa: E402
from qam_pairs import pair_tables  # noqa: E402
from real_bench import build_case  # noqa: E402
from unfold_kspin_torch import KSpinUnfolded, load_v19_params  # noqa: E402

FRAMES = 50
CASES = ((4, 1296, 648), (10, 3888, 1944))
SNR = 6.0
SEED = 4242
TOLERANCE = 1e-12


class UnfoldEquivalenceTests(unittest.TestCase):
    def test_float64_forward_matches_v19_reference(self) -> None:
        torch.set_default_dtype(torch.float64)
        for case_index, n, k in CASES:
            with self.subTest(case=case_index, n=n, k=k):
                case = build_case(
                    n, k, FRAMES, SNR, SEED, noise_scale=1.001120, llr_sigma="nominal"
                )
                llr = np.asarray(case["llr"], dtype=np.float64)
                h_info = np.array(
                    [np.flatnonzero(row[:k]) for row in case["h"]], dtype=np.int64
                )
                tables = pair_tables(llr, SNR)
                params = load_v19_params(case_index)
                model = KSpinUnfolded(
                    h_info=h_info, k=k, base_params=params, steps=50, dtype=torch.float64
                )
                self.assertEqual(model.steps, 50)
                with torch.no_grad():
                    x, hard, tail = model(
                        torch.from_numpy(llr),
                        torch.from_numpy(h_info),
                        tables,
                        return_hard=True,
                        return_tail=True,
                    )
                expected = [
                    scalar_decode(
                        llr[index], case["h"], k, SNR, params, steps=50, return_soft=True
                    )
                    for index in range(FRAMES)
                ]
                reference_hard = np.stack([item[0] for item in expected])
                reference_x = np.stack([item[1] for item in expected])
                np.testing.assert_array_equal(
                    hard.detach().cpu().numpy(), reference_hard
                )
                difference = float(
                    np.max(np.abs(x.detach().cpu().numpy() - reference_x))
                )
                self.assertLessEqual(difference, TOLERANCE)
                self.assertEqual(tuple(tail.shape), (5, FRAMES, k))
                print(
                    f"case {case_index:>2d} N={n} K={k}: hard decisions identical "
                    f"({FRAMES} frames), max |x - x_ref| = {difference:.3e}",
                    flush=True,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
