#!/usr/bin/env python3
"""U2 gradient sanity: the training gradient must descend and match finite differences."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from train_unfold_kspin import gradient_sanity_check  # noqa: E402
from unfold_kspin_torch import KSpinUnfolded, load_v19_params  # noqa: E402


class UnfoldGradientTests(unittest.TestCase):
    def test_training_gradient_is_sane(self) -> None:
        torch.set_num_threads(8)
        torch.set_default_dtype(torch.float64)
        model = KSpinUnfolded(
            k=648,
            base_params=load_v19_params(4),
            steps=50,
            dtype=torch.float64,
            soft_wall=0.15,
        ).double()
        report = gradient_sanity_check(
            model, n=1296, k=648, snr=6.0, steps=50
        )
        self.assertTrue(report["passed"], report)
        self.assertTrue(report["monotonic"], report["descent_losses"])
        self.assertGreater(report["min_cosine"], 0.9, report["finite_difference"])
        self.assertGreater(report["gradient_norm"], 0.0)
        print(
            f"gradient sanity: monotonic over {report['descent_steps']} SGD steps, "
            f"min finite-difference cosine {report['min_cosine']:.4f}, "
            f"grad norm {report['gradient_norm']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
