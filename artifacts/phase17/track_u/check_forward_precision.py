import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from kspin_reference import decode
from qam_pairs import pair_tables
from real_bench import build_case
from unfold_kspin_torch import KSpinUnfolded, load_v19_params

for case_index, n, k in ((4, 1296, 648), (10, 3888, 1944)):
    case = build_case(n, k, 5, 6.0, 4242, noise_scale=1.001120, llr_sigma="nominal")
    llr = np.asarray(case["llr"], dtype=np.float64)
    h_info = np.array([np.flatnonzero(row[:k]) for row in case["h"]], dtype=np.int64)
    tables = pair_tables(llr, 6.0)
    params = load_v19_params(case_index)
    model = KSpinUnfolded(h_info=h_info, k=k, base_params=params)
    with torch.no_grad():
        x, hard = model(torch.from_numpy(llr), torch.from_numpy(h_info), tables, return_hard=True)
    refs = [decode(llr[i], case["h"], k, 6.0, params, steps=50, return_soft=True) for i in range(5)]
    ref_hard = np.stack([item[0] for item in refs])
    ref_x = np.stack([item[1] for item in refs])
    print(f"case {case_index}: hard_equal={np.array_equal(hard.numpy(), ref_hard)} "
          f"max_x_diff={np.max(np.abs(x.numpy() - ref_x)):.3e}")
