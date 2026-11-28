import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import phase15_common as pc
from qam_pairs import pair_tables
from real_bench import build_case
from unfold_kspin_torch import KSpinUnfolded, decode_exact

checkpoint = torch.load(ROOT / "artifacts/phase17/segments/latest_0100.pt", map_location="cpu", weights_only=False)
case = build_case(1296, 648, 16, 6.0, 4242, noise_scale=1.001120, llr_sigma="nominal")
h_info = np.array([np.flatnonzero(row[:648]) for row in case["h"]], dtype=np.int64)
tables = pair_tables(case["llr"], 6.0)
model = KSpinUnfolded(k=648, base_params=checkpoint["base_params"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
with torch.no_grad():
    _, hard_t = model(torch.from_numpy(case["llr"]), torch.from_numpy(h_info), tables, return_hard=True)
hard_n = decode_exact(case["llr"], h_info, 648, tables, model.effective_values(), steps=50)
hard_t = hard_t.numpy()
print("frame agreement", float(np.all(hard_t == hard_n, axis=1).mean()))
print("info-bit agreement", float((hard_t[:, :648] == hard_n[:, :648]).mean()))
print("errors torch", int(pc.per_frame_errors(hard_t, case).sum()))
print("errors numpy", int(pc.per_frame_errors(hard_n, case).sum()))
