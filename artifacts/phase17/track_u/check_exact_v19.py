import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import phase15_common as pc
from unfold_kspin_torch import decode_exact, load_v19_params

n, k = 1296, 648
workspace = pc.CaseWorkspace(
    n=n, k=k, seed=4242, frames=500, snr=6.0,
    cache_dir=ROOT / "artifacts" / "phase17" / "v19_cache",
)
h_info = np.array([np.flatnonzero(row[:k]) for row in workspace.case["h"]], dtype=np.int64)
hard = decode_exact(
    workspace.case["llr"], h_info, k, workspace.tables,
    load_v19_params(4), steps=50,
)
errors = pc.per_frame_errors(hard, workspace.case)
print("exact decoder errors", int(errors.sum()))
print("v19 binary cache errors", int(workspace.baseline_errors.sum()))
print("identical", bool(np.array_equal(errors, workspace.baseline_errors)))
