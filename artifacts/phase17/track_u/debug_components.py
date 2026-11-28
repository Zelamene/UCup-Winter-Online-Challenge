import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from kspin_reference import _onsager_edge, pair_channel, parity_weights
from qam_pairs import pair_tables
from real_bench import build_case
from unfold_kspin_torch import KSpinUnfolded, _exact_tanh, load_v19_params

torch.set_num_threads(1)
n, k, snr = 1296, 648, 6.0
case = build_case(n, k, 1, snr, 4242, noise_scale=1.001120, llr_sigma="nominal")
llr = case["llr"]
h_info = np.array([np.flatnonzero(row[:k]) for row in case["h"]], dtype=np.int64)
tables = pair_tables(llr, snr)
params = load_v19_params(4)
rows, deg = h_info.shape
B = 1

rates = llr[0]
linear_np, pair_d_np = pair_channel(rates, tuple(t[0] for t in tables), k)
weights_np = parity_weights(rates, k, params["g"], params["clip"])

L = torch.from_numpy(llr)
idx = torch.from_numpy(h_info)
col_index = idx.reshape(-1)
lin = torch.empty((B, k), dtype=torch.float64)
lin[:, 0::2] = torch.as_tensor(2.0 * tables[0][:, : k // 2].copy())
lin[:, 1::2] = torch.as_tensor(2.0 * tables[1][:, : k // 2].copy())
dp = torch.empty((B, k), dtype=torch.float64)
dp[:, 0::2] = torch.as_tensor(2.0 * tables[2][:, : k // 2].copy())
dp[:, 1::2] = torch.as_tensor(2.0 * tables[2][:, : k // 2].copy())

x_np = np.tanh(rates[:k] / params["tau"]).astype(np.float64, copy=True)
y_np = np.zeros(k, dtype=np.float64)
x_t = _exact_tanh(L[:, :k] / params["tau"])
y_t = torch.zeros_like(x_t)

def compare(name, a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = np.abs(a - b)
    print(f"{name:>18s}: max={diff.max():.3e} nonzero={int(np.count_nonzero(diff))}")

for step in range(50):
    soft_np = np.clip(x_np, -1.0, 1.0)
    soft_np = np.where(np.abs(soft_np) < 1e-12, np.where(soft_np >= 0.0, 1e-12, -1e-12), soft_np)
    soft_t = torch.clamp(x_t, -1.0, 1.0)
    soft_t = torch.where(soft_t.abs() < 1e-12, torch.where(soft_t >= 0, torch.full_like(soft_t, 1e-12), torch.full_like(soft_t, -1e-12)), soft_t)
    partner_np = soft_np[np.arange(k, dtype=np.intp) ^ 1]
    partner_t = soft_t[:, torch.arange(k) ^ 1]
    field_np = linear_np + pair_d_np * partner_np
    field_t = lin + dp * partner_t
    gathered_t = soft_t[:, idx]
    ones = torch.ones((B, rows, 1), dtype=torch.float64)
    prefix_t, suffix_t = KSpinUnfolded._exclusive_products(gathered_t)
    weights_t = params["g"] * params["clip"] * _exact_tanh(L[:, k:k + rows] / params["clip"])
    wedge_t = weights_t[:, :, None] * (prefix_t * suffix_t)
    weighted_t = torch.zeros((B, k), dtype=torch.float64)
    for row in range(rows):
        weighted_t[:, idx[row]] += wedge_t[:, row, :]
    q_t = gathered_t * gathered_t
    u_t = 1.0 - q_t
    pp = torch.zeros((B, rows, deg + 1), dtype=torch.float64)
    qp = torch.zeros_like(pp)
    ps = torch.zeros_like(pp)
    qs = torch.zeros_like(pp)
    pp[..., 0] = 1.0
    ps[..., deg] = 1.0
    for i in range(deg):
        pp[..., i + 1] = pp[..., i] * q_t[..., i]
        qp[..., i + 1] = qp[..., i] * q_t[..., i] + pp[..., i] * u_t[..., i]
    for i in range(deg - 1, -1, -1):
        ps[..., i] = ps[..., i + 1] * q_t[..., i]
        qs[..., i] = qs[..., i + 1] * q_t[..., i] + ps[..., i + 1] * u_t[..., i]
    edge_t = qp[..., :deg] * ps[..., 1:] + pp[..., :deg] * qs[..., 1:]
    redge_t = params["beta"] * weights_t[:, :, None] * weights_t[:, :, None] * gathered_t * edge_t
    reaction_t = torch.zeros((B, k), dtype=torch.float64)
    for row in range(rows):
        reaction_t[:, idx[row]] += redge_t[:, row, :]
    force_t = field_t + weighted_t - reaction_t

    weighted_np = np.zeros(k, dtype=np.float64)
    reaction_np = np.zeros(k, dtype=np.float64)
    prefix_np_list = []
    suffix_np_list = []
    edge_np_list = []
    for row, cols in enumerate(h_info):
        values = soft_np[cols]
        pref = np.ones(deg + 1, dtype=np.float64)
        suff = np.ones(deg + 1, dtype=np.float64)
        for i in range(deg):
            pref[i + 1] = pref[i] * values[i]
        for i in range(deg - 1, -1, -1):
            suff[i] = suff[i + 1] * values[i]
        prefix_np_list.append(pref[:deg])
        suffix_np_list.append(suff[1:])
        excluded = pref[:deg] * suff[1:]
        weighted_np[cols] += weights_np[row] * excluded
        edge_np_list.append(_onsager_edge(values))
        reaction_np[cols] += params["beta"] * weights_np[row] * weights_np[row] * values * edge_np_list[-1]
    force_np = field_np + weighted_np - reaction_np

    if step in (0, 1, 10, 25, 49):
        print(f"--- step {step} ---")
        compare("x", x_np, x_t.numpy()[0])
        compare("soft", soft_np, soft_t.numpy()[0])
        compare("field", field_np, field_t.numpy()[0])
        compare("weights", weights_np, weights_t.numpy()[0])
        compare("prefix", np.stack(prefix_np_list), prefix_t.numpy()[0])
        compare("suffix", np.stack(suffix_np_list), suffix_t.numpy()[0])
        compare("weighted", weighted_np, weighted_t.numpy()[0])
        compare("edge", np.stack(edge_np_list), edge_t.numpy()[0])
        compare("reaction", reaction_np, reaction_t.numpy()[0])
        compare("force", force_np, force_t.numpy()[0])

    schedule = step / 49.0
    pump_np = -(params["delta"] - schedule) * x_np
    pump_t = -(params["delta"] - schedule) * x_t
    y_np = y_np + params["dt"] * (pump_np + params["xi"] * force_np)
    y_t = y_t + params["dt"] * (pump_t + params["xi"] * force_t)
    x_new_np = x_np + params["dt"] * y_np
    x_new_t = x_t + params["dt"] * y_t
    if step in (0, 1, 10, 25, 49):
        compare("y_new", y_np, y_t.numpy()[0])
        compare("x_new", x_new_np, x_new_t.numpy()[0])
    clipped_np = np.abs(x_new_np) > 1.0
    clipped_t = x_new_t.abs() > 1.0
    x_new_np[clipped_np] = np.where(x_new_np[clipped_np] >= 0.0, 1.0, -1.0)
    y_np[clipped_np] = 0.0
    x_hard_t = torch.where(clipped_t, torch.where(x_new_t >= 0, torch.ones_like(x_new_t), -torch.ones_like(x_new_t)), x_new_t)
    x_t = x_hard_t.detach() + (x_new_t - x_new_t.detach())
    y_t = y_t.masked_fill(clipped_t, 0.0)
    x_np = x_new_np
