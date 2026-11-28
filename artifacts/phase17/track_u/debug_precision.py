import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from kspin_reference import decode, _onsager_edge, pair_channel, parity_weights
from qam_pairs import pair_tables
from real_bench import build_case
from unfold_kspin_torch import load_v19_params

torch.set_num_threads(1)
n, k, snr = 1296, 648, 6.0
case = build_case(n, k, 3, snr, 4242, noise_scale=1.001120, llr_sigma="nominal")
llr = case["llr"]
h_info = np.array([np.flatnonzero(row[:k]) for row in case["h"]], dtype=np.int64)
tables = pair_tables(llr, snr)
params = load_v19_params(4)
rows, deg = h_info.shape
B = llr.shape[0]

# reference states for one frame, copied step for step from kspin_reference.decode
def reference_states():
    rates = llr[0]
    a, b, d = tuple(table[0] for table in tables)
    linear, pair_d = pair_channel(rates, (a, b, d), k)
    weights = parity_weights(rates, k, params["g"], params["clip"])
    x = np.tanh(rates[:k] / params["tau"]).astype(np.float64, copy=True)
    y = np.zeros(k, dtype=np.float64)
    states = []
    for step in range(50):
        soft = np.clip(x, -1.0, 1.0)
        soft = np.where(np.abs(soft) < 1e-12, np.where(soft >= 0.0, 1e-12, -1e-12), soft)
        partner = soft[np.arange(k, dtype=np.intp) ^ 1]
        field = linear + pair_d * partner
        weighted = np.zeros(k, dtype=np.float64)
        reaction = np.zeros(k, dtype=np.float64)
        for row, cols in enumerate(h_info):
            values = soft[cols]
            pref = np.ones(deg + 1, dtype=np.float64)
            suff = np.ones(deg + 1, dtype=np.float64)
            for index in range(deg):
                pref[index + 1] = pref[index] * values[index]
            for index in range(deg - 1, -1, -1):
                suff[index] = suff[index + 1] * values[index]
            excluded = pref[:deg] * suff[1:]
            weighted[cols] += weights[row] * excluded
            edge = _onsager_edge(values)
            reaction[cols] += params["beta"] * weights[row] * weights[row] * values * edge
        force = field + weighted - reaction
        schedule = step / 49.0
        pump = -(params["delta"] - schedule) * x
        y = y + params["dt"] * (pump + params["xi"] * force)
        x_new = x + params["dt"] * y
        clipped = np.abs(x_new) > 1.0
        if np.any(clipped):
            x_new[clipped] = np.where(x_new[clipped] >= 0.0, 1.0, -1.0)
            y[clipped] = 0.0
        x = x_new
        states.append(x.copy())
    return np.stack(states)

ref_states = reference_states()


def run(mode):
    L = torch.from_numpy(llr)
    idx = torch.from_numpy(h_info)
    col_index = idx.reshape(-1)
    lin = torch.empty((B, k), dtype=torch.float64)
    lin[:, 0::2] = torch.as_tensor(2.0 * tables[0][:, : k // 2].copy())
    lin[:, 1::2] = torch.as_tensor(2.0 * tables[1][:, : k // 2].copy())
    dp = torch.empty((B, k), dtype=torch.float64)
    dp[:, 0::2] = torch.as_tensor(2.0 * tables[2][:, : k // 2].copy())
    dp[:, 1::2] = torch.as_tensor(2.0 * tables[2][:, : k // 2].copy())
    partner_index = torch.arange(k) ^ 1
    cls_index = torch.arange(k) & 1
    x = torch.tanh(L[:, :k] / params["tau"])
    y = torch.zeros_like(x)
    states = []
    for step in range(50):
        soft = torch.clamp(x, -1, 1)
        soft = torch.where(soft.abs() < 1e-12, torch.where(soft >= 0, torch.full_like(soft, 1e-12), torch.full_like(soft, -1e-12)), soft)
        partner = soft[:, partner_index]
        field = lin + dp * partner
        gathered = soft[:, idx]
        ones = torch.ones((B, rows, 1), dtype=torch.float64)
        prefix = torch.cat((ones, torch.cumprod(gathered, dim=2)), dim=2)[:, :, :-1]
        suffix = torch.cat((torch.flip(torch.cumprod(torch.flip(gathered, dims=(2,)), dim=2), dims=(2,)), ones), dim=2)[:, :, 1:]
        w = params["g"] * params["clip"] * torch.tanh(L[:, k:k + rows] / params["clip"])
        wedge = w[:, :, None] * prefix * suffix
        weighted = torch.zeros((B, k), dtype=torch.float64)
        if mode == "index_add":
            weighted.index_add_(1, col_index, wedge.reshape(B, -1))
        else:
            for row in range(rows):
                weighted[:, idx[row]] += wedge[:, row, :]
        q = gathered * gathered
        u = 1 - q
        pp = torch.zeros((B, rows, deg + 1), dtype=torch.float64)
        qp = torch.zeros_like(pp)
        ps = torch.zeros_like(pp)
        qs = torch.zeros_like(pp)
        pp[..., 0] = 1.0
        ps[..., deg] = 1.0
        for i in range(deg):
            pp[..., i + 1] = pp[..., i] * q[..., i]
            qp[..., i + 1] = qp[..., i] * q[..., i] + pp[..., i] * u[..., i]
        for i in range(deg - 1, -1, -1):
            ps[..., i] = ps[..., i + 1] * q[..., i]
            qs[..., i] = qs[..., i + 1] * q[..., i] + ps[..., i + 1] * u[..., i]
        edge = qp[..., :deg] * ps[..., 1:] + pp[..., :deg] * qs[..., 1:]
        redge = params["beta"] * (w * w)[:, :, None] * gathered * edge
        reaction = torch.zeros((B, k), dtype=torch.float64)
        if mode == "index_add":
            reaction.index_add_(1, col_index, redge.reshape(B, -1))
        else:
            for row in range(rows):
                reaction[:, idx[row]] += redge[:, row, :]
        force = field + weighted - reaction
        schedule = step / 49.0
        pump = -(params["delta"] - schedule) * x
        y_new = y + params["dt"] * (pump + params["xi"] * force)
        x_new = x + params["dt"] * y_new
        clipped = x_new.abs() > 1.0
        x_hard = torch.where(clipped, torch.where(x_new >= 0, torch.ones_like(x_new), -torch.ones_like(x_new)), x_new)
        x = x_hard.detach() + (x_new - x_new.detach())
        y = y_new.masked_fill(clipped, 0.0)
        states.append(x.detach().numpy().copy())
    return np.stack(states)

for mode in ("index_add", "row_loop"):
    states = run(mode)
    diff = np.abs(states[:, 0, :] - ref_states)
    print(mode, "final max diff", float(diff[-1].max()))
    print(mode, "first step >1e-12", next((s for s in range(50) if diff[s].max() > 1e-12), None))
    print(mode, "per-step max diff at 0,1,10,25,49", [float(diff[s].max()) for s in (0, 1, 10, 25, 49)])
