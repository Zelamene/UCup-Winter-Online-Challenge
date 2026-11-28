import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from kspin_reference import decode, pair_channel, parity_weights, _onsager_edge
from qam_pairs import pair_tables
from real_bench import build_case
from unfold_kspin_torch import KSpinUnfolded, load_v19_params

n, k, snr = 1296, 648, 6.0
case = build_case(n, k, 1, snr, 4242, noise_scale=1.001120, llr_sigma="nominal")
llr = case["llr"]
h_info = np.array([np.flatnonzero(row[:k]) for row in case["h"]], dtype=np.int64)
tables = pair_tables(llr, snr)
params = load_v19_params(4)
print("params", params)
print("h degree", h_info.shape, "llr", llr.shape, "tables", tables[0].shape)
model = KSpinUnfolded(h_info=h_info, k=k, base_params=params)
print("effective", {key: (value if isinstance(value, (float, int)) else (value.shape, value[:2])) for key, value in model.effective_values().items()})

# reference step 0 manual
a, b, d = tables
lin, dp = pair_channel(llr[0], tuple(table[0] for table in tables), k)
w = parity_weights(llr[0], k, params["g"], params["clip"])
x = np.tanh(llr[0, :k] / params["tau"]).copy()
y = np.zeros(k)
soft = np.where(np.abs(np.clip(x, -1, 1)) < 1e-12, 1e-12, np.clip(x, -1, 1))
partner = soft[np.arange(k) ^ 1]
field = lin + dp * partner
weighted = np.zeros(k)
reaction = np.zeros(k)
for row, cols in enumerate(h_info):
    vals = soft[cols]
    pref = np.ones(len(cols) + 1)
    suff = np.ones(len(cols) + 1)
    for idx in range(len(cols)):
        pref[idx + 1] = pref[idx] * vals[idx]
    for idx in range(len(cols) - 1, -1, -1):
        suff[idx] = suff[idx + 1] * vals[idx]
    excluded = pref[:len(cols)] * suff[1:]
    weighted[cols] += w[row] * excluded
    edge = _onsager_edge(vals)
    reaction[cols] += params["beta"] * w[row] * w[row] * vals * edge
force = field + weighted - reaction
y_new = y + params["dt"] * (-(params["delta"] - 0.0) * x + params["xi"] * force)
x_new = x + params["dt"] * y_new
x_new = np.where(np.abs(x_new) > 1, np.where(x_new >= 0, 1, -1), x_new)

# torch forward, one step only via a temporary copy of model with steps=1
one = KSpinUnfolded(h_info=h_info, k=k, base_params=params, steps=1)
one._debug_print = True
with torch.no_grad():
    xt = one(torch.from_numpy(llr), torch.from_numpy(h_info), tables)
x1 = xt.numpy()[0]
print("max initial x diff", float(np.max(np.abs(x - np.tanh(llr[0, :k] / params["tau"])))))
print("max ref->torch final x diff", float(np.max(np.abs(x_new - x1))))
print("x_new[:5]", x_new[:5], "torch[:5]", x1[:5])
print("field stats", np.mean(field), np.mean(weighted), np.mean(reaction), np.mean(force))

# Manual torch step using the same primitives as the module.
L = torch.from_numpy(llr)
idx = torch.from_numpy(h_info)
soft = torch.clamp(torch.tanh(L[:, :k] / params["tau"]), -1.0, 1.0)
soft = torch.where(torch.abs(soft) < 1e-12, torch.where(soft >= 0, torch.full_like(soft, 1e-12), torch.full_like(soft, -1e-12)), soft)
partner = soft[:, torch.arange(k) ^ 1]
lin = torch.empty((1, k), dtype=torch.float64)
lin[:, 0::2] = torch.as_tensor(2.0 * tables[0][0, : k // 2])
lin[:, 1::2] = torch.as_tensor(2.0 * tables[1][0, : k // 2])
dp = torch.empty((1, k), dtype=torch.float64)
dp[:, 0::2] = torch.as_tensor(2.0 * tables[2][0, : k // 2])
dp[:, 1::2] = torch.as_tensor(2.0 * tables[2][0, : k // 2])
field_t = lin + dp * partner
gathered = soft[:, idx]
ones = torch.ones((1, idx.shape[0], 1), dtype=torch.float64)
prefix = torch.cat((ones, torch.cumprod(gathered, dim=2)), dim=2)
suffix = torch.cat((torch.flip(torch.cumprod(torch.flip(gathered, dims=(2,)), dim=2), dims=(2,)), ones), dim=2)
w_t = params["g"] * params["clip"] * torch.tanh(L[:, k:] / params["clip"])
wedge = w_t[:, :, None] * prefix[:, :, :-1] * suffix[:, :, 1:]
weighted_t = torch.zeros((1, k), dtype=torch.float64)
weighted_t.index_add_(1, idx.reshape(-1), wedge.reshape(1, -1))
q = gathered * gathered
u = 1 - q
deg = idx.shape[1]
pp = torch.zeros((1, idx.shape[0], deg + 1), dtype=torch.float64)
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
edge_t = qp[..., :deg] * ps[..., 1:] + pp[..., :deg] * qs[..., 1:]
redge = params["beta"] * (w_t * w_t)[:, :, None] * gathered * edge_t
reaction_t = torch.zeros((1, k), dtype=torch.float64)
reaction_t.index_add_(1, idx.reshape(-1), redge.reshape(1, -1))
force_t = field_t + weighted_t - reaction_t
print("max field diff", float(np.max(np.abs(field_t.numpy()[0] - field))))
print("max weighted diff", float(np.max(np.abs(weighted_t.numpy()[0] - weighted))))
print("max reaction diff", float(np.max(np.abs(reaction_t.numpy()[0] - reaction))))
print("max force diff", float(np.max(np.abs(force_t.numpy()[0] - force))))
print("MANUAL field", field_t[0, 0].item(), field_t[0, 1].item())
print("MANUAL weighted", weighted_t[0, 0].item(), weighted_t[0, 1].item())
print("MANUAL weights", w_t[0, 0].item(), w_t[0, 1].item())
print("MANUAL prefix", prefix[0, 0, :3].tolist(), "suffix", suffix[0, 0, :3].tolist())
print("MANUAL reaction", reaction[0].item(), reaction[1].item())
print("MANUAL ynew/xnew", float(y_new[0]), float((torch.tanh(L[:, :k] / params["tau"]))[0, 0]))
print("wedge ref check", float(np.max(np.abs((w[None, :, None] * (prefix[:, :, :-1] * suffix[:, :, 1:]).numpy()) - wedge.numpy()))))
print("soft model vs manual", float(np.max(np.abs(torch.clamp(torch.tanh(L[:, :k] / params["tau"]), -1, 1).numpy() - soft.numpy()))))
print("one dt/delta/xi", one.effective_values()["dt"], one.effective_values()["delta"], one.effective_values()["xi"])
y_manual = params["dt"] * (-(params["delta"] - 0.0) * torch.tanh(L[:, :k] / params["tau"]) + params["xi"] * force_t)
x_manual_t = torch.tanh(L[:, :k] / params["tau"]) + params["dt"] * y_manual
x_manual_t = torch.where(x_manual_t.abs() > 1, torch.where(x_manual_t >= 0, torch.ones_like(x_manual_t), -torch.ones_like(x_manual_t)), x_manual_t)
print("model vs manual torch", float(np.max(np.abs(xt.numpy() - x_manual_t.numpy()))))
print("model [:5]", xt.numpy()[0, :5], "manual torch [:5]", x_manual_t.numpy()[0, :5])
