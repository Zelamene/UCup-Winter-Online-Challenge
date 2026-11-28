#!/usr/bin/env python3
"""Unrolled K-spin bSB dynamics with learnable per-step taps (track U).

The forward pass is a wall-for-wall copy of :mod:`kspin_reference`, including
the clipped parity field, exclusive check products, the Onsager recurrence,
Gray-pair channel, and the hard-spin clamp/reset.  Every learnable parameter is
stored as a log multiplier around an accepted v19 base value, so initialising
the module with v19 parameters reproduces the scalar reference exactly.

The companion :func:`decode_exact` evaluates the same learned dynamics with
numpy on fixed validation frames; it is the decoder used by the U3 gate.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from kspin_reference import DEFAULT_PARAMS, normalise_params  # noqa: E402

ROOT = TOOLS_DIR.parent
V19_MANIFEST = ROOT / "artifacts" / "phase16_case_manifest_v19.json"
EPS = 1e-12
STEPS = 50
CLASS_COUNT = 2
LOG_RADIUS = math.log(2.0)


class _ExactTanh(torch.autograd.Function):
    """numpy's tanh in forward, the usual derivative in backward.

    Torch and numpy use different tanh kernels and can differ by one ULP.  The
    unfolded decoder's chaotic bSB dynamics amplify that difference over 50
    steps, so the equivalence path uses numpy's bitwise tanh while preserving a
    straight-through analytic gradient for training.
    """

    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        result = np.tanh(value.detach().cpu().numpy())
        saved = torch.as_tensor(result, dtype=value.dtype, device=value.device)
        ctx.save_for_backward(saved)
        return saved.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        (result,) = ctx.saved_tensors
        return grad_output * (1.0 - result * result)


def _exact_tanh(value: torch.Tensor) -> torch.Tensor:
    return _ExactTanh.apply(value)


def load_v19_params(case_index: int = 4, manifest: Path | str | None = None) -> dict[str, Any]:
    """Read the accepted v19 K-spin trajectory for one manifest case."""
    path = Path(manifest) if manifest is not None else V19_MANIFEST
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    case = payload["cases"][int(case_index) - 1]
    if str(case.get("mode", "")) != "kspin":
        raise ValueError(f"case {case_index} in {path} is not K-spin")
    trajectories = case.get("trajectories", [])
    if len(trajectories) != 1:
        raise ValueError(f"case {case_index} has {len(trajectories)} trajectories, expected 1")
    params = normalise_params(trajectories[0])
    params["joint_pairs"] = int(trajectories[0].get("joint_pairs", 1))
    return params


class KSpinUnfolded(nn.Module):
    """50-step differentiable K-spin decoder with per-step learnable taps.

    ``log_xi``, ``log_dt``, ``log_delta``, ``log_beta`` and ``log_g`` hold the
    logarithms of the accepted v19 values (one entry per step).  ``log_clip``
    is a scalar log.  ``log_tau_cls``, ``log_xi_cls`` and ``log_beta_cls`` hold
    the logarithms of the per-class multipliers for ``i & 1`` and start at the
    v19 value for tau and at 1.0 for xi/beta.  ``pair_gamma`` is linear and
    starts at the v19 value (zero for case 4).

    Effective values use ``base * exp(log_param - log(base))``.  At
    initialisation the exponent is exactly zero, so every effective value
    equals the v19 constant bit for bit.
    """

    def __init__(
        self,
        h_info: np.ndarray | torch.Tensor | None = None,
        k: int | None = None,
        base_params: dict[str, Any] | None = None,
        steps: int = STEPS,
        dtype: torch.dtype = torch.float64,
        soft_wall: float = 0.0,
    ) -> None:
        super().__init__()
        cfg = normalise_params(dict(DEFAULT_PARAMS) if base_params is None else base_params)
        if int(cfg["joint_pairs"]) != 1:
            raise ValueError("the unfolded decoder requires joint_pairs=1")
        self.steps = int(steps)
        self.dtype = dtype
        if k is None:
            raise ValueError("k is required; H info indices only give (m, degree)")
        self.k = int(k)
        if self.k <= 0 or self.k % 4 != 0:
            raise ValueError(f"K must be positive and divisible by 4, got {self.k}")
        self.base_params = dict(cfg)
        self.tail_start = max(0, self.steps - 5)
        # Training-only smooth clamp.  Zero keeps the exact hard decoder path.
        self.soft_wall = float(soft_wall)

        base_values = {
            "xi": float(cfg["xi"]),
            "dt": float(cfg["dt"]),
            "delta": float(cfg["delta"]),
            "beta": float(cfg["beta"]),
            "g": float(cfg["g"]),
            "clip": float(cfg["clip"]),
            "tau_cls": float(cfg["tau"]),
            "xi_cls": 1.0,
            "beta_cls": 1.0,
        }
        for name, value in base_values.items():
            centre = math.log(value)
            shape = (self.steps,) if name in ("xi", "dt", "delta", "beta", "g") else (
                (CLASS_COUNT,) if name.endswith("_cls") else ()
            )
            self.register_buffer(
                f"base_{name}", torch.tensor(value, dtype=dtype), persistent=True
            )
            self.register_buffer(
                f"log_centre_{name}", torch.tensor(centre, dtype=dtype), persistent=True
            )
            self.register_parameter(
                f"log_{name}", nn.Parameter(torch.full(shape, centre, dtype=dtype))
            )
        self.register_parameter(
            "pair_gamma",
            nn.Parameter(torch.tensor(float(cfg["pair_gamma"]), dtype=dtype)),
        )
        if h_info is not None:
            indices = torch.as_tensor(np.asarray(h_info), dtype=torch.long)
            if indices.ndim != 2 or indices.shape[1] > 6:
                raise ValueError(f"H info array must be (m, <=6), got {tuple(indices.shape)}")
            self.register_buffer("h_info", indices.contiguous(), persistent=False)
        else:
            self.h_info = None

    def _effective(self, name: str) -> torch.Tensor:
        base = getattr(self, f"base_{name}")
        centre = getattr(self, f"log_centre_{name}")
        log_value = getattr(self, f"log_{name}")
        return base * torch.exp(log_value - centre)

    def effective_values(self) -> dict[str, np.ndarray | float]:
        """Return detached effective parameters in v19 manifest units."""
        with torch.no_grad():
            values: dict[str, np.ndarray | float] = {}
            for name in ("xi", "dt", "delta", "beta", "g", "tau_cls", "xi_cls", "beta_cls"):
                values[name] = self._effective(name).detach().cpu().numpy()
            values["clip"] = float(self._effective("clip").detach().cpu())
            values["pair_gamma"] = float(self.pair_gamma.detach().cpu())
            values["steps"] = int(self.steps)
            values["k"] = int(self.k)
            values["tau"] = values["tau_cls"]
            return values

    def log_values(self) -> dict[str, np.ndarray | float]:
        """Return raw learnable log parameters for checkpointing."""
        with torch.no_grad():
            values: dict[str, np.ndarray | float] = {}
            for name in ("xi", "dt", "delta", "beta", "g", "clip", "tau_cls", "xi_cls", "beta_cls"):
                values[f"log_{name}"] = getattr(self, f"log_{name}").detach().cpu().numpy()
            values["pair_gamma"] = float(self.pair_gamma.detach().cpu())
            return values

    @torch.no_grad()
    def clamp_to_base(self, radius: float = LOG_RADIUS) -> None:
        """Keep every log tap within ``log(2)`` of its v19 centre."""
        radius = float(radius)
        for name in ("xi", "dt", "delta", "beta", "g", "clip", "tau_cls", "xi_cls", "beta_cls"):
            parameter = getattr(self, f"log_{name}")
            centre = getattr(self, f"log_centre_{name}")
            parameter.clamp_(centre - radius, centre + radius)
        # pair_gamma is linear and starts at zero; keep it in a physical range.
        self.pair_gamma.clamp_(-0.5, 0.5)

    @staticmethod
    def _pair_tables(
        pair_tables: Sequence[np.ndarray | torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(pair_tables) != 3:
            raise ValueError("pair_tables must be an (a, b, d) triple")
        tables = tuple(
            torch.as_tensor(table, dtype=dtype, device=device).contiguous()
            for table in pair_tables
        )
        if not (tables[0].shape == tables[1].shape == tables[2].shape):
            raise ValueError("pair tables must have identical shapes")
        if tables[0].ndim != 2:
            raise ValueError("pair tables must be 2-D (frames, K/2)")
        return tables  # type: ignore[return-value]

    @staticmethod
    def _exclusive_products(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Explicit degree loop matches the scalar reference's multiplication
        # order exactly; torch.cumprod differs by one ULP on some products.
        degree = int(values.shape[2])
        ones = torch.ones(
            (*values.shape[:2], 1), dtype=values.dtype, device=values.device
        )
        prefix_parts = [ones]
        for index in range(degree):
            prefix_parts.append(prefix_parts[-1] * values[:, :, index:index + 1])
        suffix_parts = [torch.ones_like(ones) for _ in range(degree + 1)]
        for index in range(degree - 1, -1, -1):
            suffix_parts[index] = suffix_parts[index + 1] * values[:, :, index:index + 1]
        return torch.cat(prefix_parts[:degree], dim=2), torch.cat(suffix_parts[1:], dim=2)

    @staticmethod
    def _onsager_edge(values: torch.Tensor) -> torch.Tensor:
        q = values * values
        u = 1.0 - q
        batch, rows, degree = values.shape
        ones = torch.ones((batch, rows), dtype=values.dtype, device=values.device)
        zeros = torch.zeros_like(ones)
        pp = [ones]
        qp = [zeros]
        for index in range(degree):
            pp.append(pp[-1] * q[:, :, index])
            qp.append(qp[-1] * q[:, :, index] + pp[index] * u[:, :, index])
        ps: list[torch.Tensor] = [zeros] * (degree + 1)
        qs: list[torch.Tensor] = [zeros] * (degree + 1)
        ps[degree] = ones
        for index in range(degree - 1, -1, -1):
            ps[index] = ps[index + 1] * q[:, :, index]
            qs[index] = qs[index + 1] * q[:, :, index] + ps[index + 1] * u[:, :, index]
        return torch.stack(
            [qp[index] * ps[index + 1] + pp[index] * qs[index + 1] for index in range(degree)],
            dim=2,
        )

    def forward(
        self,
        L: torch.Tensor | np.ndarray,
        H: torch.Tensor | np.ndarray | None = None,
        pair_tables: Sequence[np.ndarray | torch.Tensor] | None = None,
        return_hard: bool = False,
        return_tail: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the unrolled dynamics on one minibatch.

        Returns final information spins ``x``; with ``return_hard=True`` also
        the full N-bit decisions; with ``return_tail=True`` also a stack of the
        final five ``x`` snapshots used by the U2 loss.
        """
        rates = torch.as_tensor(L, dtype=self.dtype, device=L.device if torch.is_tensor(L) else None)
        if rates.ndim != 2:
            raise ValueError(f"L must be 2-D (frames, N), got {tuple(rates.shape)}")
        batch, n_bits = rates.shape
        if H is None:
            H = self.h_info
        if H is None:
            raise ValueError("H info indices are required when the module has no cached topology")
        indices = torch.as_tensor(np.asarray(H), dtype=torch.long, device=rates.device)
        if indices.ndim != 2 or indices.shape[1] > 6:
            raise ValueError(f"H info array must be (m, <=6), got {tuple(indices.shape)}")
        rows, degree = indices.shape
        k = n_bits - rows
        if k != self.k:
            raise ValueError(f"H implies K={k}, module was built for K={self.k}")
        if pair_tables is None:
            raise ValueError("pair_tables (a, b, d) are required")
        a_table, b_table, d_table = self._pair_tables(pair_tables, rates.device, self.dtype)
        if a_table.shape[0] < batch or a_table.shape[1] < k // 2:
            raise ValueError(
                f"pair tables have shape {tuple(a_table.shape)}, expected at least {(batch, k // 2)}"
            )
        a_table = a_table[:batch, : k // 2]
        b_table = b_table[:batch, : k // 2]
        d_table = d_table[:batch, : k // 2]

        col_index = indices.reshape(-1)
        cls_index = torch.arange(k, device=rates.device) & 1
        partner_index = torch.arange(k, device=rates.device) ^ 1

        channel_linear = torch.empty((batch, k), dtype=self.dtype, device=rates.device)
        channel_linear[:, 0::2] = 2.0 * a_table
        channel_linear[:, 1::2] = 2.0 * b_table
        pair_d = torch.empty((batch, k), dtype=self.dtype, device=rates.device)
        pair_d[:, 0::2] = 2.0 * d_table
        pair_d[:, 1::2] = 2.0 * d_table

        tau_class = self._effective("tau_cls")[cls_index]
        xi_class = self._effective("xi_cls")[cls_index]
        beta_class = self._effective("beta_cls")[cls_index]
        beta_by_col = beta_class[indices]  # (m, degree)
        xi_values = self._effective("xi")
        dt_values = self._effective("dt")
        delta_values = self._effective("delta")
        beta_values = self._effective("beta")
        g_values = self._effective("g")
        clip = self._effective("clip")

        x = _exact_tanh(rates[:, :k] / tau_class[None, :])
        y = torch.zeros_like(x)
        tail: list[torch.Tensor] = []
        for step in range(self.steps):
            soft = torch.clamp(x, -1.0, 1.0)
            soft = torch.where(
                torch.abs(soft) < EPS,
                torch.where(soft >= 0.0, torch.full_like(soft, EPS), torch.full_like(soft, -EPS)),
                soft,
            )
            partner = soft[:, partner_index]
            field = channel_linear + pair_d * partner
            gamma = self.pair_gamma
            if bool(torch.any(gamma != 0.0)):
                field = field - gamma * (pair_d * pair_d) * (1.0 - partner * partner) * soft

            gathered = soft[:, indices]  # (B, m, degree)
            prefix, suffix = self._exclusive_products(gathered)
            weights = (
                g_values[step] * clip * _exact_tanh(rates[:, k:k + rows] / clip)
            )
            weighted_edges = weights[:, :, None] * (prefix * suffix)
            weighted = torch.zeros((batch, k), dtype=self.dtype, device=rates.device)
            weighted.index_add_(1, col_index, weighted_edges.reshape(batch, -1))

            force = field + weighted
            beta_step = beta_values[step]
            if bool(torch.any(beta_step * beta_class != 0.0)):
                edge = self._onsager_edge(gathered)
                reaction_edges = (
                    beta_step * weights[:, :, None] * weights[:, :, None]
                    * gathered * edge * beta_by_col[None, :, :]
                )
                reaction = torch.zeros((batch, k), dtype=self.dtype, device=rates.device)
                reaction.index_add_(1, col_index, reaction_edges.reshape(batch, -1))
                force = force - reaction

            schedule = step / (self.steps - 1) if self.steps > 1 else 0.0
            pump = -(delta_values[step] - schedule) * x
            xi_step = xi_values[step] * xi_class[None, :]
            y_new = y + dt_values[step] * (pump + xi_step * force)
            x_new = x + dt_values[step] * y_new
            clipped = torch.abs(x_new) > 1.0
            sign = torch.where(x_new >= 0.0, torch.ones_like(x_new), -torch.ones_like(x_new))
            if self.soft_wall > 0.0:
                # Training-only smooth clamp/reset.  The exact decode_exact path
                # keeps the hard wall and is still the acceptance decoder.
                gate = torch.sigmoid((torch.abs(x_new) - 1.0) / self.soft_wall)
                x = (1.0 - gate) * x_new + gate * sign
                y = y_new * (1.0 - gate)
            else:
                # True clamp derivative: identity while unsaturated, zero on a wall.
                # Straight-through would describe an unclamped bSB system, not this decoder.
                x = torch.where(clipped, sign, x_new)
                # A reset velocity contributes no gradient to earlier steps.
                y = y_new.masked_fill(clipped, 0.0)
            if step >= self.tail_start:
                tail.append(x)

        if not (return_hard or return_tail):
            return x
        info_bits = (x < 0.0).to(torch.int8)
        hard = torch.empty((batch, n_bits), dtype=torch.int8, device=rates.device)
        hard[:, :k] = info_bits
        hard[:, k:] = torch.remainder(info_bits[:, indices].sum(dim=2), 2).to(torch.int8)
        if return_tail:
            return x, hard, torch.stack(tail, dim=0)
        return x, hard


def decode_exact(
    llr: np.ndarray,
    h_info: np.ndarray,
    k: int,
    pair_tables: Sequence[np.ndarray],
    params: dict[str, Any],
    steps: int = STEPS,
) -> np.ndarray:
    """Decode with numpy using exactly the learned unfolded dynamics.

    ``params`` is the dictionary returned by :meth:`KSpinUnfolded.effective_values`
    (or an equivalent v19 configuration).  The result is the full N-bit hard
    codeword, shape ``(frames, N)``.
    """
    rates = np.asarray(llr, dtype=np.float64)
    if rates.ndim != 2:
        raise ValueError(f"llr must be 2-D (frames, N), got {rates.shape}")
    indices = np.asarray(h_info, dtype=np.int64)
    if indices.ndim != 2 or indices.shape[1] > 6:
        raise ValueError(f"H info array must be (m, <=6), got {indices.shape}")
    batch, n_bits = rates.shape
    rows, degree = indices.shape
    if n_bits - rows != int(k):
        raise ValueError(f"llr/H imply K={n_bits - rows}, expected {k}")
    if len(pair_tables) != 3:
        raise ValueError("pair_tables must be an (a, b, d) triple")
    a_table = np.asarray(pair_tables[0], dtype=np.float64)[:batch, : int(k) // 2]
    b_table = np.asarray(pair_tables[1], dtype=np.float64)[:batch, : int(k) // 2]
    d_table = np.asarray(pair_tables[2], dtype=np.float64)[:batch, : int(k) // 2]

    def schedule(name: str, fallback: float, length: int) -> np.ndarray:
        array = np.asarray(params.get(name, fallback), dtype=np.float64)
        if array.ndim == 0:
            return np.full(length, float(array), dtype=np.float64)
        if array.shape != (length,):
            raise ValueError(f"{name} must be scalar or length {length}, got {array.shape}")
        return array

    def class_values(name: str, fallback: float) -> np.ndarray:
        array = np.asarray(params.get(name, fallback), dtype=np.float64)
        if array.ndim == 0:
            return np.full(CLASS_COUNT, float(array), dtype=np.float64)
        if array.shape != (CLASS_COUNT,):
            raise ValueError(f"{name} must be scalar or length {CLASS_COUNT}, got {array.shape}")
        return array

    xi = schedule("xi", 1.0, steps)
    dt = schedule("dt", 0.2, steps)
    delta = schedule("delta", 2.0, steps)
    beta = schedule("beta", 0.0, steps)
    g = schedule("g", 1.0, steps)
    clip = float(params.get("clip", 1.0e30))
    if clip <= 0.0 or not math.isfinite(clip):
        raise ValueError(f"clip must be positive and finite, got {clip}")
    tau_fallback = np.asarray(params.get("tau", 2.976), dtype=np.float64).reshape(-1)[0]
    tau_cls = class_values("tau_cls", float(tau_fallback))
    xi_cls = class_values("xi_cls", 1.0)
    beta_cls = class_values("beta_cls", 1.0)
    gamma = float(params.get("pair_gamma", 0.0))

    cls_index = np.arange(int(k), dtype=np.int64) & 1
    tau_i = tau_cls[cls_index]
    xi_class = xi_cls[cls_index]
    beta_class = beta_cls[cls_index]
    beta_by_col = beta_class[indices]

    channel_linear = np.empty((batch, int(k)), dtype=np.float64)
    channel_linear[:, 0::2] = 2.0 * a_table
    channel_linear[:, 1::2] = 2.0 * b_table
    pair_d = np.empty((batch, int(k)), dtype=np.float64)
    pair_d[:, 0::2] = 2.0 * d_table
    pair_d[:, 1::2] = 2.0 * d_table
    partner_index = np.arange(int(k), dtype=np.intp) ^ 1

    scatter = sp.csr_matrix(
        (
            np.ones(rows * degree, dtype=np.float64),
            (np.arange(rows * degree), indices.reshape(-1)),
        ),
        shape=(rows * degree, int(k)),
    )
    ones = np.ones((batch, rows, 1), dtype=np.float64)
    x = np.tanh(rates[:, : int(k)] / tau_i[None, :]).astype(np.float64, copy=True)
    y = np.zeros_like(x)
    for step in range(int(steps)):
        soft = np.clip(x, -1.0, 1.0)
        soft = np.where(np.abs(soft) < EPS, np.where(soft >= 0.0, EPS, -EPS), soft)
        partner = soft[:, partner_index]
        field = channel_linear + pair_d * partner
        if gamma != 0.0:
            field = field - gamma * (pair_d * pair_d) * (1.0 - partner * partner) * soft

        gathered = soft[:, indices]
        prefix = np.concatenate((ones, np.cumprod(gathered, axis=2)), axis=2)
        reversed_cumprod = np.cumprod(gathered[:, :, ::-1], axis=2)[:, :, ::-1]
        suffix = np.concatenate((reversed_cumprod, ones), axis=2)
        weights = g[step] * clip * np.tanh(rates[:, k:k + rows] / clip)
        weighted_edges = weights[:, :, None] * prefix[:, :, :degree] * suffix[:, :, 1:]
        weighted = weighted_edges.reshape(batch, -1) @ scatter

        force = field + weighted
        beta_step = beta[step]
        if np.any(beta_step * beta_class != 0.0):
            q = gathered * gathered
            u = 1.0 - q
            pp = np.ones((batch, rows, degree + 1), dtype=np.float64)
            qp = np.zeros((batch, rows, degree + 1), dtype=np.float64)
            ps = np.ones((batch, rows, degree + 1), dtype=np.float64)
            qs = np.zeros((batch, rows, degree + 1), dtype=np.float64)
            for index in range(degree):
                pp[:, :, index + 1] = pp[:, :, index] * q[:, :, index]
                qp[:, :, index + 1] = (
                    qp[:, :, index] * q[:, :, index] + pp[:, :, index] * u[:, :, index]
                )
            for index in range(degree - 1, -1, -1):
                ps[:, :, index] = ps[:, :, index + 1] * q[:, :, index]
                qs[:, :, index] = (
                    qs[:, :, index + 1] * q[:, :, index] + ps[:, :, index + 1] * u[:, :, index]
                )
            edge = (
                qp[:, :, :degree] * ps[:, :, 1:] + pp[:, :, :degree] * qs[:, :, 1:]
            )
            reaction_edges = (
                (beta_step * beta_by_col)[None, :, :]
                * (weights * weights)[:, :, None]
                * gathered
                * edge
            )
            force = force - reaction_edges.reshape(batch, -1) @ scatter

        schedule_value = step / (steps - 1) if steps > 1 else 0.0
        pump = -(delta[step] - schedule_value) * x
        y_new = y + dt[step] * (pump + (xi[step] * xi_class)[None, :] * force)
        x_new = x + dt[step] * y_new
        clipped = np.abs(x_new) > 1.0
        if np.any(clipped):
            x_new[clipped] = np.where(x_new[clipped] >= 0.0, 1.0, -1.0)
            y_new[clipped] = 0.0
        x = x_new
        y = y_new

    info_bits = (x < 0.0).astype(np.int8)
    hard = np.empty((batch, n_bits), dtype=np.int8)
    hard[:, : int(k)] = info_bits
    hard[:, int(k):] = np.bitwise_xor.reduce(info_bits[:, indices], axis=2)
    return hard


__all__ = [
    "CLASS_COUNT",
    "EPS",
    "LOG_RADIUS",
    "STEPS",
    "V19_MANIFEST",
    "KSpinUnfolded",
    "decode_exact",
    "load_v19_params",
]
