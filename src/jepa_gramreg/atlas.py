"""Atlas-GramReg: Multi-chart Controllability-Gramian regularization on closed manifolds (S^1 / SO(3)).

Overcomes the closed-loop zero-integral tangent cancellation (Theorem 6 in `lean/AtlasProof.lean`):
on any smooth single-valued embedding `h: S^1 -> R^D` of a full 360-degree rotary joint, global
single-matrix ridge regression averages `+B_z(0 deg)` against `-B_z(180 deg)` toward zero.
`AtlasGramReg` partitions the batch into `M` overlapping local coordinate charts via farthest-point
seeding and applies `balanced_gramreg_loss` inside each local chart while enforcing global
anti-collapse variance across the full manifold.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from jepa_gramreg.gramreg import balanced_gramreg_loss
from jepa_gramreg.numerics import (
    effective_rank,
    estimate_linear_dynamics_ridge,
    no_tf32_float64_context,
    solve_discrete_lqr_guarded,
)


@dataclass(frozen=True)
class AtlasDiagnostics:
    """Telemetry returned by AtlasGramReg across all active local coordinate charts."""

    loss_total: float
    loss_chart_gramreg: float
    loss_global_spread: float
    active_charts: int
    mean_chart_r2: float
    min_chart_r2: float
    mean_chart_condition_number: float
    global_effective_rank: float


def farthest_point_chart_indices(
    coords: Tensor,
    num_charts: int,
    chart_size: int,
) -> list[Tensor]:
    """Select `num_charts` well-spread chart centers via deterministic farthest-point seeding."""
    n_samples = coords.shape[0]
    if n_samples <= chart_size or num_charts <= 1:
        return [torch.arange(n_samples, device=coords.device)]

    with torch.no_grad():
        c64 = coords.detach().to(dtype=torch.float64)
        centroid = c64.mean(dim=0, keepdim=True)
        d0 = torch.sum((c64 - centroid) ** 2, dim=-1)
        first = int(torch.argmax(d0).item())
        centers = [first]
        min_dists = torch.sum((c64 - c64[first : first + 1]) ** 2, dim=-1)

        for _ in range(1, min(num_charts, n_samples)):
            nxt = int(torch.argmax(min_dists).item())
            centers.append(nxt)
            d_new = torch.sum((c64 - c64[nxt : nxt + 1]) ** 2, dim=-1)
            min_dists = torch.minimum(min_dists, d_new)

        k_nn = min(max(chart_size, 4), n_samples)
        chart_indices: list[Tensor] = []
        for c_idx in centers:
            d_c = torch.sum((c64 - c64[c_idx : c_idx + 1]) ** 2, dim=-1)
            knn = torch.topk(d_c, k=k_nn, largest=False).indices
            chart_indices.append(knn)
    return chart_indices


class AtlasGramReg(nn.Module):
    """Multi-chart Controllability-Gramian regularizer for 360-degree nonlinear rotary manifolds."""

    def __init__(
        self,
        *,
        num_charts: int = 6,
        chart_size: int | None = None,
        chart_coord_dim: int | None = None,
        horizon: int = 6,
        temper_alpha: float = 0.25,
        nullspace_weight: float = 0.45,
        global_spread_weight: float = 0.15,
        ridge: float = 1.0e-3,
        force_cpu_eigh: bool = False,
    ) -> None:
        super().__init__()
        if num_charts < 1:
            raise ValueError("num_charts must be >= 1.")
        self.num_charts = num_charts
        self.chart_size = chart_size
        self.chart_coord_dim = chart_coord_dim
        self.horizon = horizon
        self.temper_alpha = temper_alpha
        self.nullspace_weight = nullspace_weight
        self.global_spread_weight = float(global_spread_weight)
        self.ridge = ridge
        self.force_cpu_eigh = force_cpu_eigh
        self.last_diagnostics: AtlasDiagnostics | None = None

    def forward(
        self,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        *,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, AtlasDiagnostics]:
        n_samples, dim = z_t.shape
        coord_dim = self.chart_coord_dim if self.chart_coord_dim is not None else dim
        coord_dim = max(1, min(coord_dim, dim))
        k_size = (
            self.chart_size
            if self.chart_size is not None
            else max(24, min(n_samples, int(round(1.5 * n_samples / max(self.num_charts, 1)))))
        )

        charts = farthest_point_chart_indices(z_t[:, :coord_dim], self.num_charts, k_size)

        chart_losses: list[Tensor] = []
        r2_list: list[float] = []
        cond_list: list[float] = []

        for idx_c in charts:
            l_c, diag_c = balanced_gramreg_loss(
                z_t[idx_c],
                a_t[idx_c],
                z_next[idx_c],
                horizon=self.horizon,
                temper_alpha=self.temper_alpha,
                nullspace_weight=self.nullspace_weight,
                ridge=self.ridge,
                force_cpu_eigh=self.force_cpu_eigh,
            )
            chart_losses.append(l_c)
            r2_list.append(diag_c.dynamics_r2)
            if diag_c.gramian_condition_number < 1.0e12:
                cond_list.append(diag_c.gramian_condition_number)

        loss_charts = torch.stack(chart_losses).mean()

        # Global pairwise repulsion on chart-coordinate centroids prevents top/bottom S^1 hemisphere
        # folding (`sin(pi - theta) == sin(theta)`) without imposing isotropic whitening on velocities.
        if len(charts) >= 2 and self.global_spread_weight > 0.0:
            z_f32 = z_t[:, :coord_dim].to(dtype=torch.float32)
            means = torch.stack([z_f32[idx_c].mean(dim=0) for idx_c in charts], dim=0)
            pdist_sq = torch.cdist(means, means).pow(2)
            eye_mask = ~torch.eye(means.shape[0], dtype=torch.bool, device=z_t.device)
            spread_pen = torch.exp(-1.5 * pdist_sq[eye_mask]).mean().to(dtype=loss_charts.dtype)
        else:
            spread_pen = torch.zeros_like(loss_charts)

        total = loss_charts + self.global_spread_weight * spread_pen
        diag = AtlasDiagnostics(
            loss_total=float(total.detach().item()),
            loss_chart_gramreg=float(loss_charts.detach().item()),
            loss_global_spread=float(spread_pen.detach().item()),
            active_charts=len(charts),
            mean_chart_r2=sum(r2_list) / max(len(r2_list), 1),
            min_chart_r2=min(r2_list) if r2_list else 0.0,
            mean_chart_condition_number=(sum(cond_list) / len(cond_list)) if cond_list else float("inf"),
            global_effective_rank=effective_rank(z_t),
        )
        self.last_diagnostics = diag
        if return_diagnostics:
            return total, diag
        return total


def fit_affine_dynamics_ridge(
    z_t: Tensor,
    a_t: Tensor,
    z_next: Tensor,
    *,
    ridge: float = 1.0e-3,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fit local affine transition `z_{t+1} = A_c z_t + B_c a_t + d_c` in float64.

    Crucial at non-equilibrium manifold postures (such as 90-deg horizontal gravity load),
    where `d_c` captures non-zero drift at `a_t = 0` so steady-state feedforward torque
    `u_ff = argmin ||B_c u - ((I - A_c) z_wp - d_c)||_2` cancels gravity cleanly.
    """
    dim = z_t.shape[1]
    act_dim = a_t.shape[1]
    n_b = z_t.shape[0]
    with no_tf32_float64_context():
        z0 = z_t.to(dtype=torch.float64)
        z1 = z_next.to(dtype=torch.float64)
        u0 = a_t.to(dtype=torch.float64)
        ones = torch.ones((n_b, 1), device=z0.device, dtype=torch.float64)
        design = torch.cat([z0, u0, ones], dim=-1)
        reg = torch.eye(dim + act_dim + 1, device=z0.device, dtype=torch.float64) * float(ridge)
        reg[-1, -1] = 1.0e-8
        weights = torch.linalg.solve((design.T @ design) / float(max(n_b, 1)) + reg, (design.T @ z1) / float(max(n_b, 1)))
        a_c = weights[:dim, :].T.contiguous()
        b_c = weights[dim : dim + act_dim, :].T.contiguous()
        d_c = weights[dim + act_dim, :].contiguous()
    return a_c, b_c, d_c


class LocalChartLQRAtlas:
    """Unsupervised multi-chart linear dynamics and guarded LQR lookup table across a manifold."""

    def __init__(
        self,
        *,
        num_charts: int = 8,
        chart_coord_dim: int | None = None,
        ridge: float = 1.0e-3,
        q_weight: float = 1.4,
        r_weight: float = 0.14,
    ) -> None:
        self.num_charts = num_charts
        self.chart_coord_dim = chart_coord_dim
        self.ridge = ridge
        self.q_weight = q_weight
        self.r_weight = r_weight
        self.centers: Tensor | None = None
        self.a_charts: list[Tensor] = []
        self.b_charts: list[Tensor] = []
        self.k_charts: list[Tensor] = []

    @torch.no_grad()
    def fit(self, z_t: Tensor, a_t: Tensor, z_next: Tensor) -> dict[str, float]:
        n_samples, dim = z_t.shape
        c_dim = self.chart_coord_dim if self.chart_coord_dim is not None else dim
        c_dim = max(1, min(c_dim, dim))
        k_size = max(48, min(n_samples, int(round(1.8 * n_samples / max(self.num_charts, 1)))))

        charts = farthest_point_chart_indices(z_t[:, :c_dim], self.num_charts, k_size)
        centers_list: list[Tensor] = []
        r2s: list[float] = []
        conv_count = 0

        self.a_charts = []
        self.b_charts = []
        self.k_charts = []

        with no_tf32_float64_context():
            for idx_c in charts:
                centers_list.append(z_t[idx_c, :c_dim].mean(dim=0))
                a_c, b_c, r2_c = estimate_linear_dynamics_ridge(
                    z_t[idx_c], a_t[idx_c], z_next[idx_c], ridge=self.ridge
                )
                ric = solve_discrete_lqr_guarded(
                    a_c, b_c, q_weight=self.q_weight, r_weight=self.r_weight
                )
                if ric.converged:
                    conv_count += 1
                r2s.append(r2_c)
                self.a_charts.append(a_c.to(dtype=torch.float32))
                self.b_charts.append(b_c.to(dtype=torch.float32))
                self.k_charts.append(ric.gain_k.to(dtype=torch.float32))

        self.centers = torch.stack(centers_list, dim=0).to(dtype=torch.float32)
        return {
            "num_charts": float(len(charts)),
            "mean_chart_r2": sum(r2s) / max(len(r2s), 1),
            "converged_charts": float(conv_count),
        }

    @torch.no_grad()
    def nearest_chart(self, z_query: Tensor) -> Tensor:
        if self.centers is None:
            raise RuntimeError("Call fit(...) before nearest_chart(...).")
        c_dim = self.centers.shape[1]
        dists = torch.cdist(z_query[:, :c_dim].float(), self.centers.to(z_query.device))
        return torch.argmin(dists, dim=-1)
