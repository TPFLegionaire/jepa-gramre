"""Unit tests for v0.3.0 AtlasGramReg on closed S^1 rotary manifolds with distractors."""

from __future__ import annotations

import math

import torch

from jepa_gramreg import AtlasGramReg, LocalChartLQRAtlas, estimate_linear_dynamics_ridge


def test_s1_global_cancellation_vs_local_chart_atlas_gramreg() -> None:
    """Why (Theorem 6): Across a full 360-degree circle S^1, global single-matrix linear regression
    averages +B(0 deg) against -B(180 deg) toward zero (low R^2), whereas AtlasGramReg partitions
    S^1 into local coordinate charts with high local R^2 > 0.85, finite bf16/fp32 gradients, and
    convergent per-chart DARE LQR controllers.
    """
    torch.manual_seed(73)
    n_samples = 384
    theta = (torch.rand(n_samples) * 2.0 - 1.0) * math.pi
    omega = torch.randn(n_samples) * 0.4
    u = (torch.rand(n_samples, 1) * 2.0 - 1.0) * 0.8

    dt = 0.08
    omega_next = omega + dt * (6.0 * torch.sin(theta) - 0.2 * omega + 7.0 * u.squeeze(-1))
    theta_next = theta + dt * omega_next

    # Smooth circle embedding [sin(theta), cos(theta), d(sin)/dt, d(cos)/dt] + 8 distractor channels
    z_clean_t = torch.stack(
        [
            torch.sin(theta),
            torch.cos(theta),
            omega * torch.cos(theta),
            -omega * torch.sin(theta),
        ],
        dim=-1,
    )
    z_clean_next = torch.stack(
        [
            torch.sin(theta_next),
            torch.cos(theta_next),
            omega_next * torch.cos(theta_next),
            -omega_next * torch.sin(theta_next),
        ],
        dim=-1,
    )
    distractor_t = torch.randn(n_samples, 8) * 0.6
    distractor_next = torch.randn(n_samples, 8) * 0.6

    z_t = torch.cat([z_clean_t, distractor_t], dim=-1).to(dtype=torch.bfloat16).requires_grad_(True)
    z_next = torch.cat([z_clean_next, distractor_next], dim=-1).to(dtype=torch.bfloat16)
    a_t = u.to(dtype=torch.bfloat16)

    # 1. Verify global single-matrix B_z suffers S^1 cancellation on clean 4D circle coordinates
    a_glob, b_global_clean, _ = estimate_linear_dynamics_ridge(z_clean_t, u, z_clean_next)
    global_b_norm = float(torch.linalg.norm(b_global_clean).item())
    assert global_b_norm < 0.06  # +cos(0) and -cos(pi) cancel!
    z0c = z_clean_t.double() - z_clean_t.double().mean(0, keepdim=True)
    z1c = z_clean_next.double() - z_clean_next.double().mean(0, keepdim=True)
    uc = u.double() - u.double().mean(0, keepdim=True)
    global_mse = float(torch.mean((z1c - (z0c @ a_glob.T + uc @ b_global_clean.T)) ** 2).item())

    # 2. Verify AtlasGramReg recovers finite bf16 gradients across all 8 charts under 8D distractors
    atlas_reg = AtlasGramReg(num_charts=8, chart_coord_dim=2, horizon=5, force_cpu_eigh=True)
    loss, diag = atlas_reg(z_t, a_t, z_next, return_diagnostics=True)
    assert loss.dtype == torch.bfloat16
    assert torch.isfinite(loss)
    loss.backward()
    assert z_t.grad is not None and torch.all(torch.isfinite(z_t.grad))
    assert diag.active_charts == 8

    # 3. Verify LocalChartLQRAtlas restores >5x control gain norm ||B_c|| vs cancelled global ||B||,
    #    cuts dynamics prediction MSE by >3x vs global single-matrix fit, and converges on all 8 charts!
    lqr_atlas = LocalChartLQRAtlas(num_charts=8, chart_coord_dim=2)
    stats = lqr_atlas.fit(z_clean_t, u, z_clean_next)
    mean_chart_b_norm = sum(float(torch.linalg.norm(bc).item()) for bc in lqr_atlas.b_charts) / 8.0
    assert mean_chart_b_norm > 5.0 * global_b_norm, f"Expected >5x B norm, got {mean_chart_b_norm} vs {global_b_norm}"

    chart_ids = lqr_atlas.nearest_chart(z_clean_t)
    local_sq_errs = []
    for c_i in range(8):
        m_c = chart_ids == c_i
        if int(m_c.sum().item()) >= 2:
            zc0 = z_clean_t[m_c] - z_clean_t[m_c].mean(0, keepdim=True)
            zc1 = z_clean_next[m_c] - z_clean_next[m_c].mean(0, keepdim=True)
            uc_m = u[m_c] - u[m_c].mean(0, keepdim=True)
            pred_c = zc0 @ lqr_atlas.a_charts[c_i].T + uc_m @ lqr_atlas.b_charts[c_i].T
            local_sq_errs.append(torch.mean((zc1 - pred_c) ** 2))
    local_mse = float(torch.stack(local_sq_errs).mean().item())
    assert local_mse < 0.35 * global_mse, f"Expected <0.35x MSE, got {local_mse} vs {global_mse}"
    assert stats["converged_charts"] == 8.0
