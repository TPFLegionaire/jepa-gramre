"""Unit tests for Domain 9 & Domain 10 high-dimension ViT spectral and Riccati invariants."""

from __future__ import annotations

import torch

from jepa_gramreg import (
    BalancedGramReg,
    compute_controllability_gramian,
    compute_gramian_spectrum_fast,
    ledoit_wolf_covariance,
    safe_symmetric_eigh,
    solve_discrete_lqr_guarded,
)


def test_vit_high_dim_rank_deficient_backward_no_nan() -> None:
    """Why: At ViT scale (D=512 > m*H=64) and small batch (B=32 < D=512), raw eigh backward
    divides by (lambda_j - lambda_i) = 0 across 448 repeated zero eigenvalues while sample
    covariance has rank <= 31. BalancedGramReg must produce finite gradients across fp32,
    bf16, differentiable_gramian=True, and CPU/MPS fallback modes.
    """
    torch.manual_seed(7)
    batch_size, dim, act_dim, horizon = 32, 512, 4, 16

    for dtype in (torch.float32, torch.bfloat16):
        for diff_gram in (False, True):
            z_t = (torch.randn(batch_size, dim, dtype=dtype) * 0.5).requires_grad_(True)
            a_t = torch.randn(batch_size, act_dim, dtype=dtype)
            # Plant dynamics act only on first 8 coordinates; remaining 504 are distractors/nullspace
            z_next_base = z_t.detach().clone()
            z_next_base[:, :4] = 1.15 * z_t.detach()[:, :4] + 0.4 * a_t
            z_next_base[:, 4:8] = 0.92 * z_t.detach()[:, 4:8] + 0.2 * a_t

            reg = BalancedGramReg(
                horizon=horizon,
                differentiable_gramian=diff_gram,
                force_cpu_eigh=True,  # exercises Apple MPS CPU float64 fallback path
            )
            loss, diag = reg(z_t, a_t, z_next_base, return_diagnostics=True)
            assert loss.dtype == dtype
            assert torch.isfinite(loss), f"Non-finite loss for dtype={dtype}, diff_gram={diff_gram}"
            loss.backward()
            assert z_t.grad is not None
            assert torch.all(torch.isfinite(z_t.grad)), "NaN/Inf gradient in rank-deficient ViT backward!"
            assert float(torch.linalg.norm(z_t.grad.float()).item()) > 0.0
            assert 1 <= diag.controllable_rank <= act_dim * horizon
            assert diag.shrinkage_delta >= 0.05  # rank-deficiency floor active when B <= D


def test_ledoit_wolf_covariance_strictly_psd_when_batch_smaller_than_dim() -> None:
    """Why: Sample covariance at B=16, D=256 has 241 zero eigenvalues; shrinkage must guarantee PSD > 0."""
    torch.manual_seed(11)
    z = torch.randn(16, 256)
    cov, delta = ledoit_wolf_covariance(z)
    eigvals = torch.linalg.eigvalsh(cov)
    assert delta >= 0.05
    assert float(eigvals.min().item()) > 1.0e-4


def test_safe_symmetric_eigh_gradcheck_and_degenerate_zero_block() -> None:
    """Why: Lorentzian-damped eigh must match exact analytical Frechet derivatives on well-separated
    spectra while remaining 0-NaN on exact repeated zero eigenvalues (where torch.linalg.eigh NaNs).
    """
    torch.manual_seed(19)
    q_orth, _ = torch.linalg.qr(torch.randn(5, 5, dtype=torch.float64))
    distinct_eigs = torch.tensor([0.4, 1.1, 2.3, 3.8, 5.5], dtype=torch.float64)
    base_mat = (q_orth @ torch.diag(distinct_eigs) @ q_orth.T).detach().requires_grad_(True)

    weights = torch.tensor([0.3, -0.5, 0.7, 1.2, -0.4], dtype=torch.float64)

    def fn_distinct(m: torch.Tensor) -> torch.Tensor:
        sym = 0.5 * (m + m.T)
        ev, u = safe_symmetric_eigh(sym, damping_eta=1.0e-12)
        recon = (u * (ev * weights).unsqueeze(0)) @ u.T
        return torch.sum(recon * recon)

    assert torch.autograd.gradcheck(fn_distinct, (base_mat,), eps=1.0e-6, atol=1.0e-4, rtol=1.0e-3)

    # Now verify exact repeated zero eigenvalues (32 zeros + 2 positive modes)
    q34, _ = torch.linalg.qr(torch.randn(34, 34, dtype=torch.float64))
    deg_eigs = torch.cat([torch.zeros(32, dtype=torch.float64), torch.tensor([1.5, 4.0], dtype=torch.float64)])
    deg_mat = (q34 @ torch.diag(deg_eigs) @ q34.T).detach().requires_grad_(True)
    ev_deg, u_deg = safe_symmetric_eigh(deg_mat)
    # Differentiate directly through individual eigenvectors including the degenerate nullspace
    probe_vec = torch.randn(34, 34, dtype=torch.float64)
    loss_deg = torch.sum(u_deg * probe_vec) + torch.sum(ev_deg)
    loss_deg.backward()
    assert deg_mat.grad is not None
    assert torch.all(torch.isfinite(deg_mat.grad)), "Degenerate zero-block produced NaN gradient!"


def test_low_rank_svd_matches_dense_gramian_spectrum() -> None:
    """Why: O(D * r^2) thin SVD on C_H must match dense O(D^3) W_H = C_H C_H^T spectrum and projector."""
    torch.manual_seed(23)
    dim, act_dim, horizon = 128, 3, 5  # r = 15 << 128
    a_mat = torch.randn(dim, dim, dtype=torch.float64) * 0.08
    b_mat = torch.randn(dim, act_dim, dtype=torch.float64) * 0.3

    _, gramian_dense = compute_controllability_gramian(a_mat, b_mat, horizon=horizon)
    dense_evals, dense_evecs = torch.linalg.eigh(gramian_dense)
    fast_evals, fast_u = compute_gramian_spectrum_fast(a_mat, b_mat, horizon=horizon)

    r = act_dim * horizon
    assert torch.allclose(fast_evals, dense_evals[-r:], atol=1.0e-10, rtol=1.0e-8)

    # Reconstruct W_H from low-rank basis: U_r diag(lambda_r) U_r^T == W_H
    gramian_recon = (fast_u * fast_evals.unsqueeze(0)) @ fast_u.T
    assert torch.allclose(gramian_recon, gramian_dense, atol=1.0e-10, rtol=1.0e-8)


def test_guarded_riccati_flags_unstabilizable_and_solves_stabilizable_unstable_plant() -> None:
    """Why: An unstabilizable unstable mode (|lambda|=1.35, b=0) diverges as 1.35^(2*k) in unguarded
    45-step DARE loops. Guarded solver must return converged=False on unstabilizable systems and
    converged=True with closed-loop spectral radius < 1 on controllable unstable plants.
    """
    # 1. Unstabilizable plant: mode 0 has eigenvalue 1.35 with zero control authority
    a_bad = torch.diag(torch.tensor([1.35, 0.85], dtype=torch.float64))
    b_bad = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    res_bad = solve_discrete_lqr_guarded(a_bad, b_bad, max_iters=60, tol=1.0e-4)
    assert not res_bad.converged
    assert res_bad.rel_residual > 1.0e-4

    # 2. Controllable unstable plant: coupled inverted-pendulum linearization (lambda_u ~ 1.18)
    a_ok = torch.tensor([[1.0, 0.05], [3.6, 1.0]], dtype=torch.float64)
    b_ok = torch.tensor([[0.0], [0.25]], dtype=torch.float64)
    res_ok = solve_discrete_lqr_guarded(a_ok, b_ok, q_weight=1.0, r_weight=0.08, max_iters=120, tol=1.0e-5)
    assert res_ok.converged
    assert res_ok.rel_residual <= 1.0e-5
    acl = a_ok - b_ok @ res_ok.gain_k
    max_eig = float(torch.abs(torch.linalg.eigvals(acl)).max().item())
    assert max_eig < 1.0, f"Expected closed-loop Hurwitz/Schur stability (<1.0), got {max_eig}"
