"""Hardened float64 spectral, covariance, and discrete Riccati numerics for high-dim JEPAs.

Addresses three failure modes common when scaling control-aware JEPA losses from
low-dimensional toy states (D=6) to ViT embeddings (D=256..1536):
  1. Degenerate zero-eigenvalue autograd explosions (`NaN`) in `torch.linalg.eigh`
     when `D > m * H` (plus `NotImplementedError` on Apple Silicon MPS).
  2. Sample-covariance rank deficiency when batch size `B < D` under bf16/fp16 training.
  3. Unguarded fixed-step Riccati (DARE) divergence on early unstabilizable `(A_z, B_z)`
     ridge estimates and 10-bit mantissa TF32 precision drift on Ampere/Hopper GPUs.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch
from torch import Tensor


@contextmanager
def no_tf32_float64_context() -> Iterator[None]:
    """Disable CUDA TF32 matmul flags within spectral and Riccati blocks."""
    has_cuda_backends = hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul")
    prev_matmul = torch.backends.cuda.matmul.allow_tf32 if has_cuda_backends else False
    prev_cudnn = (
        torch.backends.cudnn.allow_tf32
        if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32")
        else False
    )
    try:
        if has_cuda_backends:
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        if has_cuda_backends:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = prev_cudnn


class _SafeSymmetricEighFn(torch.autograd.Function):
    """Symmetric eigendecomposition with Lorentzian-damped backward and MPS CPU fallback."""

    @staticmethod
    def forward(ctx, matrix: Tensor, damping_eta: float, force_cpu_eigh: bool) -> tuple[Tensor, Tensor]:
        orig_device = matrix.device
        orig_dtype = matrix.dtype
        use_cpu = force_cpu_eigh or (orig_device.type == "mps")

        with no_tf32_float64_context():
            work = matrix.to(device="cpu" if use_cpu else orig_device, dtype=torch.float64)
            sym = 0.5 * (work + work.transpose(-1, -2))
            eigvals, eigvecs = torch.linalg.eigh(sym)

        ctx.damping_eta = float(damping_eta)
        ctx.orig_device = orig_device
        ctx.orig_dtype = orig_dtype
        ctx.save_for_backward(eigvals, eigvecs)

        out_dtype = orig_dtype if orig_dtype in (torch.float32, torch.float64) else torch.float32
        return (
            eigvals.to(device=orig_device, dtype=out_dtype),
            eigvecs.to(device=orig_device, dtype=out_dtype),
        )

    @staticmethod
    def backward(ctx, grad_eigvals: Tensor | None, grad_eigvecs: Tensor | None) -> tuple[Tensor, None, None]:
        eigvals, eigvecs = ctx.saved_tensors
        eta = ctx.damping_eta
        work_device = eigvals.device

        with no_tf32_float64_context():
            d_mat = torch.zeros(
                (eigvals.shape[-1], eigvals.shape[-1]),
                device=work_device,
                dtype=torch.float64,
            )
            if grad_eigvals is not None:
                gl = grad_eigvals.to(device=work_device, dtype=torch.float64)
                d_mat = d_mat + (eigvecs * gl.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)

            if grad_eigvecs is not None:
                gu = grad_eigvecs.to(device=work_device, dtype=torch.float64)
                # diff[i, j] = lambda_j - lambda_i
                diff = eigvals.unsqueeze(-2) - eigvals.unsqueeze(-1)
                # Lorentzian-damped reciprocal: diff / (diff^2 + eta^2), strictly 0 on diagonal & repeats
                f_mat = diff / (diff * diff + eta * eta)
                f_mat.diagonal(dim1=-2, dim2=-1).zero_()
                ut_gu = eigvecs.transpose(-1, -2) @ gu
                coupled = f_mat * ut_gu
                sym_coupled = 0.5 * (coupled + coupled.transpose(-1, -2))
                d_mat = d_mat + eigvecs @ sym_coupled @ eigvecs.transpose(-1, -2)

            d_mat = 0.5 * (d_mat + d_mat.transpose(-1, -2))

        return d_mat.to(device=ctx.orig_device, dtype=ctx.orig_dtype), None, None


def safe_symmetric_eigh(
    matrix: Tensor,
    *,
    damping_eta: float = 1.0e-6,
    force_cpu_eigh: bool = False,
) -> tuple[Tensor, Tensor]:
    """Differentiable symmetric eigendecomposition safe under repeated zero eigenvalues and MPS."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got shape {tuple(matrix.shape)}.")
    return _SafeSymmetricEighFn.apply(matrix, damping_eta, force_cpu_eigh)


def ledoit_wolf_covariance(
    embeddings: Tensor,
    *,
    min_shrinkage: float = 1.0e-3,
) -> tuple[Tensor, float]:
    """Compute shrinkage-regularized covariance in float64, guaranteed PSD even when B < D."""
    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings [B, D], got shape {tuple(embeddings.shape)}.")
    n_samples, dim = embeddings.shape
    if n_samples < 2:
        raise ValueError(f"Need batch size B >= 2 to estimate covariance, got B={n_samples}.")

    with no_tf32_float64_context():
        z64 = embeddings.to(dtype=torch.float64)
        zc = z64 - z64.mean(dim=0, keepdim=True)
        sample_cov = (zc.T @ zc) / float(n_samples - 1)
        sample_cov = 0.5 * (sample_cov + sample_cov.T)

        mu = torch.trace(sample_cov) / float(dim)
        target = torch.eye(dim, device=z64.device, dtype=torch.float64) * torch.clamp(mu, min=1.0e-6)
        delta_cov = sample_cov - target
        denom = float(dim) * torch.sum(delta_cov * delta_cov)

        if float(denom.detach().item()) <= 1.0e-16:
            shrinkage = 1.0
        else:
            # Analytical Ledoit-Wolf variance of sample covariance entries
            z2 = zc * zc
            beta_num = (z2.T @ z2) / float(n_samples) - (
                (zc.T @ zc) / float(n_samples)
            ) ** 2
            beta = torch.sum(beta_num) / float(n_samples * dim)
            raw_delta = float((beta / (denom / float(dim))).detach().clamp(0.0, 1.0).item())
            # Enforce rank-deficiency floor when B <= D
            rank_floor = max(min_shrinkage, 0.05 if n_samples <= dim else min_shrinkage)
            shrinkage = max(rank_floor, min(1.0, raw_delta))

        shrunk_cov = (1.0 - shrinkage) * sample_cov + shrinkage * target
        shrunk_cov = 0.5 * (shrunk_cov + shrunk_cov.T)
    return shrunk_cov, shrinkage


def effective_rank(embeddings: Tensor) -> float:
    """Roy-Vetterli spectral entropy effective rank exp(H(p)) of centered embeddings."""
    with torch.no_grad(), no_tf32_float64_context():
        z64 = embeddings.detach().to(device="cpu", dtype=torch.float64)
        if z64.shape[0] < 2:
            return 1.0
        zc = z64 - z64.mean(dim=0, keepdim=True)
        svals = torch.linalg.svdvals(zc)
        var = svals * svals
        total = torch.sum(var)
        if float(total.item()) <= 1.0e-15:
            return 1.0
        probs = torch.clamp(var / total, min=1.0e-15)
        entropy = -torch.sum(probs * torch.log(probs))
        return float(torch.exp(entropy).item())


@dataclass(frozen=True)
class ActionExcitationDiagnostics:
    """Telemetry for offline dataset action excitation (`A^2-JEPA`, arXiv:2612.28528)."""

    total_action_var: float
    conditional_action_var: float
    excitation_ratio: float
    is_action_starved: bool


def conditional_action_variance_diagnostic(
    z_t: Tensor,
    a_t: Tensor,
    *,
    ridge: float = 1.0e-3,
    starvation_threshold: float = 0.10,
) -> ActionExcitationDiagnostics:
    """Measure conditional action variance `tr(Cov(a_t - E[a_t | z_t]))` in float64.

    Detects deterministic expert-policy collinearity (`a_t ~ pi_E(s_t)`), where low conditional
    action excitation (`excitation_ratio < 0.10`) starves `B_z` unless perturbed or orthogonalized.
    """
    if z_t.ndim != 2 or a_t.ndim != 2 or z_t.shape[0] != a_t.shape[0]:
        raise ValueError("Expected 2D tensors z_t [B, D] and a_t [B, m] with matching batch size.")
    n_b, dim = z_t.shape
    if n_b < 3:
        return ActionExcitationDiagnostics(0.0, 0.0, 1.0, False)

    with torch.no_grad(), no_tf32_float64_context():
        z64 = z_t.detach().to(dtype=torch.float64)
        a64 = a_t.detach().to(dtype=torch.float64)
        zc = z64 - z64.mean(dim=0, keepdim=True)
        ac = a64 - a64.mean(dim=0, keepdim=True)

        tot_var = float((torch.sum(ac * ac) / float(n_b - 1)).item())
        if tot_var <= 1.0e-15:
            return ActionExcitationDiagnostics(0.0, 0.0, 0.0, True)

        gram = (zc.T @ zc) / float(n_b) + torch.eye(dim, device=z64.device, dtype=torch.float64) * float(ridge)
        weights = torch.linalg.solve(gram, (zc.T @ ac) / float(n_b))
        resid = ac - zc @ weights
        cond_var = float((torch.sum(resid * resid) / float(n_b - 1)).clamp(min=0.0).item())
        ratio = float(min(1.0, max(0.0, cond_var / max(tot_var, 1.0e-15))))
        return ActionExcitationDiagnostics(
            total_action_var=tot_var,
            conditional_action_var=cond_var,
            excitation_ratio=ratio,
            is_action_starved=bool(ratio < float(starvation_threshold)),
        )


def temporal_variance_fraction(z_seq: Tensor) -> float:
    """Compute `R_temporal = E_B[Var_T(z)] / Var_{B,T}(z)` (`E2EWAM`, arXiv:2611.41351).

    Values near `0` indicate a Slow-Feature Shortcut (static background dominance across frames),
    whereas positive values confirm intra-episode temporal variation.
    """
    if z_seq.ndim == 2:
        z_seq = z_seq.unsqueeze(0)
    if z_seq.ndim != 3:
        raise ValueError(f"Expected z_seq [B, T, D] or [T, D], got shape {tuple(z_seq.shape)}.")
    if z_seq.shape[1] < 2:
        return 0.0
    with torch.no_grad(), no_tf32_float64_context():
        z64 = z_seq.detach().to(dtype=torch.float64)
        within_var = torch.mean(torch.var(z64, dim=1, unbiased=False))
        flat = z64.reshape(-1, z64.shape[-1])
        total_var = torch.mean(torch.var(flat, dim=0, unbiased=False))
        if float(total_var.item()) <= 1.0e-15:
            return 0.0
        return float((within_var / total_var).clamp(0.0, 1.0).item())


def bn_free_logdet_capacity(
    embeddings: Tensor,
    *,
    alpha: float = 4.0,
    min_shrinkage: float = 1.0e-3,
) -> tuple[Tensor, Tensor]:
    """BatchNorm-free, `D(0)`-cache-free log-det excitation supply & Hadamard decorrelation.

    Eliminates both projector `BatchNorm1d` temporal leakage (`SADL` Issue #8) and batch-shape-stale
    `D(0)` caching (`SADL` Issue #9) via SPD `I + alpha * Cov_LW(H)`:
      - `supply_k`: `(1 / (D * log(1 + alpha))) * log det(I + alpha * Cov_LW(H))`, strictly `0` at
        zero-collapse (`Cov -> 0`) and `1.0` at unit isotropic covariance (`Cov = I`).
      - `decorr_loss`: `(1 / (2*D)) * (sum_i log(1 + alpha * Cov_ii) - log det(I + alpha * Cov)) >= 0`
        by Hadamard's inequality, vanishing iff `Cov_LW(H)` is orthogonal/diagonal.
    """
    if alpha <= 0.0:
        raise ValueError("alpha must be > 0.")
    orig_dtype = embeddings.dtype
    out_dtype = orig_dtype if orig_dtype.is_floating_point else torch.float32

    with no_tf32_float64_context():
        cov_lw, _ = ledoit_wolf_covariance(embeddings, min_shrinkage=min_shrinkage)
        dim = cov_lw.shape[0]
        eye = torch.eye(dim, device=cov_lw.device, dtype=torch.float64)
        mat = eye + float(alpha) * cov_lw
        mat = 0.5 * (mat + mat.T)
        sign, logabsdet = torch.linalg.slogdet(mat)
        # SPD matrix `I + alpha * cov_lw` has eigenvalues >= 1, so sign == +1 and logabsdet >= 0
        safe_logdet = torch.where(sign > 0, logabsdet, torch.zeros_like(logabsdet))
        denom = float(dim) * float(torch.log1p(torch.tensor(float(alpha), dtype=torch.float64)).item())
        supply_k = safe_logdet / max(denom, 1.0e-12)

        diag_entries = torch.clamp(torch.diagonal(cov_lw), min=0.0)
        sum_log_diag = torch.sum(torch.log1p(float(alpha) * diag_entries))
        decorr = torch.clamp(0.5 * (sum_log_diag - safe_logdet) / float(dim), min=0.0)

    return supply_k.to(dtype=out_dtype), decorr.to(dtype=out_dtype)


def estimate_linear_dynamics_ridge(
    z_t: Tensor,
    a_t: Tensor,
    z_next: Tensor,
    *,
    ridge: float = 1.0e-3,
) -> tuple[Tensor, Tensor, float]:
    """Fit local linear dynamics z_{t+1} - mu ~ A_z (z_t - mu) + B_z (a_t - mu_a) in float64."""
    if z_t.ndim != 2 or z_next.ndim != 2 or a_t.ndim != 2:
        raise ValueError("z_t, a_t, and z_next must all be 2D tensors [B, dim].")
    if z_t.shape != z_next.shape or z_t.shape[0] != a_t.shape[0]:
        raise ValueError("Mismatched batch or latent dimensions across (z_t, a_t, z_next).")

    dim = z_t.shape[1]
    act_dim = a_t.shape[1]

    with no_tf32_float64_context():
        z0 = z_t.to(dtype=torch.float64)
        z1 = z_next.to(dtype=torch.float64)
        u0 = a_t.to(dtype=torch.float64)

        z_mean = 0.5 * (z0.mean(dim=0, keepdim=True) + z1.mean(dim=0, keepdim=True))
        u_mean = u0.mean(dim=0, keepdim=True)
        z0c = z0 - z_mean
        z1c = z1 - z_mean
        u0c = u0 - u_mean

        reg_x = torch.cat([z0c, u0c], dim=-1)  # [B, D + m]
        n_batch = float(max(z0.shape[0], 1))
        gram = (reg_x.T @ reg_x) / n_batch
        reg_eye = torch.eye(dim + act_dim, device=z0.device, dtype=torch.float64) * ridge
        rhs = (reg_x.T @ z1c) / n_batch
        weights = torch.linalg.solve(gram + reg_eye, rhs)  # [D + m, D]

        a_mat = weights[:dim, :].T.contiguous()
        b_mat = weights[dim:, :].T.contiguous()

        with torch.no_grad():
            pred = reg_x @ weights
            ss_res = torch.sum((z1c - pred) ** 2)
            ss_tot = torch.sum(z1c ** 2)
            r2 = float((1.0 - ss_res / torch.clamp(ss_tot, min=1.0e-12)).clamp(-1.0, 1.0).item())

    return a_mat, b_mat, r2


def compute_controllability_gramian(
    a_mat: Tensor,
    b_mat: Tensor,
    *,
    horizon: int = 6,
) -> tuple[Tensor, Tensor]:
    """Return finite-horizon controllability matrix C_H [D, m*H] and Gramian W_H = C_H C_H^T."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}.")
    dim = a_mat.shape[0]
    with no_tf32_float64_context():
        a64 = a_mat.to(dtype=torch.float64)
        b64 = b_mat.to(dtype=torch.float64)
        cols: list[Tensor] = []
        ak_b = b64
        for _ in range(horizon):
            cols.append(ak_b)
            ak_b = a64 @ ak_b
        ctrl_mat = torch.cat(cols, dim=1)  # [D, m * H]
        gramian = ctrl_mat @ ctrl_mat.T
        gramian = 0.5 * (gramian + gramian.T)
    return ctrl_mat, gramian


def compute_gramian_spectrum_fast(
    a_mat: Tensor,
    b_mat: Tensor,
    *,
    horizon: int = 6,
    damping_eta: float = 1.0e-6,
    force_cpu_eigh: bool = False,
) -> tuple[Tensor, Tensor]:
    """Compute positive controllable Gramian eigenvalues & basis in O(D * (m*H)^2) when m*H < D.

    Returns:
      pos_eigvals: [r] ascending non-negative controllable eigenvalues (`r = min(D, m*H)`).
      basis_ctrl:  [D, r] orthonormal columns spanning the controllable subspace.
    """
    dim = a_mat.shape[0]
    act_dim = b_mat.shape[1]
    max_rank = act_dim * horizon

    ctrl_mat, gramian = compute_controllability_gramian(a_mat, b_mat, horizon=horizon)

    if max_rank < dim and not ctrl_mat.requires_grad:
        # Low-rank SVD path avoids D x D eigendecomposition for ViT-L/g latents (D=1024..1536)
        orig_dev = ctrl_mat.device
        use_cpu = force_cpu_eigh or (orig_dev.type == "mps")
        with no_tf32_float64_context():
            c_work = ctrl_mat.to(device="cpu" if use_cpu else orig_dev, dtype=torch.float64)
            u_thin, svals, _ = torch.linalg.svd(c_work, full_matrices=False)
            # Flip descending SVD order to ascending to match eigh convention
            eigvals_r = torch.flip(svals * svals, dims=[0])
            u_r = torch.flip(u_thin, dims=[1])
        return eigvals_r.to(device=orig_dev), u_r.to(device=orig_dev)

    eigvals, eigvecs = safe_symmetric_eigh(
        gramian,
        damping_eta=damping_eta,
        force_cpu_eigh=force_cpu_eigh,
    )
    eigvals64 = torch.clamp(eigvals.to(dtype=torch.float64), min=0.0)
    eigvecs64 = eigvecs.to(dtype=torch.float64)
    if max_rank < dim:
        return eigvals64[-max_rank:], eigvecs64[:, -max_rank:]
    return eigvals64, eigvecs64


@dataclass(frozen=True)
class RiccatiResult:
    """Audited result of guarded discrete-time algebraic Riccati iteration."""

    gain_k: Tensor
    cost_p: Tensor
    converged: bool
    rel_residual: float
    iterations: int


def solve_discrete_lqr_guarded(
    a_mat: Tensor,
    b_mat: Tensor,
    *,
    q_weight: float = 1.0,
    r_weight: float = 0.1,
    max_iters: int = 80,
    tol: float = 1.0e-4,
    divergence_ceiling: float = 1.0e12,
) -> RiccatiResult:
    """Guarded float64 discrete LQR (DARE) solver with residual and unstabilizability checks."""
    dim, act_dim = a_mat.shape[0], b_mat.shape[1]
    orig_device = a_mat.device
    use_cpu = orig_device.type == "mps"

    with no_tf32_float64_context():
        a64 = a_mat.to(device="cpu" if use_cpu else orig_device, dtype=torch.float64)
        b64 = b_mat.to(device="cpu" if use_cpu else orig_device, dtype=torch.float64)
        q_mat = torch.eye(dim, device=a64.device, dtype=torch.float64) * float(q_weight)
        r_mat = torch.eye(act_dim, device=a64.device, dtype=torch.float64) * float(r_weight)
        p_mat = q_mat.clone()

        rel_res = float("inf")
        iters_run = 0
        diverged = False

        for step in range(1, max_iters + 1):
            iters_run = step
            bt_p = b64.T @ p_mat
            reg_b = r_mat + bt_p @ b64
            reg_b = 0.5 * (reg_b + reg_b.T)
            try:
                gain_k = torch.linalg.solve(reg_b, bt_p @ a64)
            except RuntimeError:
                diverged = True
                break

            acl = a64 - b64 @ gain_k
            p_next = q_mat + a64.T @ p_mat @ acl
            p_next = 0.5 * (p_next + p_next.T)

            p_norm = float(torch.linalg.norm(p_next, ord="fro").item())
            if not (p_norm < divergence_ceiling):
                diverged = True
                break

            diff_norm = float(torch.linalg.norm(p_next - p_mat, ord="fro").item())
            rel_res = diff_norm / max(p_norm, 1.0e-12)
            p_mat = p_next
            if rel_res <= tol * 0.1 and step >= 5:
                break

        if diverged:
            zero_k = torch.zeros((act_dim, dim), device=orig_device, dtype=torch.float64)
            eye_p = torch.eye(dim, device=orig_device, dtype=torch.float64) * float(q_weight)
            return RiccatiResult(
                gain_k=zero_k,
                cost_p=eye_p,
                converged=False,
                rel_residual=float("inf"),
                iterations=iters_run,
            )

        # Final true DARE fixed-point residual check
        bt_p = b64.T @ p_mat
        reg_b = 0.5 * ((r_mat + bt_p @ b64) + (r_mat + bt_p @ b64).T)
        gain_k = torch.linalg.solve(reg_b, bt_p @ a64)
        p_check = q_mat + a64.T @ p_mat @ (a64 - b64 @ gain_k)
        p_check = 0.5 * (p_check + p_check.T)
        final_norm = max(float(torch.linalg.norm(p_mat, ord="fro").item()), 1.0e-12)
        final_rel_res = float(torch.linalg.norm(p_check - p_mat, ord="fro").item()) / final_norm
        converged = bool(final_rel_res <= tol)

    return RiccatiResult(
        gain_k=gain_k.to(device=orig_device),
        cost_p=p_mat.to(device=orig_device),
        converged=converged,
        rel_residual=final_rel_res,
        iterations=iters_run,
    )
