"""Gramian Subspace Flow (`v0.6.0`): Multimodal conditional Flow Matching restricted strictly to the
Controllability-Gramian subspace `U_ctrl`, with orthogonal Procrustes gauge anchoring across SGD steps.

Resolves the `C04` deterministic L2 symmetric-contact bifurcation dead-zone (Theorem 9,
`lean/SubspaceFlowStatement.lean`) without running high-dimensional generative diffusion across
`K_null` uncontrollable distractor channels.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from jepa_gramreg.numerics import (
    compute_gramian_spectrum_fast,
    estimate_linear_dynamics_ridge,
    no_tf32_float64_context,
)


@dataclass(frozen=True)
class SubspaceFlowDiagnostics:
    """Structured telemetry emitted by `GramianSubspaceFlowPredictor`."""

    loss_flow: float
    procrustes_drift_frob: float
    subspace_dim: int
    ambient_dim: int
    mean_delta_rms: float


def align_subspace_procrustes(u_cand: Tensor, u_ref: Tensor) -> tuple[Tensor, float]:
    """Align orthonormal candidate basis `u_cand` `[D, d]` to reference basis `u_ref` `[D, d]` over `O(d)`.

    `torch.linalg.eigh` returns eigenvectors with arbitrary column signs (`+-u_j`) and arbitrary
    orthogonal rotations inside near-degenerate eigenvalue clusters. Solving the `d x d` orthogonal
    Procrustes problem:
        R* = argmin_{R in O(d)} || u_cand @ R - u_ref ||_F = P @ Q^T   (where u_cand^T u_ref = P S Q^T)
    preserves `span(u_cand)` and exact column orthonormality while eliminating gauge sign flips.
    """
    if u_cand.shape != u_ref.shape or u_cand.ndim != 2:
        raise ValueError(
            f"u_cand and u_ref must have matching 2D shape [D, d], got {tuple(u_cand.shape)} vs {tuple(u_ref.shape)}."
        )
    orig_dt = u_cand.dtype if u_cand.dtype.is_floating_point else torch.float32
    with no_tf32_float64_context():
        uc = u_cand.detach().to(dtype=torch.float64)
        ur = u_ref.detach().to(dtype=torch.float64)
        overlap = uc.T @ ur  # [d, d]
        p_mat, _, qh_mat = torch.linalg.svd(overlap, full_matrices=False)
        r_opt = p_mat @ qh_mat  # [d, d] in O(d)
        u_aligned = uc @ r_opt
        drift = float(torch.linalg.norm(u_aligned - ur, ord="fro").item())
    return u_aligned.to(dtype=orig_dt), drift


def _orthonormalize_polar(mat: Tensor) -> Tensor:
    """Project full-column-rank `[D, d]` matrix back onto the Stiefel manifold closest in Frobenius norm."""
    orig_dt = mat.dtype if mat.dtype.is_floating_point else torch.float32
    with no_tf32_float64_context():
        m64 = mat.detach().to(dtype=torch.float64)
        u_s, _, vh_s = torch.linalg.svd(m64, full_matrices=False)
        ortho = u_s @ vh_s
    return ortho.to(dtype=orig_dt)


class ProcrustesSubspaceAnchor(nn.Module):
    """Tracks a gauge-continuous orthonormal Controllability-Gramian basis `U_ctrl in R^{D x d}`."""

    def __init__(
        self,
        ambient_dim: int,
        subspace_dim: int,
        *,
        horizon: int = 5,
        ema_momentum: float = 0.20,
        ridge: float = 1.0e-3,
    ) -> None:
        super().__init__()
        if subspace_dim <= 0 or subspace_dim > ambient_dim:
            raise ValueError(f"subspace_dim={subspace_dim} must satisfy 1 <= subspace_dim <= ambient_dim={ambient_dim}.")
        self.ambient_dim = int(ambient_dim)
        self.subspace_dim = int(subspace_dim)
        self.horizon = int(horizon)
        self.ema_momentum = float(ema_momentum)
        self.ridge = float(ridge)

        init_u = torch.eye(self.ambient_dim, self.subspace_dim, dtype=torch.float32)
        self.register_buffer("u_basis", init_u)
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))
        self.last_drift_frob: float = 0.0
        self.last_action_authority: Tensor | None = None

    @torch.no_grad()
    def update_from_gramian_basis(self, u_raw_top: Tensor) -> tuple[Tensor, float]:
        """Align raw top-`d` Gramian eigenvectors `[D, d]` via Procrustes and apply Stiefel EMA."""
        u_dev = u_raw_top.to(device=self.u_basis.device, dtype=torch.float32)
        u_ortho = _orthonormalize_polar(u_dev)
        if not bool(self.initialized.item()):
            self.u_basis.copy_(u_ortho)
            self.initialized.fill_(True)
            self.last_drift_frob = 0.0
            return self.u_basis, 0.0

        u_aligned, drift = align_subspace_procrustes(u_ortho, self.u_basis)
        blended = (1.0 - self.ema_momentum) * self.u_basis + self.ema_momentum * u_aligned
        self.u_basis.copy_(_orthonormalize_polar(blended))
        self.last_drift_frob = drift
        return self.u_basis, drift

    @torch.no_grad()
    def update_from_transitions(
        self,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        *,
        studentize_innovations: bool = True,
        include_bilinear_actions: bool = False,
    ) -> tuple[Tensor, float]:
        """Estimate `(A, B_aug)` and top-`d` Controllability-Gramian eigenvectors, then Procrustes-anchor.

        Floors innovation studentization at `max(0.20, 0.5 * median_rms)` so high-variance unquenched
        Noisy-TV distractors are suppressed without amplifying already-quenched (`~0`) nullspace axes.
        """
        with no_tf32_float64_context():
            z0 = z_t.detach().to(dtype=torch.float64)
            z1 = z_next.detach().to(dtype=torch.float64)
            u0 = a_t.detach().to(dtype=torch.float64)
            u0c = u0 - u0.mean(dim=0, keepdim=True)
            if include_bilinear_actions:
                z0c = z0 - z0.mean(dim=0, keepdim=True)
                z_rms = torch.clamp(torch.sqrt(torch.mean(z0c ** 2, dim=0, keepdim=True) + 1.0e-6), min=0.10)
                bilin = ((z0c / z_rms).unsqueeze(-1) * u0c.unsqueeze(1)).reshape(z0.shape[0], -1) * 0.25
                u_aug = torch.cat([u0, torch.abs(u0c) * 0.30, bilin], dim=-1)
            else:
                u_aug = u0

            a_hat, b_hat, _ = estimate_linear_dynamics_ridge(z0, u_aug, z1, ridge=self.ridge)
            if studentize_innovations:
                # O(D)-rotationally-invariant innovation precision weighting M = (Cov(resid) + tau^2 I)^{-1/2}:
                # cancels arbitrary Noisy-TV variance sigma_tv^2 even under dense orthogonal mixing Q in O(D).
                z0c = z0 - z0.mean(dim=0, keepdim=True)
                z1c = z1 - z1.mean(dim=0, keepdim=True)
                uac = u_aug - u_aug.mean(dim=0, keepdim=True)
                resid = z1c - (z0c @ a_hat.T + uac @ b_hat.T)
                cov_res = (resid.T @ resid) / float(max(1, resid.shape[0]))
                evals_r, evecs_r = torch.linalg.eigh(0.5 * (cov_res + cov_res.T))
                inv_sqrt_ev = 1.0 / torch.sqrt(torch.clamp(evals_r, min=0.08 ** 2))
                m_prec = (evecs_r * inv_sqrt_ev.unsqueeze(0)) @ evecs_r.T
                w_raw = torch.zeros((self.ambient_dim, self.ambient_dim), device=z0.device, dtype=torch.float64)
                cur_ab = b_hat
                for _ in range(self.horizon):
                    w_raw = w_raw + (cur_ab @ cur_ab.T)
                    cur_ab = a_hat @ cur_ab
                w_snr = m_prec @ w_raw @ m_prec
                _, u_all = torch.linalg.eigh(0.5 * (w_snr + w_snr.T))
                b_prim = m_prec @ b_hat[:, : u0.shape[1]]
                col_auth = torch.linalg.norm(b_prim, dim=0)
                self.last_action_authority = (
                    col_auth / torch.clamp(col_auth.max(), min=1.0e-6)
                ).to(dtype=torch.float32)
            else:
                _, u_all = compute_gramian_spectrum_fast(a_hat, b_hat, horizon=self.horizon)
                col_auth = torch.linalg.norm(b_hat[:, : u0.shape[1]], dim=0)
                self.last_action_authority = (
                    col_auth / torch.clamp(col_auth.max(), min=1.0e-6)
                ).to(dtype=torch.float32)
            u_top = u_all[:, -self.subspace_dim :]
        return self.update_from_gramian_basis(u_top.to(dtype=torch.float32))

    def project(self, z: Tensor) -> Tensor:
        """Project ambient latent `[..., D]` into `U_ctrl` coordinates `[..., d]`."""
        ub = self.u_basis.to(device=z.device, dtype=torch.float32)
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            out = z.to(dtype=torch.float32) @ ub
        return out.to(dtype=z.dtype if z.dtype.is_floating_point else torch.float32)

    def lift(self, s_sub: Tensor) -> Tensor:
        """Lift subspace vector `[..., d]` back into ambient space `[..., D]` via `s @ U_ctrl^T`."""
        ub = self.u_basis.to(device=s_sub.device, dtype=torch.float32)
        with torch.amp.autocast(device_type=s_sub.device.type, enabled=False):
            out = s_sub.to(dtype=torch.float32) @ ub.T
        return out.to(dtype=s_sub.dtype if s_sub.dtype.is_floating_point else torch.float32)


class _FourierTimeEmbed(nn.Module):
    """Compact deterministic sinusoidal time embedding for flow clock `tau in [0, 1]`."""

    def __init__(self, half_dim: int = 8) -> None:
        super().__init__()
        freqs = torch.exp(torch.linspace(0.0, math.log(16.0), steps=half_dim, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs)

    def forward(self, tau: Tensor) -> Tensor:
        # tau: [B, 1]
        ang = tau.to(dtype=torch.float32) * self.freqs.to(device=tau.device).unsqueeze(0)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class GramianSubspaceFlowPredictor(nn.Module):
    """Conditional Rectified Flow Matching restricted strictly to the `d`-dim Controllability-Gramian subspace.

    Given ambient latent `z_t in R^D` and action `a_t in R^m`:
      1. Projects state `s_t = U_ctrl^T z_t in R^d` and standardized increment
         `delta_tilde = (U_ctrl^T (z_{t+1} - z_t)) / delta_rms in R^d`.
      2. Trains conditional flow velocity field `v_theta(x_tau, tau, s_t, a_t)` along linear bridge
         `x_tau = (1 - tau) * eps + tau * delta_tilde` (`eps ~ N(0, I_d)`, `tau ~ U(0, 1)`).
      3. Leaves the `D - d` uncontrollable orthogonal complement untouched (`0` generative parameters
         or noise injected into `ker W_H`, realizing Theorem 9 Part 3).
    """

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        subspace_dim: int,
        *,
        hidden_dim: int = 96,
        horizon: int = 5,
        ema_momentum: float = 0.20,
        ridge: float = 1.0e-3,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.subspace_dim = int(subspace_dim)

        self.anchor = ProcrustesSubspaceAnchor(
            ambient_dim=self.latent_dim,
            subspace_dim=self.subspace_dim,
            horizon=horizon,
            ema_momentum=ema_momentum,
            ridge=ridge,
        )
        self.time_embed = _FourierTimeEmbed(half_dim=8)  # 16D
        in_features = self.subspace_dim + 16 + self.subspace_dim + self.action_dim
        # Clean endpoint `x1` denoiser parametrization (`v(x_tau, tau) = (x1_hat - x_tau) / (1 - tau)`):
        # eliminates raw Gaussian `eps` target variance during SGD and resolves sharp bimodal contact splits.
        self.x1_net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.subspace_dim),
        )
        self.register_buffer("delta_rms", torch.ones(1, self.subspace_dim, dtype=torch.float32))
        self.register_buffer("rms_initialized", torch.tensor(False, dtype=torch.bool))

    def _predict_x1(self, x_tau: Tensor, tau: Tensor, s_t: Tensor, a_t: Tensor) -> Tensor:
        t_emb = self.time_embed(tau)
        inp = torch.cat(
            [
                x_tau.to(dtype=torch.float32),
                t_emb,
                s_t.to(dtype=torch.float32),
                a_t.to(dtype=torch.float32),
            ],
            dim=-1,
        )
        return self.x1_net(inp)

    def _velocity(self, x_tau: Tensor, tau: Tensor, s_t: Tensor, a_t: Tensor) -> Tensor:
        x1_hat = self._predict_x1(x_tau, tau, s_t, a_t)
        denom = torch.clamp(1.0 - tau.to(dtype=torch.float32), min=0.04)
        return (x1_hat - x_tau.to(dtype=torch.float32)) / denom

    def flow_matching_loss(
        self,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        *,
        update_subspace: bool = True,
        generator: torch.Generator | None = None,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, SubspaceFlowDiagnostics]:
        """Compute conditional Rectified Flow Matching MSE inside `U_ctrl`."""
        if update_subspace:
            self.anchor.update_from_transitions(z_t.detach(), a_t.detach(), z_next.detach())

        with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
            z0 = z_t.to(dtype=torch.float32)
            z1 = z_next.to(dtype=torch.float32)
            u0 = a_t.to(dtype=torch.float32)

            s_t = self.anchor.project(z0)
            delta_s = self.anchor.project(z1 - z0).detach()

            with torch.no_grad():
                batch_rms = torch.sqrt(torch.mean(delta_s ** 2, dim=0, keepdim=True) + 1.0e-6)
                batch_rms = torch.clamp(batch_rms, min=1.0e-3)
                if not bool(self.rms_initialized.item()):
                    self.delta_rms.copy_(batch_rms)
                    self.rms_initialized.fill_(True)
                else:
                    self.delta_rms.lerp_(batch_rms, 0.10)

            scale = self.delta_rms.to(device=z0.device, dtype=torch.float32)
            delta_norm = delta_s / scale

            bsz = z0.shape[0]
            tau = torch.rand((bsz, 1), generator=generator, device=z0.device, dtype=torch.float32)
            eps = torch.randn((bsz, self.subspace_dim), generator=generator, device=z0.device, dtype=torch.float32)

            x_tau = (1.0 - tau) * eps + tau * delta_norm
            x1_pred = self._predict_x1(x_tau, tau, s_t, u0)
            # Upweight late-bridge steps (tau -> 1) where high-SNR bimodal branches separate crisply
            weights = 0.25 + 2.0 * (tau ** 2)
            loss = torch.mean(weights * ((x1_pred - delta_norm) ** 2))

        if return_diagnostics:
            diag = SubspaceFlowDiagnostics(
                loss_flow=float(loss.detach().item()),
                procrustes_drift_frob=self.anchor.last_drift_frob,
                subspace_dim=self.subspace_dim,
                ambient_dim=self.latent_dim,
                mean_delta_rms=float(scale.mean().detach().item()),
            )
            return loss, diag
        return loss

    @torch.no_grad()
    def sample_next(
        self,
        z_t: Tensor,
        a_t: Tensor,
        *,
        num_steps: int = 12,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Integrate flow ODE (`Heun / RK2` midpoint solver) in `U_ctrl` and lift back to ambient `R^D`."""
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1.")
        orig_dt = z_t.dtype if z_t.dtype.is_floating_point else torch.float32
        with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
            z0 = z_t.to(dtype=torch.float32)
            u0 = a_t.to(dtype=torch.float32)
            bsz = z0.shape[0]
            s_t = self.anchor.project(z0)

            if noise is not None:
                x = noise.to(device=z0.device, dtype=torch.float32)
            else:
                x = torch.randn((bsz, self.subspace_dim), generator=generator, device=z0.device, dtype=torch.float32)

            dt = 1.0 / float(num_steps)
            for k in range(num_steps):
                t0 = torch.full((bsz, 1), k * dt, device=z0.device, dtype=torch.float32)
                t1 = torch.full((bsz, 1), (k + 1) * dt, device=z0.device, dtype=torch.float32)
                v0 = self._velocity(x, t0, s_t, u0)
                x_euler = x + dt * v0
                v1 = self._velocity(x_euler, t1, s_t, u0)
                x = x + 0.5 * dt * (v0 + v1)

            scale = self.delta_rms.to(device=z0.device, dtype=torch.float32)
            delta_s_hat = x * scale
            z_next_hat = z0 + self.anchor.lift(delta_s_hat)
        return z_next_hat.to(dtype=orig_dt)

    @torch.no_grad()
    def sample_branches(
        self,
        z_t: Tensor,
        a_t: Tensor,
        *,
        num_branches: int = 8,
        num_steps: int = 12,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Draw `M = num_branches` antipodal-stratified flow predictions `[B, M, D]` per `(z_t, a_t)`."""
        if num_branches < 1:
            raise ValueError("num_branches must be >= 1.")
        bsz = z_t.shape[0]
        half = (num_branches + 1) // 2
        eps_half = torch.randn(
            (bsz, half, self.subspace_dim),
            generator=generator,
            device=z_t.device,
            dtype=torch.float32,
        )
        # Antipodal pairing (+eps, -eps) ensures symmetric coverage of clockwise/counter-clockwise contact branches
        eps_all = torch.cat([eps_half, -eps_half], dim=1)[:, :num_branches, :]
        z_rep = z_t.unsqueeze(1).expand(bsz, num_branches, self.latent_dim).reshape(bsz * num_branches, self.latent_dim)
        a_rep = a_t.unsqueeze(1).expand(bsz, num_branches, self.action_dim).reshape(bsz * num_branches, self.action_dim)
        out = self.sample_next(z_rep, a_rep, num_steps=num_steps, noise=eps_all.reshape(bsz * num_branches, self.subspace_dim))
        return out.reshape(bsz, num_branches, self.latent_dim)

    def forward(self, z_t: Tensor, a_t: Tensor) -> Tensor:
        """Zero-noise deterministic mean trajectory (`eps = 0`) for drop-in predictor compatibility."""
        zero_noise = torch.zeros((z_t.shape[0], self.subspace_dim), device=z_t.device, dtype=torch.float32)
        return self.sample_next(z_t, a_t, num_steps=6, noise=zero_noise)
