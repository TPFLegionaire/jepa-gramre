"""Gramian Subspace Flow (`v0.6.0` + `v0.8.0` Auto-Rank Hardening): Multimodal conditional Flow
Matching restricted strictly to the Controllability-Gramian subspace `U_ctrl`, with orthogonal
Procrustes gauge anchoring and automatic Marchenko-Pastur controllable rank inference.

Resolves:
  - `C04` deterministic L2 symmetric-contact bifurcation dead-zone (Theorem 9,
    `lean/SubspaceFlowStatement.lean`).
  - Automatic `subspace_dim=None` controllable rank identification under dense `O(D)` mixing and
    localized Noisy-TV bursts (Theorem 11, `lean/AutoRankStatement.lean`).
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
class SubspaceRankDiagnostics:
    """Telemetry returned by `infer_controllable_subspace` (`v0.8.0`, Theorem 11)."""

    inferred_rank: int
    ambient_dim: int
    mp_threshold: float
    snr_eigenvalues_desc: tuple[float, ...]
    directional_r2_adj_desc: tuple[float, ...]


@dataclass(frozen=True)
class KalmanSubspaceDiagnostics:
    """Telemetry returned by `infer_kalman_task_subspace` (`v1.0.0`, Theorem 12)."""

    controllable_rank: int
    observable_rank: int
    minimal_task_rank: int
    ambient_dim: int
    ctrl_mp_threshold: float
    obs_mp_threshold: float
    obs_canonical_r2_desc: tuple[float, ...]
    ctrl_snr_eigenvalues_desc: tuple[float, ...] = ()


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


@torch.no_grad()
def infer_controllable_subspace(
    z_t: Tensor,
    a_t: Tensor,
    z_next: Tensor,
    *,
    horizon: int = 5,
    ridge: float = 1.0e-3,
    max_subspace_dim: int | None = None,
    fixed_subspace_dim: int | None = None,
    studentize_innovations: bool = True,
    include_bilinear_actions: bool = False,
    quenched_var_floor: float = 1.0e-6,
) -> tuple[Tensor, SubspaceRankDiagnostics]:
    """Infer an orthonormal controllable basis `U_ctrl [D, d]` and controllable rank `d` (`v0.8.0`).

    Combines strictly `O(D)`-rotationally-invariant state-whitened OLS, precision-studentized
    Controllability Gramian `W_SNR = M W_H M` (`M = (Cov_resid + tau^2 I)^{-1/2}`), ambient
    precision pullback `QR(M @ U_SNR)`, and Marchenko-Pastur Wishart noise-edge + adjusted
    directional-`R^2` rank selection (Lean 4.36.0 Theorem 11).
    """
    orig_dt = z_t.dtype if z_t.dtype.is_floating_point else torch.float32
    with no_tf32_float64_context():
        z0 = z_t.detach().to(dtype=torch.float64)
        z1 = z_next.detach().to(dtype=torch.float64)
        u0 = a_t.detach().to(dtype=torch.float64)
        n, d_amb = z0.shape
        u0c = u0 - u0.mean(dim=0, keepdim=True)
        if include_bilinear_actions:
            z0c_raw = z0 - z0.mean(dim=0, keepdim=True)
            z_rms = torch.clamp(torch.sqrt(torch.mean(z0c_raw ** 2, dim=0, keepdim=True) + 1.0e-6), min=0.10)
            bilin = ((z0c_raw / z_rms).unsqueeze(-1) * u0c.unsqueeze(1)).reshape(n, -1) * 0.25
            u_aug = torch.cat([u0, torch.abs(u0c) * 0.30, bilin], dim=-1)
        else:
            u_aug = u0

        m_act = u_aug.shape[1]
        cap = d_amb if max_subspace_dim is None else max(1, min(d_amb, int(max_subspace_dim)))

        if not studentize_innovations:
            a_hat, b_hat, _ = estimate_linear_dynamics_ridge(z0, u_aug, z1, ridge=ridge)
            evals_asc, evecs_asc = compute_gramian_spectrum_fast(a_hat, b_hat, horizon=horizon)
            evals_desc = torch.flip(evals_asc, dims=[0])
            evecs_desc = torch.flip(evecs_asc, dims=[1])
            tot_e = torch.clamp(evals_desc.sum(), min=1.0e-12)
            above = int(((evals_desc[:cap] / tot_e) > (0.25 / float(d_amb))).sum().item())
            d_inf = max(1, min(cap, above))
            d_use = int(fixed_subspace_dim) if fixed_subspace_dim is not None else d_inf
            u_amb = _orthonormalize_polar(evecs_desc[:, :d_use])
            diag = SubspaceRankDiagnostics(
                inferred_rank=d_inf,
                ambient_dim=d_amb,
                mp_threshold=0.0,
                snr_eigenvalues_desc=tuple(float(v) for v in evals_desc.tolist()),
                directional_r2_adj_desc=tuple(1.0 for _ in range(d_amb)),
            )
            return u_amb.to(dtype=orig_dt), diag

        z0c = z0 - z0.mean(dim=0, keepdim=True)
        z1c = z1 - z1.mean(dim=0, keepdim=True)
        uac = u_aug - u_aug.mean(dim=0, keepdim=True)
        u_rms = torch.sqrt(torch.clamp((uac ** 2).mean(), min=1.0e-8))
        u_std = uac / u_rms

        # O(D)-invariant state-whitened OLS prevents high-variance persistent backgrounds or Noisy-TV
        # channels from dominating ridge regularization on small warm-up batches (fixes Bench A seed 53).
        cov_z = (z0c.T @ z0c) / float(max(1, n))
        ev_z, vc_z = torch.linalg.eigh(0.5 * (cov_z + cov_z.T))
        floor_z = max(float(quenched_var_floor), 1.0e-6, 1.0e-3 * float(ev_z.max().item()))
        mz_inv_sqrt = (vc_z * (1.0 / torch.sqrt(torch.clamp(ev_z, min=floor_z))).unsqueeze(0)) @ vc_z.T
        mz_sqrt = (vc_z * torch.sqrt(torch.clamp(ev_z, min=floor_z)).unsqueeze(0)) @ vc_z.T

        zw0 = z0c @ mz_inv_sqrt
        reg = torch.cat([zw0, u_std], dim=-1)
        gram = (reg.T @ reg) / float(max(1, n)) + float(ridge) * torch.eye(
            d_amb + m_act, device=z0.device, dtype=torch.float64
        )
        w_all = torch.linalg.solve(gram, (reg.T @ z1c) / float(max(1, n)))
        a_hat = w_all[:d_amb, :].T @ mz_inv_sqrt
        b_hat = w_all[d_amb:, :].T

        # Conditional action excitation ratio (1 - R^2_{u|z}) determines the OLS Variance Inflation Factor (VIF)
        # of B_hat when demonstrations follow a state-feedback policy a_t = pi(z_t) + eps.
        gram_zz = (zw0.T @ zw0) / float(max(1, n)) + float(ridge) * torch.eye(
            d_amb, device=z0.device, dtype=torch.float64
        )
        u_hat_from_z = zw0 @ torch.linalg.solve(gram_zz, (zw0.T @ u_std) / float(max(1, n)))
        u_cond_ratio = float(
            torch.clamp(
                ((u_std - u_hat_from_z) ** 2).mean() / torch.clamp((u_std ** 2).mean(), min=1.0e-8),
                min=0.05,
                max=1.0,
            ).item()
        )
        vif_action = 1.0 / u_cond_ratio

        resid = z1c - (z0c @ a_hat.T + u_std @ b_hat.T)
        cov_res = (resid.T @ resid) / float(max(1, n))
        cov_z1 = (z1c.T @ z1c) / float(max(1, n))
        ev_r, vc_r = torch.linalg.eigh(0.5 * (cov_res + cov_res.T))
        med_ev = float(torch.median(torch.clamp(ev_r, min=1.0e-8)).item())
        floor_ev = max(0.03 ** 2, min(0.08 ** 2, 0.05 * med_ev))
        m_prec = (vc_r * (1.0 / torch.sqrt(torch.clamp(ev_r, min=floor_ev))).unsqueeze(0)) @ vc_r.T

        # O(D)-invariant whitened spectral norm clamp prevents spurious bursty modes from blowing up A^H
        a_zw = mz_inv_sqrt @ a_hat @ mz_sqrt
        s_max = float(torch.linalg.svdvals(a_zw)[0].item())
        if s_max > 1.12:
            a_hat = a_hat * (1.12 / s_max)

        w_raw = torch.zeros((d_amb, d_amb), device=z0.device, dtype=torch.float64)
        cur = b_hat
        for _ in range(horizon):
            w_raw = w_raw + (cur @ cur.T)
            cur = a_hat @ cur
        w_snr = m_prec @ w_raw @ m_prec
        evals_asc, evecs_asc = torch.linalg.eigh(0.5 * (w_snr + w_snr.T))
        evals_desc = torch.flip(evals_asc, dims=[0])
        evecs_desc = torch.flip(evecs_asc, dims=[1])

        cand_dirs = m_prec @ evecs_desc
        cand_dirs = cand_dirs / torch.clamp(torch.linalg.norm(cand_dirs, dim=0, keepdim=True), min=1.0e-12)
        dof_scale = float(n) / max(float(n - d_amb - m_act), 8.0)
        res_var_dir = ((cand_dirs.T @ cov_res) * cand_dirs.T).sum(dim=-1) * dof_scale
        tot_var_dir = torch.clamp(((cand_dirs.T @ cov_z1) * cand_dirs.T).sum(dim=-1), min=1.0e-12)
        r2_adj_dir = 1.0 - (res_var_dir / tot_var_dir)

        m_prim = int(u0.shape[1])
        mp_base = ((1.0 + (float(d_amb) / max(float(n), 16.0)) ** 0.5) ** 2) * (
            float(m_prim) / max(float(n), 16.0)
        )
        mp_thresh = 3.2 * mp_base
        above_mp = int((evals_desc[:cap] > mp_thresh).sum().item())
        d_inf = max(1, min(cap, above_mp))
        for k in range(1, d_inf):
            ev_prev = float(evals_desc[k - 1].item())
            ev_cur = float(evals_desc[k].item())
            ev_top = float(evals_desc[0].item())
            standard_cliff = (
                k >= m_prim
                and ev_prev > 12.0 * mp_base
                and ev_cur < 9.5 * mp_base
                and ev_prev / max(ev_cur, 1.0e-8) > 5.0
                and float(r2_adj_dir[k].item()) < 0.75
            )
            # Persistent zero-action modes (A ~ 1, B = 0) accumulate H-step OLS Wishart noise (~H * VIF * mp_thresh)
            # despite high autoregressive R^2; a >120x spectral cliff below that VIF-adjusted edge rejects them cleanly.
            persistent_null_cliff = (
                k >= m_prim
                and ev_cur < 3.5 * float(horizon) * vif_action * mp_thresh
                and ev_cur < 0.005 * max(ev_top, 1.0e-8)
                and ev_prev / max(ev_cur, 1.0e-8) > 120.0
            )
            if standard_cliff or persistent_null_cliff:
                d_inf = k
                break

        d_use = int(fixed_subspace_dim) if fixed_subspace_dim is not None else d_inf
        u_amb, _ = torch.linalg.qr(m_prec @ evecs_desc[:, :d_use])

        diag = SubspaceRankDiagnostics(
            inferred_rank=d_inf,
            ambient_dim=d_amb,
            mp_threshold=float(mp_thresh),
            snr_eigenvalues_desc=tuple(float(v) for v in evals_desc.tolist()),
            directional_r2_adj_desc=tuple(float(v) for v in r2_adj_dir.tolist()),
        )
    return u_amb.to(dtype=orig_dt), diag


@torch.no_grad()
def infer_kalman_task_subspace(
    z_t: Tensor,
    a_t: Tensor,
    z_next: Tensor,
    *,
    obs_targets: Tensor | None = None,
    horizon: int = 5,
    ridge: float = 1.0e-3,
    obs_mp_safety: float = 1.30,
    obs_var_floor: float = 0.035,
    obs_quench_deadzone: bool = False,
    ctrl_quenched_var_floor: float = 1.0e-6,
    max_task_dim: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, KalmanSubspaceDiagnostics]:
    """Infer the Kalman minimal-realization task subspace `U_task = span(U_ctrl U U_obs)` (`v1.0.0`, Theorem 12).

    Combines:
      1. `U_ctrl [D, d_ctrl]` from the precision-studentized Controllability Gramian `W_SNR` (actuated joints).
      2. `U_obs [D, d_obs]` in `U_ctrl^perp` via `O(D)`- and `GL(d_rem)`-invariant canonical observability
         between whitened `q_t = z_c U_perp` and residualized `[a_t, s_{t+1} | s_t]`, thresholded at the
         Wachter / Marchenko-Pastur canonical-correlation null edge `((sqrt(d_rem) + sqrt(p_eff))^2) / N_eff`.
         Rescues pre-contact passive task objects (`B_z = 0` prior to grasp, e.g. resting ALOHA peg/socket)
         while strictly rejecting independent `ker W_H n ker O_H` background clutter.
    """
    orig_dt = z_t.dtype if z_t.dtype.is_floating_point else torch.float32
    u_ctrl, ctrl_diag = infer_controllable_subspace(
        z_t,
        a_t,
        z_next,
        horizon=horizon,
        ridge=ridge,
        max_subspace_dim=max_task_dim,
        quenched_var_floor=ctrl_quenched_var_floor,
    )
    d_amb = int(z_t.shape[1])
    d_ctrl = int(u_ctrl.shape[1])
    cap = d_amb if max_task_dim is None else max(d_ctrl, min(d_amb, int(max_task_dim)))

    if d_ctrl >= cap or d_ctrl >= d_amb:
        empty_obs = torch.zeros((d_amb, 0), device=z_t.device, dtype=orig_dt)
        k_diag = KalmanSubspaceDiagnostics(
            controllable_rank=d_ctrl,
            observable_rank=0,
            minimal_task_rank=d_ctrl,
            ambient_dim=d_amb,
            ctrl_mp_threshold=ctrl_diag.mp_threshold,
            obs_mp_threshold=1.0,
            obs_canonical_r2_desc=(),
            ctrl_snr_eigenvalues_desc=ctrl_diag.snr_eigenvalues_desc,
        )
        return u_ctrl.to(dtype=orig_dt), u_ctrl.to(dtype=orig_dt), empty_obs, k_diag

    with no_tf32_float64_context():
        z0 = z_t.detach().to(dtype=torch.float64)
        z1 = z_next.detach().to(dtype=torch.float64)
        u0 = a_t.detach().to(dtype=torch.float64)
        uc64 = u_ctrl.detach().to(dtype=torch.float64)
        n = int(z0.shape[0])
        d_rem = d_amb - d_ctrl

        u_full, _, _ = torch.linalg.svd(uc64, full_matrices=True)
        u_perp = u_full[:, d_ctrl:]  # [D, d_rem]

        z0c = z0 - z0.mean(dim=0, keepdim=True)
        z1c = z1 - z1.mean(dim=0, keepdim=True)
        u0c = u0 - u0.mean(dim=0, keepdim=True)

        s0 = z0c @ uc64
        s1 = z1c @ uc64
        q0 = z0c @ u_perp

        # 1) Policy/behavioral observability residual: [u_t, obs_targets] unexplained by actuated posture s_t
        if obs_targets is not None:
            ot64 = obs_targets.detach().to(device=z0.device, dtype=torch.float64)
            otc = ot64 - ot64.mean(dim=0, keepdim=True)
            behav_raw = torch.cat([u0c, otc], dim=-1)
        else:
            behav_raw = u0c
        gram_s = (s0.T @ s0) / float(max(1, n)) + 1.0e-3 * torch.eye(d_ctrl, device=z0.device, dtype=torch.float64)
        u_res = behav_raw - s0 @ torch.linalg.solve(gram_s, (s0.T @ behav_raw) / float(max(1, n)))
        # 2) Contact-coupling observability residual: s_{t+1} unexplained by (s_t, u_t)
        su0 = torch.cat([s0, u0c], dim=-1)
        gram_su = (su0.T @ su0) / float(max(1, n)) + 1.0e-3 * torch.eye(
            su0.shape[1], device=z0.device, dtype=torch.float64
        )
        s1_res = s1 - su0 @ torch.linalg.solve(gram_su, (su0.T @ s1) / float(max(1, n)))
        s1_tot_v = torch.clamp(s1.var(dim=0, unbiased=False), min=1.0e-8)
        s1_keep = (s1_res.var(dim=0, unbiased=False) / s1_tot_v) > 0.12
        y_res = torch.cat([u_res, s1_res[:, s1_keep]], dim=-1) if bool(s1_keep.any().item()) else u_res
        y_res = y_res - y_res.mean(dim=0, keepdim=True)

        cov_y = (y_res.T @ y_res) / float(max(1, n))
        ev_y, vc_y = torch.linalg.eigh(0.5 * (cov_y + cov_y.T))
        ev_y_max = float(ev_y.max().item()) if ev_y.numel() > 0 else 0.0
        active_y = ev_y > max(1.0e-6, 0.03 * ev_y_max)
        p_eff = int(active_y.sum().item())

        if p_eff == 0:
            empty_obs = torch.zeros((d_amb, 0), device=z_t.device, dtype=orig_dt)
            k_diag = KalmanSubspaceDiagnostics(
                controllable_rank=d_ctrl,
                observable_rank=0,
                minimal_task_rank=d_ctrl,
                ambient_dim=d_amb,
                ctrl_mp_threshold=ctrl_diag.mp_threshold,
                obs_mp_threshold=1.0,
                obs_canonical_r2_desc=tuple(0.0 for _ in range(d_rem)),
                ctrl_snr_eigenvalues_desc=ctrl_diag.snr_eigenvalues_desc,
            )
            return u_ctrl.to(dtype=orig_dt), u_ctrl.to(dtype=orig_dt), empty_obs, k_diag

        y_white = (y_res @ vc_y[:, active_y]) / torch.sqrt(torch.clamp(ev_y[active_y], min=1.0e-8)).unsqueeze(0)

        cov_q = (q0.T @ q0) / float(max(1, n))
        ev_q, vc_q = torch.linalg.eigh(0.5 * (cov_q + cov_q.T))
        floor_q = max(float(obs_var_floor), 0.015 * float(ev_q.max().item()))
        inv_sqrt_q = 1.0 / torch.sqrt(torch.clamp(ev_q, min=floor_q))
        if obs_quench_deadzone:
            # Continuous Lyapunov dead-zone psi(lam) = min(1, lam/floor_q) / sqrt(max(lam, floor_q)):
            # exact whitening for unquenched objects & high-variance clutter (lam >= floor_q), while
            # smoothly attenuating already-quenched null channels (lam -> 0) to stop finite-sample CCA drift.
            gate_q = torch.clamp(ev_q / max(floor_q, 1.0e-12), min=0.0, max=1.0)
            inv_sqrt_q = gate_q * inv_sqrt_q
        mq_inv_sqrt = (vc_q * inv_sqrt_q.unsqueeze(0)) @ vc_q.T
        q_white = q0 @ mq_inv_sqrt

        g_qy = (q_white.T @ y_white) / float(max(1, n))  # [d_rem, p_eff]
        o_snr = g_qy @ g_qy.T
        r2_asc, v_asc = torch.linalg.eigh(0.5 * (o_snr + o_snr.T))
        r2_desc = torch.clamp(torch.flip(r2_asc, dims=[0]), min=0.0, max=1.0)
        v_desc = torch.flip(v_asc, dims=[1])

        n_eff = max(float(n - d_ctrl), 20.0)
        mp_obs_base = ((math.sqrt(float(d_rem)) + math.sqrt(float(p_eff))) ** 2) / n_eff
        mp_obs_thresh = min(0.85, float(obs_mp_safety) * mp_obs_base)

        d_obs_raw = int((r2_desc > mp_obs_thresh).sum().item())
        d_obs = min(cap - d_ctrl, d_obs_raw)

        if d_obs == 0:
            empty_obs = torch.zeros((d_amb, 0), device=z_t.device, dtype=orig_dt)
            k_diag = KalmanSubspaceDiagnostics(
                controllable_rank=d_ctrl,
                observable_rank=0,
                minimal_task_rank=d_ctrl,
                ambient_dim=d_amb,
                ctrl_mp_threshold=ctrl_diag.mp_threshold,
                obs_mp_threshold=float(mp_obs_thresh),
                obs_canonical_r2_desc=tuple(float(v) for v in r2_desc.tolist()),
                ctrl_snr_eigenvalues_desc=ctrl_diag.snr_eigenvalues_desc,
            )
            return u_ctrl.to(dtype=orig_dt), u_ctrl.to(dtype=orig_dt), empty_obs, k_diag

        # GL(d_rem)-invariant precision pullback extracts clean object axes without high-variance clutter bleed
        q_dirs = mq_inv_sqrt @ v_desc[:, :d_obs]
        amb_obs_raw = u_perp @ q_dirs
        amb_obs_orth = amb_obs_raw - uc64 @ (uc64.T @ amb_obs_raw)
        u_obs_64, _ = torch.linalg.qr(amb_obs_orth)
        u_task_64, _ = torch.linalg.qr(torch.cat([uc64, u_obs_64], dim=1))

        k_diag = KalmanSubspaceDiagnostics(
            controllable_rank=d_ctrl,
            observable_rank=d_obs,
            minimal_task_rank=d_ctrl + d_obs,
            ambient_dim=d_amb,
            ctrl_mp_threshold=ctrl_diag.mp_threshold,
            obs_mp_threshold=float(mp_obs_thresh),
            obs_canonical_r2_desc=tuple(float(v) for v in r2_desc.tolist()),
            ctrl_snr_eigenvalues_desc=ctrl_diag.snr_eigenvalues_desc,
        )
    return (
        u_task_64.to(dtype=orig_dt),
        uc64.to(dtype=orig_dt),
        u_obs_64.to(dtype=orig_dt),
        k_diag,
    )


class ProcrustesSubspaceAnchor(nn.Module):
    """Tracks a gauge-continuous orthonormal Controllability-Gramian basis `U_ctrl in R^{D x d}`.

    Supports explicit `subspace_dim: int` or automatic `subspace_dim=None` rank inference from
    the Marchenko-Pastur precision-studentized SNR-Gramian (Theorem 11).
    """

    def __init__(
        self,
        ambient_dim: int,
        subspace_dim: int | None = None,
        *,
        max_subspace_dim: int | None = None,
        horizon: int = 5,
        ema_momentum: float = 0.20,
        ridge: float = 1.0e-3,
    ) -> None:
        super().__init__()
        self.ambient_dim = int(ambient_dim)
        self.auto_subspace = subspace_dim is None
        if subspace_dim is not None:
            if subspace_dim <= 0 or subspace_dim > self.ambient_dim:
                raise ValueError(
                    f"subspace_dim={subspace_dim} must satisfy 1 <= subspace_dim <= ambient_dim={self.ambient_dim}."
                )
            cap = int(subspace_dim)
            init_active = int(subspace_dim)
            locked = True
        else:
            cap = (
                self.ambient_dim
                if max_subspace_dim is None
                else min(self.ambient_dim, int(max_subspace_dim))
            )
            if cap <= 0:
                raise ValueError(f"max_subspace_dim={max_subspace_dim} must be >= 1.")
            init_active = cap
            locked = False

        self.max_subspace_dim = cap
        self.horizon = int(horizon)
        self.ema_momentum = float(ema_momentum)
        self.ridge = float(ridge)

        init_u = torch.eye(self.ambient_dim, self.max_subspace_dim, dtype=torch.float32)
        self.register_buffer("_u_storage", init_u)
        self.register_buffer("active_dim_buf", torch.tensor(init_active, dtype=torch.long))
        self.register_buffer("rank_locked", torch.tensor(locked, dtype=torch.bool))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))
        self.last_drift_frob: float = 0.0
        self.last_rank_diagnostics: SubspaceRankDiagnostics | None = None
        self.basis_version: int = 0

    @property
    def subspace_dim(self) -> int:
        return int(self.active_dim_buf.item())

    @property
    def u_basis(self) -> Tensor:
        return self._u_storage[:, : self.subspace_dim]

    @torch.no_grad()
    def update_from_gramian_basis(self, u_raw_top: Tensor) -> tuple[Tensor, float]:
        """Align raw top-`d` Gramian eigenvectors `[D, d]` via Procrustes and apply Stiefel EMA."""
        u_dev = u_raw_top.to(device=self._u_storage.device, dtype=torch.float32)
        d_in = int(u_dev.shape[1])
        if d_in <= 0 or d_in > self.max_subspace_dim:
            raise ValueError(
                f"Candidate basis dim {d_in} exceeds anchor capacity {self.max_subspace_dim}."
            )
        if self.auto_subspace and not bool(self.rank_locked.item()):
            self.active_dim_buf.fill_(d_in)
            self.rank_locked.fill_(True)
            self.initialized.fill_(False)
        elif d_in != self.subspace_dim:
            raise ValueError(
                f"Expected basis shape [{self.ambient_dim}, {self.subspace_dim}], got {tuple(u_dev.shape)}."
            )

        d_cur = self.subspace_dim
        u_ortho = _orthonormalize_polar(u_dev)
        if not bool(self.initialized.item()):
            self._u_storage[:, :d_cur].copy_(u_ortho)
            self.initialized.fill_(True)
            self.last_drift_frob = 0.0
            self.basis_version += 1
            return self.u_basis, 0.0

        u_aligned, drift = align_subspace_procrustes(u_ortho, self.u_basis)
        blended = (1.0 - self.ema_momentum) * self.u_basis + self.ema_momentum * u_aligned
        self._u_storage[:, :d_cur].copy_(_orthonormalize_polar(blended))
        self.last_drift_frob = drift
        self.basis_version += 1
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
        """Estimate `U_ctrl` (and controllable rank `d` when `subspace_dim=None`), then Procrustes-anchor."""
        fixed_d = self.subspace_dim if bool(self.rank_locked.item()) else None
        u_top, rank_diag = infer_controllable_subspace(
            z_t,
            a_t,
            z_next,
            horizon=self.horizon,
            ridge=self.ridge,
            max_subspace_dim=self.max_subspace_dim,
            fixed_subspace_dim=fixed_d,
            studentize_innovations=studentize_innovations,
            include_bilinear_actions=include_bilinear_actions,
        )
        self.last_rank_diagnostics = rank_diag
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
        ang = tau.to(dtype=torch.float32) * self.freqs.to(device=tau.device).unsqueeze(0)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class GramianSubspaceFlowPredictor(nn.Module):
    """Conditional Rectified Flow Matching restricted strictly to the `d`-dim Controllability-Gramian subspace.

    Supports explicit `subspace_dim: int` or automatic `subspace_dim=None` rank discovery on first
    transition batch (compatible with optimizers created prior to the first forward/loss call).
    """

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        subspace_dim: int | None = None,
        *,
        max_subspace_dim: int | None = None,
        hidden_dim: int = 96,
        horizon: int = 5,
        ema_momentum: float = 0.20,
        ridge: float = 1.0e-3,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        cap_default = (
            None
            if subspace_dim is not None
            else (
                max_subspace_dim
                if max_subspace_dim is not None
                else min(self.latent_dim, max(8, 2 * self.action_dim + 2))
            )
        )
        self.anchor = ProcrustesSubspaceAnchor(
            ambient_dim=self.latent_dim,
            subspace_dim=subspace_dim,
            max_subspace_dim=cap_default,
            horizon=horizon,
            ema_momentum=ema_momentum,
            ridge=ridge,
        )
        self._cap_dim = self.anchor.max_subspace_dim
        self.time_embed = _FourierTimeEmbed(half_dim=8)  # 16D
        in_features = self._cap_dim + 16 + self._cap_dim + self.action_dim
        self.x1_net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self._cap_dim),
        )
        self.register_buffer("delta_rms", torch.ones(1, self._cap_dim, dtype=torch.float32))
        self.register_buffer("rms_initialized", torch.tensor(False, dtype=torch.bool))

    @property
    def subspace_dim(self) -> int:
        return self.anchor.subspace_dim

    def _pad_to_cap(self, x: Tensor) -> Tensor:
        rem = self._cap_dim - x.shape[-1]
        return x if rem == 0 else F.pad(x, (0, rem))

    def _predict_x1(self, x_tau: Tensor, tau: Tensor, s_t: Tensor, a_t: Tensor) -> Tensor:
        d_cur = self.subspace_dim
        t_emb = self.time_embed(tau)
        inp = torch.cat(
            [
                self._pad_to_cap(x_tau.to(dtype=torch.float32)),
                t_emb,
                self._pad_to_cap(s_t.to(dtype=torch.float32)),
                a_t.to(dtype=torch.float32),
            ],
            dim=-1,
        )
        return self.x1_net(inp)[:, :d_cur]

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

        d_cur = self.subspace_dim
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
                    self.delta_rms[:, :d_cur].copy_(batch_rms)
                    self.rms_initialized.fill_(True)
                else:
                    self.delta_rms[:, :d_cur].lerp_(batch_rms, 0.10)

            scale = self.delta_rms[:, :d_cur].to(device=z0.device, dtype=torch.float32)
            delta_norm = delta_s / scale

            bsz = z0.shape[0]
            tau = torch.rand((bsz, 1), generator=generator, device=z0.device, dtype=torch.float32)
            eps = torch.randn((bsz, d_cur), generator=generator, device=z0.device, dtype=torch.float32)

            x_tau = (1.0 - tau) * eps + tau * delta_norm
            x1_pred = self._predict_x1(x_tau, tau, s_t, u0)
            weights = 0.25 + 2.0 * (tau ** 2)
            loss = torch.mean(weights * ((x1_pred - delta_norm) ** 2))

        if return_diagnostics:
            diag = SubspaceFlowDiagnostics(
                loss_flow=float(loss.detach().item()),
                procrustes_drift_frob=self.anchor.last_drift_frob,
                subspace_dim=d_cur,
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
        d_cur = self.subspace_dim
        orig_dt = z_t.dtype if z_t.dtype.is_floating_point else torch.float32
        with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
            z0 = z_t.to(dtype=torch.float32)
            u0 = a_t.to(dtype=torch.float32)
            bsz = z0.shape[0]
            s_t = self.anchor.project(z0)

            if noise is not None:
                x = noise.to(device=z0.device, dtype=torch.float32)[:, :d_cur]
            else:
                x = torch.randn((bsz, d_cur), generator=generator, device=z0.device, dtype=torch.float32)

            dt = 1.0 / float(num_steps)
            for k in range(num_steps):
                t0 = torch.full((bsz, 1), k * dt, device=z0.device, dtype=torch.float32)
                t1 = torch.full((bsz, 1), (k + 1) * dt, device=z0.device, dtype=torch.float32)
                v0 = self._velocity(x, t0, s_t, u0)
                x_euler = x + dt * v0
                v1 = self._velocity(x_euler, t1, s_t, u0)
                x = x + 0.5 * dt * (v0 + v1)

            scale = self.delta_rms[:, :d_cur].to(device=z0.device, dtype=torch.float32)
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
        d_cur = self.subspace_dim
        bsz = z_t.shape[0]
        half = (num_branches + 1) // 2
        eps_half = torch.randn(
            (bsz, half, d_cur),
            generator=generator,
            device=z_t.device,
            dtype=torch.float32,
        )
        eps_all = torch.cat([eps_half, -eps_half], dim=1)[:, :num_branches, :]
        z_rep = z_t.unsqueeze(1).expand(bsz, num_branches, self.latent_dim).reshape(bsz * num_branches, self.latent_dim)
        a_rep = a_t.unsqueeze(1).expand(bsz, num_branches, self.action_dim).reshape(bsz * num_branches, self.action_dim)
        out = self.sample_next(z_rep, a_rep, num_steps=num_steps, noise=eps_all.reshape(bsz * num_branches, d_cur))
        return out.reshape(bsz, num_branches, self.latent_dim)

    def forward(self, z_t: Tensor, a_t: Tensor) -> Tensor:
        """Zero-noise deterministic mean trajectory (`eps = 0`) for drop-in predictor compatibility."""
        zero_noise = torch.zeros((z_t.shape[0], self.subspace_dim), device=z_t.device, dtype=torch.float32)
        return self.sample_next(z_t, a_t, num_steps=6, noise=zero_noise)
