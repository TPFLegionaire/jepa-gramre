"""Gramian Subspace Flow & Automatic Subspace Identification (`v0.6.0` through `v1.1.0`):
Multimodal conditional Flow Matching restricted strictly to the Controllability-Gramian subspace
`U_ctrl`, with orthogonal Procrustes gauge anchoring, automatic Marchenko-Pastur controllable rank
inference (`v0.8.0`), Kalman controllability-observability minimal realization (`v1.0.0`), and
Contact-Transitive Controllability + holonomic ego-shadow Hankel unmixing (`v1.1.0`).

Resolves:
  - `C04` deterministic L2 symmetric-contact bifurcation dead-zone (Theorem 9,
    `lean/SubspaceFlowStatement.lean`).
  - Automatic `subspace_dim=None` controllable rank identification under dense `O(D)` mixing and
    localized Noisy-TV bursts (Theorem 11, `lean/AutoRankStatement.lean`).
"""

from __future__ import annotations

from collections.abc import Callable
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
class ContactTransitiveDiagnostics:
    """Telemetry returned by `infer_contact_transitive_subspace` (`v1.1.0`, Theorem 13)."""

    controllable_rank: int
    contact_transitive_rank: int
    precontact_observable_rank: int
    world_rank: int
    holonomic_shadow_pruned_rank: int
    ambient_dim: int
    ctrl_mp_threshold: float
    fisher_wachter_threshold: float
    impulse_cca_threshold: float
    fisher_contact_ratios_desc: tuple[float, ...]
    impulse_cca_r2_desc: tuple[float, ...]
    ctrl_snr_eigenvalues_desc: tuple[float, ...] = ()


@dataclass(frozen=True)
class SubspaceFlowDiagnostics:
    """Structured telemetry emitted by `GramianSubspaceFlowPredictor`."""

    loss_flow: float
    procrustes_drift_frob: float
    subspace_dim: int
    ambient_dim: int
    mean_delta_rms: float


@dataclass(frozen=True)
class DualResidualDiagnostics:
    """Structured telemetry for `ORAG + PRAG` dual-residual action grounding (`v1.6.0`, Theorem 18 Part 2)."""

    loss_total: float
    loss_orag: float
    loss_prag: float
    prag_weight: float
    subspace_projected: bool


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
    resid_var_floor: float | None = None,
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
        if resid_var_floor is not None:
            floor_ev = max(float(resid_var_floor), 1.0e-7)
        else:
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
        raw_res_dir = ((cand_dirs.T @ cov_res) * cand_dirs.T).sum(dim=-1)
        res_var_dir = raw_res_dir * dof_scale
        tot_var_dir = torch.clamp(((cand_dirs.T @ cov_z1) * cand_dirs.T).sum(dim=-1), min=1.0e-12)
        r2_adj_dir = 1.0 - (res_var_dir / tot_var_dir)

        # Scale-invariant 1-step conditional action partial R^2 protects 1:50 fine gripper joints whose
        # innovation variance lies below floor_ev (0.03^2) while still flagging zero-action/foreshortened modes.
        u_perp_z = u_std - u_hat_from_z
        act_sig_dir = (((u_perp_z @ b_hat.T) @ cand_dirs).square()).mean(dim=0)
        act_partial_r2 = act_sig_dir / torch.clamp(act_sig_dir + raw_res_dir, min=1.0e-12)

        m_prim = int(u0.shape[1])
        act_r2_null_edge = max(0.06, 3.2 * float(m_prim) / max(float(n), 16.0))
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
            # Persistent zero-action modes (A ~ 1, B = 0) or foreshortened optical-axis actions (k < m_prim)
            # accumulate H-step OLS Wishart noise (~H * VIF * mp_thresh) despite high autoregressive R^2;
            # requiring low scale-invariant 1-step conditional action partial R^2 protects 1:50 fine gripper joints.
            persistent_null_cliff = (
                ev_cur < 3.5 * float(horizon) * vif_action * mp_thresh
                and ev_cur < 0.005 * max(ev_top, 1.0e-8)
                and ev_prev / max(ev_cur, 1.0e-8) > 8.0
                and float(act_partial_r2[k].item()) < act_r2_null_edge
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
        z_max_var = float(z0c.square().mean(dim=0).amax().item()) if z0c.numel() > 0 else 1.0
        eff_obs_floor = float(obs_var_floor) * min(1.0, max(z_max_var, 1.0e-4))
        floor_q = max(eff_obs_floor, 0.015 * float(ev_q.max().item()))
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


def _build_od_ego_poly(
    s: Tensor,
    *,
    include_linear: bool = True,
    min_samples_per_col: int = 4,
) -> Tensor:
    """Build centered `O(d)`-equivariant polynomial basis of `s [N, d]` (linear + full degree-2 + radial cubic).

    Automatically gates higher-degree features on small minibatches (`N < min_samples_per_col * n_cols`)
    to prevent finite-sample regression overfitting while preserving exact `O(d)` span invariance.
    """
    n, d = int(s.shape[0]), int(s.shape[1])
    if d == 0:
        return torch.zeros((n, 0), device=s.device, dtype=s.dtype)
    sc = s - s.mean(dim=0, keepdim=True)
    n_quad = (d * (d + 1)) // 2
    feats: list[Tensor] = []
    if include_linear:
        feats.append(sc)
    if n >= max(32, min_samples_per_col * ((d if include_linear else 0) + n_quad)):
        quads = [sc[:, i : i + 1] * sc[:, j : j + 1] for i in range(d) for j in range(i, d)]
        feats.extend(quads)
        if n >= max(64, min_samples_per_col * ((d if include_linear else 0) + n_quad + d)):
            rad_cubic = sc * (sc ** 2).sum(dim=-1, keepdim=True)
            feats.append(rad_cubic)
    elif not include_linear:
        # Small-batch fallback for nonlinear-only features: centered radial norm-squared ||s||^2
        feats.append((sc ** 2).sum(dim=-1, keepdim=True))
    out = torch.cat(feats, dim=-1)
    return out - out.mean(dim=0, keepdim=True)


def _orthonormal_cols_sign_canonical(mat: Tensor) -> Tensor:
    """Orthonormalize full-column-rank `[D, k]` via QR with positive `R` diagonal so `QR(Q^T A) = Q^T QR(A)`."""
    if mat.shape[1] == 0:
        return mat
    q_mat, r_mat = torch.linalg.qr(mat)
    diag_r = torch.diagonal(r_mat)
    signs = torch.where(diag_r >= 0.0, torch.ones_like(diag_r), -torch.ones_like(diag_r))
    return q_mat * signs.unsqueeze(0)


@torch.no_grad()
def infer_contact_transitive_subspace(
    z_t: Tensor,
    a_t: Tensor,
    z_next: Tensor,
    *,
    obs_targets: Tensor | None = None,
    horizon: int = 5,
    ridge: float = 1.0e-3,
    free_space_quantile: float = 0.68,
    event_score_threshold: float = 3.2,
    fisher_wachter_safety: float = 1.35,
    impulse_cca_safety: float = 1.65,
    min_free_persistence_r2: float = 0.25,
    min_contact_event_fraction: float = 0.015,
    include_precontact_observability: bool = True,
    obs_mp_safety: float = 1.30,
    ctc_quench_deadzone: bool = False,
    ctc_state_var_floor: float = 0.03,
    ctrl_quenched_var_floor: float = 0.05,
    max_world_dim: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, ContactTransitiveDiagnostics]:
    """Infer the Contact-Transitive World Subspace `U_world = span(U_ctrl U U_ctc U U_obs)` (`v1.1.0`, Theorem 13).

    Solves the two fundamental failure modes of reward-free / random-play JEPA world models:
      1. **Holonomic Ego-Shadow & Wrist-Camera Immunity**: Unmixes instantaneous nonlinear slaves of
         actuated posture `psi(s_ego)` (cast shadows, specular reflections, rigid wrist-camera background
         shifts) from true dynamical controllable states (including underactuated velocity + integrated
         position) via `O(D)`-invariant `H`-step Controllability-Gramian shear cancellation on quiet
         free-space transitions and causal Hankel memory verification.
      2. **Sparse Contact-Transitive Object Discovery (`~3-10%` undirected collisions, zero rewards)**:
         Identifies passive multi-object states (`B_z = 0` on `>90%` of frames, zero goal-policy coupling)
         via 3-pass `GL(d_rem)`-invariant IRLS Free-Space Innovation Precision `M_F`, Fisher-Wachter
         contact-to-free innovation ratio `F_CTC = M_F Cov_E(dq_clean) M_F`, full-sample Canonical
         Actuator-Impulse Unmixing (`CCA` against `[a_t, ds_t, r_act, s_t x a_t, (s_t otimes s_t) x a_t]`),
         and free-space state persistence, rejecting `25x` slow wallpaper, `25x` Gaussian Noisy-TV, and
         `5%` non-Gaussian bursty Noisy-TV scene cuts identically for Newtonian recoil and zero-recoil arms.
    """
    orig_dt = z_t.dtype if z_t.dtype.is_floating_point else torch.float32
    if not (math.isfinite(min_contact_event_fraction) and 0.0 <= float(min_contact_event_fraction) < 1.0):
        raise ValueError(
            f"min_contact_event_fraction must be finite in [0.0, 1.0), got {min_contact_event_fraction!r}."
        )
    # Deduplicate exact repeated transitions (e.g. from replacement-sampled SGD minibatches or rolling FIFO windows)
    # before estimating precision-studentized dynamics and trimmed Free-Space quantiles.
    if int(z_t.shape[0]) >= 64 and int(z_t.shape[1]) >= 1:
        with no_tf32_float64_context():
            z0_fp = z_t.detach().to(dtype=torch.float64)
            u0_fp = a_t.detach().to(dtype=torch.float64)
            z1_fp = z_next.detach().to(dtype=torch.float64)
            fp = (
                (z0_fp ** 2).sum(dim=-1) * 1.13173
                + (u0_fp ** 2).sum(dim=-1) * 2.71828
                + (z1_fp ** 2).sum(dim=-1) * 3.14159
                + (z0_fp * z1_fp).sum(dim=-1) * 1.61803
            )
            _, perm = torch.sort(fp)
            p0, p1 = perm[:-1], perm[1:]
            row_diff_sq = (
                ((z0_fp[p1] - z0_fp[p0]) ** 2).sum(dim=-1)
                + ((u0_fp[p1] - u0_fp[p0]) ** 2).sum(dim=-1)
                + ((z1_fp[p1] - z1_fp[p0]) ** 2).sum(dim=-1)
            )
            uniq_sorted = torch.cat(
                [
                    torch.ones((1,), device=z_t.device, dtype=torch.bool),
                    row_diff_sq > 1.0e-20,
                ],
                dim=0,
            )
            if not bool(uniq_sorted.all().item()) and int(uniq_sorted.sum().item()) >= 48:
                keep_idx = perm[uniq_sorted]
                z_t = z_t[keep_idx]
                a_t = a_t[keep_idx]
                z_next = z_next[keep_idx]
                if obs_targets is not None:
                    obs_targets = obs_targets[keep_idx]

    u_ctrl_init, ctrl_diag = infer_controllable_subspace(
        z_t,
        a_t,
        z_next,
        horizon=horizon,
        ridge=ridge,
        max_subspace_dim=max_world_dim,
        quenched_var_floor=ctrl_quenched_var_floor,
    )
    d_amb = int(z_t.shape[1])
    d_init = int(u_ctrl_init.shape[1])
    cap = d_amb if max_world_dim is None else max(1, min(d_amb, int(max_world_dim)))

    if d_init >= d_amb or int(z_t.shape[0]) < 24:
        d_use = min(d_init, cap)
        uc_out = u_ctrl_init[:, :d_use].to(dtype=orig_dt)
        empty_p = torch.zeros((d_amb, 0), device=z_t.device, dtype=orig_dt)
        diag_triv = ContactTransitiveDiagnostics(
            controllable_rank=d_use,
            contact_transitive_rank=0,
            precontact_observable_rank=0,
            world_rank=d_use,
            holonomic_shadow_pruned_rank=0,
            ambient_dim=d_amb,
            ctrl_mp_threshold=ctrl_diag.mp_threshold,
            fisher_wachter_threshold=1.0,
            impulse_cca_threshold=1.0,
            fisher_contact_ratios_desc=(),
            impulse_cca_r2_desc=(),
            ctrl_snr_eigenvalues_desc=ctrl_diag.snr_eigenvalues_desc,
        )
        return uc_out, uc_out, empty_p, diag_triv

    with no_tf32_float64_context():
        z0 = z_t.detach().to(dtype=torch.float64)
        z1 = z_next.detach().to(dtype=torch.float64)
        u0 = a_t.detach().to(dtype=torch.float64)
        uc0 = _orthonormal_cols_sign_canonical(u_ctrl_init.detach().to(dtype=torch.float64))
        n = int(z0.shape[0])
        m_act = int(u0.shape[1])

        z0c = z0 - z0.mean(dim=0, keepdim=True)
        z1c = z1 - z1.mean(dim=0, keepdim=True)
        u0c = u0 - u0.mean(dim=0, keepdim=True)

        # Step 1: Detect nonlinear holonomic shadow directions in uc0^perp and unmix span(uc0, u_holo)
        uf0, _, _ = torch.linalg.svd(uc0, full_matrices=True)
        up0 = uf0[:, d_init:]
        s_init = z0c @ uc0
        nl_s = _build_od_ego_poly(s_init, include_linear=False)
        q_init = z0c @ up0

        cov_qi = (q_init.T @ q_init) / float(n)
        ev_qi, vc_qi = torch.linalg.eigh(0.5 * (cov_qi + cov_qi.T))
        qi_floor = (
            max(float(ctc_state_var_floor), 1.0e-5)
            if ctc_quench_deadzone
            else max(1.0e-5, 1.0e-5 * float(ev_qi.max().item()))
        )
        act_qi = ev_qi > qi_floor
        cov_nl = (nl_s.T @ nl_s) / float(n)
        ev_nl, vc_nl = torch.linalg.eigh(0.5 * (cov_nl + cov_nl.T))
        ev_nl_max = float(ev_nl.max().item()) if ev_nl.numel() > 0 else 0.0
        act_nl = ev_nl > max(1.0e-6, 0.01 * ev_nl_max)

        n_holo = 0
        if bool(act_qi.any().item()) and bool(act_nl.any().item()) and n >= 48:
            m_qi_sub = vc_qi[:, act_qi] / torch.sqrt(torch.clamp(ev_qi[act_qi], min=1.0e-8)).unsqueeze(0)
            qi_w = q_init @ m_qi_sub
            nl_w = (nl_s @ vc_nl[:, act_nl]) / torch.sqrt(torch.clamp(ev_nl[act_nl], min=1.0e-8)).unsqueeze(0)
            g_holo = (qi_w.T @ nl_w) / float(n)
            h_mat = g_holo @ g_holo.T
            r2_h, vh = torch.linalg.eigh(0.5 * (h_mat + h_mat.T))
            r2_h_desc = torch.flip(r2_h, dims=[0])
            vh_desc = torch.flip(vh, dims=[1])
            p_qi = float(int(act_qi.sum().item()))
            q_nl = float(int(act_nl.sum().item()))
            mp_holo = 1.65 * (((math.sqrt(p_qi) + math.sqrt(q_nl)) ** 2) / float(n))
            n_holo = min(2 * d_init, int((r2_h_desc > mp_holo).sum().item()))

        if n_holo > 0:
            u_holo = _orthonormal_cols_sign_canonical(up0 @ (m_qi_sub @ vh_desc[:, :n_holo]))
            u_joint = _orthonormal_cols_sign_canonical(torch.cat([uc0, u_holo], dim=1))
        else:
            u_joint = uc0

        d_j = int(u_joint.shape[1])
        u_rms = torch.sqrt(torch.clamp((u0c ** 2).mean(), min=1.0e-8))
        u_std = u0c / u_rms

        def _unmix_joint_gramian(mask: Tensor | None) -> tuple[Tensor, Tensor]:
            sj0 = (z0c @ u_joint) if mask is None else (z0c @ u_joint)[mask]
            sj1 = (z1c @ u_joint) if mask is None else (z1c @ u_joint)[mask]
            us = u_std if mask is None else u_std[mask]
            n_sub = max(1, int(sj0.shape[0]))
            sj0 = sj0 - sj0.mean(dim=0, keepdim=True)
            sj1 = sj1 - sj1.mean(dim=0, keepdim=True)
            us = us - us.mean(dim=0, keepdim=True)
            reg_j = torch.cat([sj0, us], dim=-1)
            g_j = (reg_j.T @ reg_j) / float(n_sub) + 1.0e-5 * torch.eye(
                reg_j.shape[1], device=z0.device, dtype=torch.float64
            )
            w_j = torch.linalg.solve(g_j, (reg_j.T @ sj1) / float(n_sub))
            a_j = w_j[:d_j, :].T
            b_j = w_j[d_j:, :].T
            res_j = sj1 - reg_j @ w_j
            cov_rj = (res_j.T @ res_j) / float(n_sub) + 1.0e-6 * torch.eye(
                d_j, device=z0.device, dtype=torch.float64
            )
            ev_rj, vc_rj = torch.linalg.eigh(0.5 * (cov_rj + cov_rj.T))
            mr_j = (vc_rj * (1.0 / torch.sqrt(torch.clamp(ev_rj, min=1.0e-7))).unsqueeze(0)) @ vc_rj.T
            w_hj = torch.zeros((d_j, d_j), device=z0.device, dtype=torch.float64)
            cur_j = b_j
            for _ in range(max(1, int(horizon))):
                w_hj = w_hj + (cur_j @ cur_j.T)
                cur_j = a_j @ cur_j
            w_snr_j = mr_j @ w_hj @ mr_j
            ev_lj, vc_lj = torch.linalg.eigh(0.5 * (w_snr_j + w_snr_j.T))
            ev_lj_desc = torch.flip(ev_lj, dims=[0])
            v_unmix = mr_j @ torch.flip(vc_lj, dims=[1])
            return _orthonormal_cols_sign_canonical(u_joint @ v_unmix), ev_lj_desc

        holo_pruned = n_holo
        if (d_j > d_init or d_j > m_act) and n >= 48:
            u_unmixed, ev_lj_desc = _unmix_joint_gramian(None)
            su0_all = z0c @ u_unmixed
            su1_all = z1c @ u_unmixed
            min_prim = min(m_act, d_init)
            keep_c = list(range(min_prim))
            top_act_snr = max(float(ev_lj_desc[0].item()), 1.0e-8)
            for j in range(min_prim, min(d_j, d_init)):
                if float(ev_lj_desc[j].item()) < 0.008 * top_act_snr:
                    holo_pruned += 1
                    continue
                s_prev0 = su0_all[:, keep_c]
                s_prev1 = su1_all[:, keep_c]
                phi_p = torch.cat(
                    [_build_od_ego_poly(s_prev0), _build_od_ego_poly(s_prev1), u0c],
                    dim=-1,
                )
                g_p = (phi_p.T @ phi_p) / float(n) + 1.0e-4 * torch.eye(
                    phi_p.shape[1], device=z0.device, dtype=torch.float64
                )
                c0 = su0_all[:, j : j + 1]
                c1 = su1_all[:, j : j + 1]
                c0_r = c0 - phi_p @ torch.linalg.solve(g_p, (phi_p.T @ c0) / float(n))
                c1_r = c1 - phi_p @ torch.linalg.solve(g_p, (phi_p.T @ c1) / float(n))
                den = float(torch.sqrt((c0_r ** 2).sum() * (c1_r ** 2).sum()).item()) + 1.0e-12
                hk_r2 = (float((c0_r * c1_r).sum().item()) / den) ** 2
                unexp = float(c1_r.var(unbiased=False).item() / (c1.var(unbiased=False).item() + 1.0e-12))
                if hk_r2 > 0.20 and unexp > 0.12:
                    keep_c.append(j)
                else:
                    holo_pruned += 1
            uc = _orthonormal_cols_sign_canonical(u_unmixed[:, keep_c[:cap]])
        else:
            uc = uc0[:, : min(d_init, cap)]

        d_ctrl = int(uc.shape[1])
        if d_ctrl >= cap or d_ctrl >= d_amb:
            empty_p = torch.zeros((d_amb, 0), device=z_t.device, dtype=orig_dt)
            diag_cap = ContactTransitiveDiagnostics(
                controllable_rank=d_ctrl,
                contact_transitive_rank=0,
                precontact_observable_rank=0,
                world_rank=d_ctrl,
                holonomic_shadow_pruned_rank=holo_pruned,
                ambient_dim=d_amb,
                ctrl_mp_threshold=ctrl_diag.mp_threshold,
                fisher_wachter_threshold=1.0,
                impulse_cca_threshold=1.0,
                fisher_contact_ratios_desc=(),
                impulse_cca_r2_desc=(),
                ctrl_snr_eigenvalues_desc=ctrl_diag.snr_eigenvalues_desc,
            )
            return uc.to(dtype=orig_dt), uc.to(dtype=orig_dt), empty_p, diag_cap

        u_full, _, _ = torch.linalg.svd(uc, full_matrices=True)
        u_perp_all = u_full[:, d_ctrl:]

        # Lyapunov dead-zone gate on already-quenched state channels during iterative SGD regularization
        q0_raw = z0c @ u_perp_all
        if ctc_quench_deadzone:
            cov_q_state = (q0_raw.T @ q0_raw) / float(n)
            ev_qs, vc_qs = torch.linalg.eigh(0.5 * (cov_q_state + cov_q_state.T))
            act_qs = ev_qs > float(ctc_state_var_floor)
            u_perp = _orthonormal_cols_sign_canonical(u_perp_all @ vc_qs[:, act_qs]) if bool(act_qs.any().item()) else u_perp_all[:, :0]
        else:
            u_perp = u_perp_all

        d_rem = int(u_perp.shape[1])
        if d_rem == 0:
            empty_p = torch.zeros((d_amb, 0), device=z_t.device, dtype=orig_dt)
            diag_empty = ContactTransitiveDiagnostics(
                controllable_rank=d_ctrl,
                contact_transitive_rank=0,
                precontact_observable_rank=0,
                world_rank=d_ctrl,
                holonomic_shadow_pruned_rank=holo_pruned,
                ambient_dim=d_amb,
                ctrl_mp_threshold=ctrl_diag.mp_threshold,
                fisher_wachter_threshold=1.0,
                impulse_cca_threshold=1.0,
                fisher_contact_ratios_desc=(),
                impulse_cca_r2_desc=(),
                ctrl_snr_eigenvalues_desc=ctrl_diag.snr_eigenvalues_desc,
            )
            return uc.to(dtype=orig_dt), uc.to(dtype=orig_dt), empty_p, diag_empty

        # Step 2: 3-Pass GL(d_rem)-Invariant IRLS Trimmed Free-Space Mask F vs Sparse Contact Events E
        def _eval_free_space_residuals(
            uc_cur: Tensor,
            up_cur: Tensor,
            mask_cur: Tensor,
        ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
            s0_c = z0c @ uc_cur
            s1_c = z1c @ uc_cur
            q0_c_raw = z0c @ up_cur
            q1_c_raw = z1c @ up_cur
            dq_c = q1_c_raw - q0_c_raw
            ps0 = _build_od_ego_poly(s0_c)
            ps1 = _build_od_ego_poly(s1_c)
            ppair = torch.cat([ps0, ps1, u0c], dim=-1)
            su_p = _build_od_ego_poly(torch.cat([s0_c, u0c], dim=-1))

            nf_c = max(16, int(mask_cur.sum().item()))
            su_f = su_p[mask_cur]
            g_suf = (su_f.T @ su_f) / float(nf_c) + 1.0e-4 * torch.eye(
                su_p.shape[1], device=z0.device, dtype=torch.float64
            )
            r_act_c = s1_c - su_p @ torch.linalg.solve(g_suf, (su_f.T @ s1_c[mask_cur]) / float(nf_c))
            cov_rf = (r_act_c[mask_cur].T @ r_act_c[mask_cur]) / float(nf_c) + 1.0e-6 * torch.eye(
                int(uc_cur.shape[1]), device=z0.device, dtype=torch.float64
            )
            chi2_a = (r_act_c * torch.linalg.solve(cov_rf, r_act_c.T).T).sum(dim=-1)

            pp_f = ppair[mask_cur]
            g_ppf = (pp_f.T @ pp_f) / float(nf_c) + 1.0e-4 * torch.eye(
                ppair.shape[1], device=z0.device, dtype=torch.float64
            )
            dq_cl = dq_c - ppair @ torch.linalg.solve(g_ppf, (pp_f.T @ dq_c[mask_cur]) / float(nf_c))
            dq_f = dq_cl[mask_cur] - dq_cl[mask_cur].mean(dim=0, keepdim=True)
            cov_f = (dq_f.T @ dq_f) / float(nf_c)
            ev_f, vc_f = torch.linalg.eigh(0.5 * (cov_f + cov_f.T))
            fl_f = max(1.0e-7, 1.0e-6 * float(ev_f.max().item()))
            mf_c = (vc_f * (1.0 / torch.sqrt(torch.clamp(ev_f, min=fl_f))).unsqueeze(0)) @ vc_f.T
            chi2_q = ((dq_cl @ mf_c) ** 2).sum(dim=-1)
            return s0_c, s1_c, q0_c_raw, q1_c_raw, ps0, ps1, r_act_c, dq_cl, mf_c, chi2_a, chi2_q

        free_mask = torch.ones(n, device=z0.device, dtype=torch.bool)
        q_trim = min(0.88, max(0.50, float(free_space_quantile)))
        for _ in range(3):
            s0, s1, q0, q1, phi_s0, phi_s1, r_act, dq_clean, mf, chi2_act, chi2_dq = _eval_free_space_residuals(
                uc, u_perp, free_mask
            )
            score_joint = torch.maximum(
                chi2_dq / (chi2_dq.median() + 1.0e-8),
                chi2_act / (chi2_act.median() + 1.0e-8),
            )
            cand_mask = score_joint <= torch.quantile(score_joint, q_trim)
            if int(cand_mask.sum().item()) >= 16:
                free_mask = cand_mask

        # Refine holonomic shear cancellation strictly on Free-Space F so contact recoil never tilts u_ctrl
        if (d_j > d_init or d_j > m_act) and int(free_mask.sum().item()) >= 48:
            u_unmixed_f, _ = _unmix_joint_gramian(free_mask)
            uc = _orthonormal_cols_sign_canonical(u_unmixed_f[:, :d_ctrl])
            u_full, _, _ = torch.linalg.svd(uc, full_matrices=True)
            u_perp_all = u_full[:, d_ctrl:]
            if ctc_quench_deadzone:
                q0_raw = z0c @ u_perp_all
                cov_q_state = (q0_raw.T @ q0_raw) / float(n)
                ev_qs, vc_qs = torch.linalg.eigh(0.5 * (cov_q_state + cov_q_state.T))
                act_qs = ev_qs > float(ctc_state_var_floor)
                u_perp = (
                    _orthonormal_cols_sign_canonical(u_perp_all @ vc_qs[:, act_qs])
                    if bool(act_qs.any().item())
                    else u_perp_all[:, :0]
                )
            else:
                u_perp = u_perp_all
            d_rem = int(u_perp.shape[1])
            if d_rem > 0:
                s0, s1, q0, q1, phi_s0, phi_s1, r_act, dq_clean, mf, chi2_act, chi2_dq = _eval_free_space_residuals(
                    uc, u_perp, free_mask
                )

        f_ratios_tuple: tuple[float, ...] = ()
        imp_r2_tuple: tuple[float, ...] = ()
        wachter_f_edge = 1.0
        r2_null = 1.0
        u_ctc_64 = torch.zeros((d_amb, 0), device=z0.device, dtype=torch.float64)

        if d_rem > 0 and n >= 48:
            n_f = max(16, int(free_mask.sum().item()))
            score_ev = torch.maximum(
                chi2_dq / (chi2_dq.median() + 1.0e-8),
                chi2_act / (chi2_act.median() + 1.0e-8),
            )
            n_above = int((score_ev > float(event_score_threshold)).sum().item())
            min_required_events = (
                max(2, int(math.ceil(float(min_contact_event_fraction) * float(n))))
                if min_contact_event_fraction > 0.0
                else 0
            )
            zero_contact_fallback = n_above < min_required_events
            min_ev = min(max(16, n // 10), max(8, n - 8))
            max_ev = max(min_ev, min(n - 4, int(round(0.30 * n))))
            k_ev = max(min_ev, min(max_ev, max(n_above, int(round(0.12 * n)))))
            ev_idx = torch.topk(score_ev, k=k_ev, largest=True).indices

            # Step 3: Fisher-Wachter Contact-to-Free Innovation Spectrum F_CTC = M_F Cov_E(dq_clean) M_F
            dq_e = dq_clean[ev_idx] - dq_clean[ev_idx].mean(dim=0, keepdim=True)
            cov_e = (dq_e.T @ dq_e) / float(k_ev)
            f_mat = mf @ cov_e @ mf
            f_asc, vf_asc = torch.linalg.eigh(0.5 * (f_mat + f_mat.T))
            f_desc = torch.clamp(torch.flip(f_asc, dims=[0]), min=0.0)
            vf_desc = torch.flip(vf_asc, dims=[1])
            f_ratios_tuple = tuple(float(v) for v in f_desc.tolist())

            bulk_floor = min(2.4, max(1.0, float(torch.quantile(f_desc, 0.25).item())))
            c_e = min(0.75, math.sqrt(float(d_rem) / max(float(k_ev), 16.0)))
            c_f = min(0.65, math.sqrt(float(d_rem) / max(float(n_f), 32.0)))
            wachter_f_edge = float(fisher_wachter_safety) * bulk_floor * (((1.0 + c_e) / max(1.0 - c_f, 0.25)) ** 2)
            # Unified zero-contact auto-fallback: if heavy-tailed contact spikes fall below min_required_events,
            # smoothly degenerate to Balanced-GramReg + holonomic shadow pruning when obs_targets is None.
            n_cand = int((f_desc > wachter_f_edge).sum().item()) if not zero_contact_fallback else 0

            # Step 4: Full-Sample Canonical Actuator-Impulse Unmixing & Free-Space State Persistence
            if n_cand > 0:
                ds = s1 - s0
                s_x_u = (s0.unsqueeze(-1) * u0c.unsqueeze(1)).reshape(n, -1)
                psi_parts = [u0c, ds, r_act, s_x_u]
                n_quad_s = (d_ctrl * (d_ctrl + 1)) // 2
                if n >= max(128, 6 * (sum(p.shape[1] for p in psi_parts) + n_quad_s * m_act)):
                    quad_s = torch.cat(
                        [s0[:, i : i + 1] * s0[:, j : j + 1] for i in range(d_ctrl) for j in range(i, d_ctrl)],
                        dim=-1,
                    )
                    quad_s = quad_s - quad_s.mean(dim=0, keepdim=True)
                    psi_parts.append((quad_s.unsqueeze(-1) * u0c.unsqueeze(1)).reshape(n, -1))
                psi_all = torch.cat(psi_parts, dim=-1)
                psi_all = psi_all - psi_all.mean(dim=0, keepdim=True)
                g_psi = (psi_all.T @ psi_all) / float(n) + 1.0e-4 * torch.eye(
                    psi_all.shape[1], device=z0.device, dtype=torch.float64
                )

                w_cand = mf @ vf_desc[:, :n_cand]  # [d_rem, n_cand]
                y_all = dq_clean @ w_cand
                y_all = y_all - y_all.mean(dim=0, keepdim=True)
                cov_yy = (y_all.T @ y_all) / float(n) + 1.0e-7 * torch.eye(
                    n_cand, device=z0.device, dtype=torch.float64
                )
                ev_y, vc_y = torch.linalg.eigh(0.5 * (cov_yy + cov_yy.T))
                my_inv_sqrt = (vc_y * (1.0 / torch.sqrt(torch.clamp(ev_y, min=1.0e-9))).unsqueeze(0)) @ vc_y.T
                y_hat_all = psi_all @ torch.linalg.solve(g_psi, (psi_all.T @ y_all) / float(n))
                cov_yhat = (y_hat_all.T @ y_hat_all) / float(n)
                cca_imp = my_inv_sqrt @ cov_yhat @ my_inv_sqrt
                r2_asc, vr_asc = torch.linalg.eigh(0.5 * (cca_imp + cca_imp.T))
                r2_imp_desc = torch.clamp(torch.flip(r2_asc, dims=[0]), min=0.0, max=1.0)
                vr_desc = torch.flip(vr_asc, dims=[1])
                imp_r2_tuple = tuple(float(v) for v in r2_imp_desc.tolist())
                w_unmixed_cand = w_cand @ (my_inv_sqrt @ vr_desc)

                p_c = min(0.45, float(n_cand) / max(float(n), 32.0))
                q_c = min(0.45, float(psi_all.shape[1]) / max(float(n), 32.0))
                wachter_cca = (math.sqrt(p_c * (1.0 - q_c)) + math.sqrt(q_c * (1.0 - p_c))) ** 2
                r2_null = min(0.85, float(impulse_cca_safety) * wachter_cca)

                g_p0 = (phi_s0.T @ phi_s0) / float(n) + 1.0e-4 * torch.eye(
                    phi_s0.shape[1], device=z0.device, dtype=torch.float64
                )
                w_p0 = torch.linalg.solve(g_p0, (phi_s0.T @ q0) / float(n))
                q0_c = q0 - phi_s0 @ w_p0
                q1_c = q1 - phi_s1 @ w_p0

                verified_cols: list[Tensor] = []
                for j in range(n_cand):
                    if len(verified_cols) >= cap - d_ctrl:
                        break
                    r2_imp = float(r2_imp_desc[j].item())
                    wj_q = w_unmixed_cand[:, j : j + 1]
                    qj0 = q0_c[free_mask] @ wj_q
                    qj1 = q1_c[free_mask] @ wj_q
                    qj0 = qj0 - qj0.mean()
                    qj1 = qj1 - qj1.mean()
                    den_p = float(((qj0 ** 2).sum() * (qj1 ** 2).sum()).item()) + 1.0e-12
                    persist_r2 = float((qj0 * qj1).sum().item() ** 2) / den_p
                    if r2_imp > r2_null and persist_r2 > float(min_free_persistence_r2):
                        verified_cols.append(wj_q)

                if verified_cols:
                    u_ctc_raw = u_perp @ torch.cat(verified_cols, dim=1)
                    u_ctc_orth = u_ctc_raw - uc @ (uc.T @ u_ctc_raw)
                    u_ctc_64 = _orthonormal_cols_sign_canonical(u_ctc_orth)

        d_ctc = int(u_ctc_64.shape[1])

        # Step 5: Optional backward-compatible pre-contact observability union (Theorem 12 superset)
        # Evaluated strictly on ego-holonomy-cleaned persistent coordinates (skipped under undirected zero-contact fallback unless explicit obs_targets are given).
        u_obs_64 = torch.zeros((d_amb, 0), device=z0.device, dtype=torch.float64)
        skip_step5 = (d_rem > 0 and n >= 48 and zero_contact_fallback and obs_targets is None)
        if include_precontact_observability and not skip_step5 and (d_ctrl + d_ctc) < cap:
            u_base = _orthonormal_cols_sign_canonical(torch.cat([uc, u_ctc_64], dim=1)) if d_ctc > 0 else uc
            d_base = int(u_base.shape[1])
            if d_base < d_amb:
                ub_full, _, _ = torch.linalg.svd(u_base, full_matrices=True)
                u_rem_all = ub_full[:, d_base:]
                qr0 = z0c @ u_rem_all
                qr1 = z1c @ u_rem_all
                s0_b = z0c @ uc
                s1_b = z1c @ uc
                ps0_b = _build_od_ego_poly(s0_b)
                ps1_b = _build_od_ego_poly(s1_b)
                g_psb = (ps0_b.T @ ps0_b) / float(n) + 1.0e-4 * torch.eye(
                    ps0_b.shape[1], device=z0.device, dtype=torch.float64
                )
                w_psb = torch.linalg.solve(g_psb, (ps0_b.T @ qr0) / float(n))
                qr0_c = qr0 - ps0_b @ w_psb
                qr1_c = qr1 - ps1_b @ w_psb

                if obs_targets is not None:
                    ot64 = obs_targets.detach().to(device=z0.device, dtype=torch.float64)
                    behav = torch.cat([u0c, ot64 - ot64.mean(dim=0, keepdim=True)], dim=-1)
                else:
                    behav = u0c
                y_obs = behav - ps0_b @ torch.linalg.solve(g_psb, (ps0_b.T @ behav) / float(n))
                y_obs = y_obs - y_obs.mean(dim=0, keepdim=True)
                cov_yo = (y_obs.T @ y_obs) / float(n)
                ev_yo, vc_yo = torch.linalg.eigh(0.5 * (cov_yo + cov_yo.T))
                act_yo = ev_yo > max(1.0e-6, 0.03 * (float(ev_yo.max().item()) if ev_yo.numel() > 0 else 0.0))
                p_yo = int(act_yo.sum().item())

                cov_qr = (qr0_c.T @ qr0_c) / float(n)
                ev_qr, vc_qr = torch.linalg.eigh(0.5 * (cov_qr + cov_qr.T))
                fl_qr = max(0.035 if not ctc_quench_deadzone else 0.14, 0.015 * float(ev_qr.max().item()))
                act_qr = ev_qr > (float(ctc_state_var_floor) if ctc_quench_deadzone else 1.0e-5)
                d_rem_o = int(act_qr.sum().item())

                if p_yo > 0 and d_rem_o > 0:
                    yo_w = (y_obs @ vc_yo[:, act_yo]) / torch.sqrt(torch.clamp(ev_yo[act_yo], min=1.0e-8)).unsqueeze(0)
                    ev_qra = ev_qr[act_qr]
                    vc_qra = vc_qr[:, act_qr]
                    inv_sq_qr = 1.0 / torch.sqrt(torch.clamp(ev_qra, min=fl_qr))
                    if ctc_quench_deadzone:
                        inv_sq_qr = torch.clamp(ev_qra / max(fl_qr, 1.0e-12), 0.0, 1.0) * inv_sq_qr
                    mqr_sub = vc_qra * inv_sq_qr.unsqueeze(0)  # [d_rem_full, d_rem_o]
                    qr_w = qr0_c @ mqr_sub  # [n, d_rem_o]
                    g_qo = (qr_w.T @ yo_w) / float(n)
                    r2_o, vo = torch.linalg.eigh(0.5 * (g_qo @ g_qo.T + (g_qo @ g_qo.T).T))
                    r2_o_desc = torch.flip(r2_o, dims=[0])
                    vo_desc = torch.flip(vo, dims=[1])
                    tw_pad = 0.0 if obs_targets is not None else 1.15
                    mp_o = min(
                        0.85,
                        float(obs_mp_safety)
                        * (
                            ((math.sqrt(float(d_rem_o)) + math.sqrt(float(p_yo)) + tw_pad) ** 2)
                            / max(float(n - d_base), 20.0)
                        ),
                    )
                    n_o_cand = int((r2_o_desc > mp_o).sum().item())
                    obs_cols: list[Tensor] = []
                    for j in range(n_o_cand):
                        if len(obs_cols) >= cap - (d_ctrl + d_ctc):
                            break
                        wj_o = mqr_sub @ vo_desc[:, j : j + 1]
                        qo0 = qr0_c @ wj_o
                        qo1 = qr1_c @ wj_o
                        qo0 = qo0 - qo0.mean()
                        qo1 = qo1 - qo1.mean()
                        den_o = float(((qo0 ** 2).sum() * (qo1 ** 2).sum()).item()) + 1.0e-12
                        pers_o = float((qo0 * qo1).sum().item() ** 2) / den_o
                        if obs_targets is not None or pers_o >= 0.40:
                            obs_cols.append(wj_o)
                    if obs_cols:
                        u_obs_raw = u_rem_all @ torch.cat(obs_cols, dim=1)
                        u_obs_orth = u_obs_raw - u_base @ (u_base.T @ u_obs_raw)
                        u_obs_64 = _orthonormal_cols_sign_canonical(u_obs_orth)

        d_obs = int(u_obs_64.shape[1])
        if (d_ctc + d_obs) > 0:
            u_pass_parts = [p for p in (u_ctc_64, u_obs_64) if p.shape[1] > 0]
            u_passive_64 = _orthonormal_cols_sign_canonical(torch.cat(u_pass_parts, dim=1))
            u_world_64 = _orthonormal_cols_sign_canonical(torch.cat([uc, u_passive_64], dim=1))

            # Cleanly factor u_world into pure free-space motor-actuated ego state u_ctrl vs passive objects
            # u_passive so sparse contact hits never tilt u_ctrl toward tabletop manipulands (span(u_world) invariant!)
            d_w = int(u_world_64.shape[1])
            dp_move = ((z1c - z0c) @ u_passive_64).pow(2).sum(dim=-1)
            free_w_mask = free_mask & (dp_move <= torch.quantile(dp_move, 0.72))
            if int(free_w_mask.sum().item()) < max(32, 2 * d_w + m_act):
                free_w_mask = free_mask
            n_free_fac = int(free_w_mask.sum().item())
            if d_ctc > 0 and n_free_fac >= max(32, 2 * d_w + m_act):
                sw0 = (z0c @ u_world_64)[free_w_mask]
                sw1 = (z1c @ u_world_64)[free_w_mask]
                uf_std = u_std[free_w_mask]
                sw0 = sw0 - sw0.mean(dim=0, keepdim=True)
                sw1 = sw1 - sw1.mean(dim=0, keepdim=True)
                uf_std = uf_std - uf_std.mean(dim=0, keepdim=True)
                reg_w = torch.cat([sw0, uf_std], dim=-1)
                g_w = (reg_w.T @ reg_w) / float(n_free_fac) + 1.0e-5 * torch.eye(
                    reg_w.shape[1], device=z0.device, dtype=torch.float64
                )
                w_wf = torch.linalg.solve(g_w, (reg_w.T @ sw1) / float(n_free_fac))
                a_wf = w_wf[:d_w, :].T
                b_wf = w_wf[d_w:, :].T
                res_wf = sw1 - reg_w @ w_wf
                cov_rwf = (res_wf.T @ res_wf) / float(n_free_fac) + 1.0e-6 * torch.eye(
                    d_w, device=z0.device, dtype=torch.float64
                )
                ev_rw, vc_rw = torch.linalg.eigh(0.5 * (cov_rwf + cov_rwf.T))
                fl_rw = max(1.0e-6, 0.45 * float(ev_rw.max().item()))
                mr_wf = (vc_rw * (1.0 / torch.sqrt(torch.clamp(ev_rw, min=fl_rw))).unsqueeze(0)) @ vc_rw.T
                w_hwf = torch.zeros((d_w, d_w), device=z0.device, dtype=torch.float64)
                cur_wf = b_wf
                for _ in range(max(1, int(horizon))):
                    w_hwf = w_hwf + (cur_wf @ cur_wf.T)
                    cur_wf = a_wf @ cur_wf
                w_snr_wf = mr_wf @ w_hwf @ mr_wf
                _, vc_wf = torch.linalg.eigh(0.5 * (w_snr_wf + w_snr_wf.T))
                v_fac = mr_wf @ torch.flip(vc_wf, dims=[1])
                u_world_rot = _orthonormal_cols_sign_canonical(u_world_64 @ v_fac)
                uc = u_world_rot[:, :d_ctrl]
                u_passive_64 = u_world_rot[:, d_ctrl:]
                u_world_64 = u_world_rot
        else:
            u_passive_64 = torch.zeros((d_amb, 0), device=z0.device, dtype=torch.float64)
            u_world_64 = uc

        ctc_diag = ContactTransitiveDiagnostics(
            controllable_rank=d_ctrl,
            contact_transitive_rank=d_ctc,
            precontact_observable_rank=d_obs,
            world_rank=int(u_world_64.shape[1]),
            holonomic_shadow_pruned_rank=holo_pruned,
            ambient_dim=d_amb,
            ctrl_mp_threshold=ctrl_diag.mp_threshold,
            fisher_wachter_threshold=float(wachter_f_edge),
            impulse_cca_threshold=float(r2_null),
            fisher_contact_ratios_desc=f_ratios_tuple,
            impulse_cca_r2_desc=imp_r2_tuple,
            ctrl_snr_eigenvalues_desc=ctrl_diag.snr_eigenvalues_desc,
        )

    return (
        u_world_64.to(dtype=orig_dt),
        uc.to(dtype=orig_dt),
        u_passive_64.to(dtype=orig_dt),
        ctc_diag,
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
        live_target_gradients: bool = False,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.live_target_gradients = bool(live_target_gradients)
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
        # +1 conditioning flag channel (+1.0 for action-conditioned, -1.0 for action-free unlabelled video)
        # prevents semantic aliasing with real hold-still actions `a = 0` while introducing 0 unused DDP parameters.
        in_features = self._cap_dim + 16 + self._cap_dim + self.action_dim + 1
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

    def _validate_state_action_inputs(
        self,
        z_t: Tensor,
        a_t: Tensor | None = None,
        z_next: Tensor | None = None,
    ) -> None:
        if z_t.ndim != 2 or int(z_t.shape[0]) < 1 or int(z_t.shape[1]) != self.latent_dim:
            raise ValueError(
                f"z_t must have 2D shape [B >= 1, {self.latent_dim}], got {tuple(z_t.shape)}."
            )
        if z_next is not None:
            if z_next.shape != z_t.shape or z_next.device != z_t.device:
                raise ValueError(
                    f"z_next must match z_t shape {tuple(z_t.shape)} and device {z_t.device}, "
                    f"got {tuple(z_next.shape)} on {z_next.device}."
                )
        if a_t is not None:
            if (
                a_t.ndim != 2
                or int(a_t.shape[0]) != int(z_t.shape[0])
                or int(a_t.shape[1]) != self.action_dim
                or a_t.device != z_t.device
            ):
                raise ValueError(
                    f"a_t must have shape [{int(z_t.shape[0])}, {self.action_dim}] on {z_t.device}, "
                    f"got {tuple(a_t.shape)} on {a_t.device}."
                )

    def _predict_x1(
        self,
        x_tau: Tensor,
        tau: Tensor,
        s_t: Tensor,
        a_t: Tensor,
        *,
        action_conditioned: bool = True,
    ) -> Tensor:
        d_cur = self.subspace_dim
        param_dt = self.x1_net[0].weight.dtype
        t_emb = self.time_embed(tau)
        cond_val = 1.0 if action_conditioned else -1.0
        cond_col = torch.full((int(x_tau.shape[0]), 1), cond_val, device=x_tau.device, dtype=torch.float32)
        inp = torch.cat(
            [
                self._pad_to_cap(x_tau.to(dtype=torch.float32)),
                t_emb,
                self._pad_to_cap(s_t.to(dtype=torch.float32)),
                a_t.to(dtype=torch.float32) if action_conditioned else torch.zeros_like(a_t, dtype=torch.float32),
                cond_col,
            ],
            dim=-1,
        )
        return self.x1_net(inp.to(dtype=param_dt)).to(dtype=torch.float32)[:, :d_cur]

    def _velocity(
        self,
        x_tau: Tensor,
        tau: Tensor,
        s_t: Tensor,
        a_t: Tensor,
        *,
        action_conditioned: bool = True,
    ) -> Tensor:
        x1_hat = self._predict_x1(x_tau, tau, s_t, a_t, action_conditioned=action_conditioned)
        denom = torch.clamp(1.0 - tau.to(dtype=torch.float32), min=0.04)
        return (x1_hat - x_tau.to(dtype=torch.float32)) / denom

    def flow_matching_loss(
        self,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        *,
        update_subspace: bool = True,
        update_rms: bool = True,
        action_conditioned: bool = True,
        live_target_gradients: bool | None = None,
        generator: torch.Generator | None = None,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, SubspaceFlowDiagnostics]:
        """Compute conditional Clean-Latent Flow Matching MSE inside `U_ctrl` with late-bridge weighting.

        By Theorem 18 Part 1a, `(1 - tau)^2 * ||v_hat - (s1 - eps)||^2 == ||x1_pred - s1||^2` cancels bridge
        noise `eps` algebraically; we weight the clean endpoint squared error by `w(tau) = 0.25 + 2.0 * tau^2`
        to prioritize low-ambiguity late-bridge refinement. When `live_target_gradients=True` (`v1.6.0`),
        `(x1_pred - delta_norm_live)^2` propagates live gradients into `z_next` and `z_t` while stopping
        gradients inside `x_tau = (1 - tau) * eps + tau * sg(delta_norm)`.
        """
        self._validate_state_action_inputs(z_t, a_t=a_t, z_next=z_next)
        if update_subspace and action_conditioned:
            self.anchor.update_from_transitions(z_t.detach(), a_t.detach(), z_next.detach())

        use_live = self.live_target_gradients if live_target_gradients is None else bool(live_target_gradients)
        d_cur = self.subspace_dim
        with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
            z0 = z_t.to(dtype=torch.float32)
            z1 = z_next.to(dtype=torch.float32)
            u0 = a_t.to(dtype=torch.float32)

            s_t = self.anchor.project(z0)
            delta_raw = self.anchor.project(z1 - z0)
            delta_sg = delta_raw.detach()

            if update_rms:
                with torch.no_grad():
                    batch_rms = torch.sqrt(torch.mean(delta_sg ** 2, dim=0, keepdim=True) + 1.0e-6)
                    batch_rms = torch.clamp(batch_rms, min=1.0e-3)
                    if torch.distributed.is_available() and torch.distributed.is_initialized():
                        torch.distributed.all_reduce(batch_rms, op=torch.distributed.ReduceOp.AVG)
                    batch_rms_buf = batch_rms.to(dtype=self.delta_rms.dtype)
                    if not bool(self.rms_initialized.item()):
                        self.delta_rms[:, :d_cur].copy_(batch_rms_buf)
                        self.rms_initialized.fill_(True)
                    else:
                        self.delta_rms[:, :d_cur].lerp_(batch_rms_buf, 0.10)

            scale = self.delta_rms[:, :d_cur].detach().clone().to(device=z0.device, dtype=torch.float32)
            delta_norm_sg = delta_sg / scale
            delta_target = (delta_raw / scale) if use_live else delta_norm_sg

            bsz = z0.shape[0]
            tau = torch.rand((bsz, 1), generator=generator, device=z0.device, dtype=torch.float32)
            eps = torch.randn((bsz, d_cur), generator=generator, device=z0.device, dtype=torch.float32)

            # Critical stop-gradient on delta_norm_sg inside noised bridge input x_tau (Theorem 18 Part 1)
            x_tau = (1.0 - tau) * eps + tau * delta_norm_sg
            x1_pred = self._predict_x1(x_tau, tau, s_t, u0, action_conditioned=action_conditioned)
            weights = 0.25 + 2.0 * (tau ** 2)
            loss = torch.mean(weights * ((x1_pred - delta_target) ** 2))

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

    def unlabeled_flow_matching_loss(
        self,
        z_t: Tensor,
        z_next: Tensor,
        *,
        update_rms: bool = False,
        live_target_gradients: bool | None = None,
        generator: torch.Generator | None = None,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, SubspaceFlowDiagnostics]:
        """Action-free unlabelled video co-training flow matching loss modeling marginal `p(Delta s | s_t)`.

        Conditions `x1_net` on the dedicated unlabelled token (`cond = -1.0`, `action_conditioned=False`)
        with `update_subspace=False` and `update_rms=False` by default, preventing semantic aliasing with
        real `a = 0` hold-still commands and preserving action-conditioned `delta_rms` scaling while
        introducing zero unused DDP parameters.
        """
        self._validate_state_action_inputs(z_t, z_next=z_next)
        a_zero = torch.zeros((z_t.shape[0], self.action_dim), device=z_t.device, dtype=z_t.dtype)
        return self.flow_matching_loss(
            z_t,
            a_zero,
            z_next,
            update_subspace=False,
            update_rms=update_rms,
            action_conditioned=False,
            live_target_gradients=live_target_gradients,
            generator=generator,
            return_diagnostics=return_diagnostics,
        )

    @torch.no_grad()
    def sample_unlabeled_next(
        self,
        z_t: Tensor,
        *,
        num_steps: int = 12,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Sample action-free marginal next state `z_{t+1}` from `p(Delta s | s_t)` (`cond = -1.0`)."""
        self._validate_state_action_inputs(z_t)
        a_zero = torch.zeros((z_t.shape[0], self.action_dim), device=z_t.device, dtype=z_t.dtype)
        return self.sample_next(
            z_t,
            a_zero,
            num_steps=num_steps,
            noise=noise,
            generator=generator,
            action_conditioned=False,
        )

    @torch.no_grad()
    def sample_next(
        self,
        z_t: Tensor,
        a_t: Tensor,
        *,
        num_steps: int = 12,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
        action_conditioned: bool = True,
    ) -> Tensor:
        """Integrate flow ODE (`Heun / RK2` midpoint solver) in `U_ctrl` and lift back to ambient `R^D`."""
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1.")
        self._validate_state_action_inputs(z_t, a_t=a_t)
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
                v0 = self._velocity(x, t0, s_t, u0, action_conditioned=action_conditioned)
                x_euler = x + dt * v0
                v1 = self._velocity(x_euler, t1, s_t, u0, action_conditioned=action_conditioned)
                x = x + 0.5 * dt * (v0 + v1)

            scale = self.delta_rms[:, :d_cur].detach().clone().to(device=z0.device, dtype=torch.float32)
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


def prag_residual_action_loss(
    idm_head: nn.Module,
    z_t: Tensor,
    z_next_obs: Tensor,
    z_next_pred: Tensor,
    a_t: Tensor,
    *,
    u_world: Tensor | None = None,
    prag_weight: float = 0.50,
    include_context_state: bool = True,
    smooth_l1_beta: float = 0.05,
    return_diagnostics: bool = False,
) -> Tensor | tuple[Tensor, DualResidualDiagnostics]:
    """Zero-privilege Dual-Residual Action Grounding (`ORAG + PRAG`, `v1.6.0`, Theorem 18 Part 2).

    Supervises a shared inverse-dynamics module `idm_head` jointly on:
      - `ORAG` (Observed-Residual Action Grounding): `[s_t, s_{t+1} - s_t] -> a_t`, grounding the encoder's
        observed state transitions in action space without `SAM 3` or RGB-D labels;
      - `PRAG` (Predicted-Residual Action Grounding): `[sg(s_t), s_{t+1,pred} - sg(s_t)] -> a_t`, forcing
        the forward predictor's predicted residuals to remain action-identifiable and eliminating blurred
        action-insensitive predictions.
    """
    if not math.isfinite(float(prag_weight)) or not (0.0 <= float(prag_weight) <= 1.0):
        raise ValueError(f"prag_weight must lie in [0.0, 1.0], got {prag_weight!r}.")
    if z_t.ndim != 2 or int(z_t.shape[0]) < 1:
        raise ValueError(f"z_t must have 2D shape [B >= 1, D], got {tuple(z_t.shape)}.")
    if (
        z_next_obs.shape != z_t.shape
        or z_next_pred.shape != z_t.shape
        or z_next_obs.device != z_t.device
        or z_next_pred.device != z_t.device
    ):
        raise ValueError(
            f"z_t, z_next_obs, z_next_pred must have matching 2D shape and device, got "
            f"{tuple(z_t.shape)}@{z_t.device}, {tuple(z_next_obs.shape)}@{z_next_obs.device}, "
            f"{tuple(z_next_pred.shape)}@{z_next_pred.device}."
        )
    if a_t.ndim != 2 or int(a_t.shape[0]) != int(z_t.shape[0]) or a_t.device != z_t.device:
        raise ValueError(
            f"a_t must have 2D shape [{int(z_t.shape[0])}, action_dim] on {z_t.device}, "
            f"got {tuple(a_t.shape)}@{a_t.device}."
        )
    idm_param = next(idm_head.parameters(), None)
    idm_dt = idm_param.dtype if idm_param is not None else torch.float32
    with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
        z0 = z_t.to(device=z_t.device, dtype=torch.float32)
        z1_obs = z_next_obs.to(device=z_t.device, dtype=torch.float32)
        z1_pred = z_next_pred.to(device=z_t.device, dtype=torch.float32)
        act = a_t.to(device=z_t.device, dtype=torch.float32)

        sub_proj = u_world is not None
        if u_world is not None:
            if u_world.ndim != 2 or int(u_world.shape[0]) != int(z0.shape[1]):
                raise ValueError(
                    f"u_world must have shape [{int(z0.shape[1])}, d_world], got {tuple(u_world.shape)}."
                )
            uw = u_world.to(device=z0.device, dtype=torch.float32)
            s0 = z0 @ uw
            ds_obs = (z1_obs - z0) @ uw
            ds_pred = (z1_pred - z0.detach()) @ uw
        else:
            s0 = z0
            ds_obs = z1_obs - z0
            ds_pred = z1_pred - z0.detach()

        inp_obs = torch.cat([s0, ds_obs], dim=-1) if include_context_state else ds_obs
        inp_pred = torch.cat([s0.detach(), ds_pred], dim=-1) if include_context_state else ds_pred

        a_hat_obs = idm_head(inp_obs.to(dtype=idm_dt)).to(dtype=torch.float32)
        a_hat_pred = idm_head(inp_pred.to(dtype=idm_dt)).to(dtype=torch.float32)
        l_orag = F.smooth_l1_loss(a_hat_obs, act, beta=float(smooth_l1_beta))
        l_prag = F.smooth_l1_loss(a_hat_pred, act, beta=float(smooth_l1_beta))
        w_p = float(prag_weight)
        loss = (1.0 - w_p) * l_orag + w_p * l_prag

    if return_diagnostics:
        diag = DualResidualDiagnostics(
            loss_total=float(loss.detach().item()),
            loss_orag=float(l_orag.detach().item()),
            loss_prag=float(l_prag.detach().item()),
            prag_weight=w_p,
            subspace_projected=sub_proj,
        )
        return loss, diag
    return loss


class DualResidualActionGrounder(nn.Module):
    """Turnkey `ORAG + PRAG` Dual-Residual Action Grounding module (`v1.6.0`, Theorem 18 Part 2).

    Accepts either ambient latent dimension `input_dim = latent_dim` (when `u_world=None`) or fixed
    world-subspace width `input_dim = world_dim` (when `u_world [D, world_dim]` is passed).
    """

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        *,
        hidden_dim: int = 128,
        prag_weight: float = 0.50,
        include_context_state: bool = True,
        smooth_l1_beta: float = 0.05,
    ) -> None:
        super().__init__()
        if int(input_dim) < 1 or int(action_dim) < 1:
            raise ValueError(f"input_dim ({input_dim}) and action_dim ({action_dim}) must be >= 1.")
        if not (0.0 <= float(prag_weight) <= 1.0):
            raise ValueError(f"prag_weight must lie in [0.0, 1.0], got {prag_weight!r}.")
        self.input_dim = int(input_dim)
        self.action_dim = int(action_dim)
        self.prag_weight = float(prag_weight)
        self.include_context_state = bool(include_context_state)
        self.smooth_l1_beta = float(smooth_l1_beta)
        in_width = (2 * self.input_dim) if self.include_context_state else self.input_dim
        self.net = nn.Sequential(
            nn.Linear(in_width, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), self.action_dim),
        )

    def predict_action(
        self,
        z_t: Tensor,
        z_next: Tensor,
        *,
        u_world: Tensor | None = None,
    ) -> Tensor:
        """Infer executed action `[B, action_dim]` from state pair `(z_t, z_next)`."""
        if z_t.ndim != 2 or int(z_t.shape[0]) < 1 or z_next.shape != z_t.shape or z_next.device != z_t.device:
            raise ValueError(
                f"z_t and z_next must have matching 2D [B >= 1, D] shape and device, got "
                f"{tuple(z_t.shape)}@{z_t.device} vs {tuple(z_next.shape)}@{z_next.device}."
            )
        net_dt = self.net[0].weight.dtype
        with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
            z0 = z_t.to(dtype=torch.float32)
            z1 = z_next.to(dtype=torch.float32)
            if u_world is not None:
                uw = u_world.to(device=z0.device, dtype=torch.float32)
                s0 = z0 @ uw
                ds = (z1 - z0) @ uw
            else:
                s0 = z0
                ds = z1 - z0
            if int(ds.shape[-1]) != self.input_dim:
                raise ValueError(
                    f"Projected state dim {ds.shape[-1]} != DualResidualActionGrounder.input_dim ({self.input_dim})."
                )
            inp = torch.cat([s0, ds], dim=-1) if self.include_context_state else ds
            out = self.net(inp.to(dtype=net_dt)).to(dtype=torch.float32)
        return out.to(dtype=z_t.dtype if z_t.dtype.is_floating_point else torch.float32)

    def forward(
        self,
        z_t: Tensor,
        z_next_obs: Tensor,
        z_next_pred: Tensor,
        a_t: Tensor,
        *,
        u_world: Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, DualResidualDiagnostics]:
        """Compute combined `(1 - w) * L_ORAG + w * L_PRAG` loss."""
        proj_dim = int(u_world.shape[1]) if u_world is not None else int(z_t.shape[-1])
        if proj_dim != self.input_dim:
            raise ValueError(
                f"Projected state dim {proj_dim} != DualResidualActionGrounder.input_dim ({self.input_dim})."
            )
        return prag_residual_action_loss(
            self.net,
            z_t,
            z_next_obs,
            z_next_pred,
            a_t,
            u_world=u_world,
            prag_weight=self.prag_weight,
            include_context_state=self.include_context_state,
            smooth_l1_beta=self.smooth_l1_beta,
            return_diagnostics=return_diagnostics,
        )


@dataclass(frozen=True)
class ContactGuardedQuenchDiagnostics:
    """Telemetry returned by `selective_contact_nullspace_mask` (`v1.7.0`, Theorem 19 Part 2)."""

    num_candidates: int
    num_quenched: int
    num_contact_rescued: int
    num_linear_rescued: int
    max_contact_r2: float
    max_quenched_contact_r2: float
    contact_threshold: float
    linear_threshold: float


def selective_contact_nullspace_mask(
    z_cand: Tensor,
    z_cand_next: Tensor,
    s_ctrl: Tensor,
    actions: Tensor,
    *,
    linear_obs_safety: float = 1.25,
    contact_bilinear_safety: float = 1.35,
    unpred_ratio_cutoff: float = 0.35,
    max_bilinear_rank: int = 32,
    return_diagnostics: bool = False,
) -> Tensor | tuple[Tensor, ContactGuardedQuenchDiagnostics]:
    """Identify quenchable dynamic distractor modes while rescuing bilinear contact modes (`Theorem 19.2`).

    Naive linear-residual rules falsely quench physical contact, latch, and wrench impulses because
    bilinear coupling `ds_obj = kappa * (s_arm * a_act)` has zero marginal linear correlation with
    both `s_arm` and `a_act` on symmetric excitation (proved via the 8-point Hadamard cube in
    `ReflowCausalQuenchStatement.lean`). This function tests each candidate mode against:
      1. `s_ctrl`-only residualized linear actuator observability (`U_ares`), avoiding the algebraic
         zero-correlation bug of regressing `actions` onto `z_cand` itself.
      2. Orthonormalized bilinear contact-impulse basis `Phi = [a_std, center(s_ctrl_std (x) a_std)]`.
    Only dynamic modes (`unpred_ratio > unpred_ratio_cutoff`) that fail BOTH thresholds are marked
    `True` (quenchable uncontrollable distractor).
    """
    if z_cand.ndim != 2 or z_cand_next.ndim != 2 or s_ctrl.ndim != 2 or actions.ndim != 2:
        raise ValueError(
            "z_cand, z_cand_next, s_ctrl, and actions must all be 2D tensors, got shapes "
            f"{tuple(z_cand.shape)}, {tuple(z_cand_next.shape)}, {tuple(s_ctrl.shape)}, {tuple(actions.shape)}."
        )
    dev = z_cand.device
    if z_cand_next.device != dev or s_ctrl.device != dev or actions.device != dev:
        raise ValueError("z_cand, z_cand_next, s_ctrl, and actions must reside on the same device.")
    n_rows, k_dim = int(z_cand.shape[0]), int(z_cand.shape[1])
    if z_cand_next.shape != z_cand.shape:
        raise ValueError(f"z_cand_next shape {tuple(z_cand_next.shape)} must match z_cand {tuple(z_cand.shape)}.")
    if n_rows < 4:
        raise ValueError(f"Batch size N must be >= 4 for contact-guarded nullspace screening, got N={n_rows}.")
    if int(s_ctrl.shape[0]) != n_rows or int(actions.shape[0]) != n_rows:
        raise ValueError(
            f"Row count mismatch across z_cand ({n_rows}), s_ctrl ({s_ctrl.shape[0]}), actions ({actions.shape[0]})."
        )
    if int(s_ctrl.shape[1]) < 1 or int(actions.shape[1]) < 1:
        raise ValueError(f"s_ctrl ({s_ctrl.shape[1]}) and actions ({actions.shape[1]}) must have >= 1 column.")
    if not (math.isfinite(linear_obs_safety) and linear_obs_safety > 0.0):
        raise ValueError(f"linear_obs_safety must be finite and > 0, got {linear_obs_safety!r}.")
    if not (math.isfinite(contact_bilinear_safety) and contact_bilinear_safety > 0.0):
        raise ValueError(f"contact_bilinear_safety must be finite and > 0, got {contact_bilinear_safety!r}.")
    if not (math.isfinite(unpred_ratio_cutoff) and 0.0 <= unpred_ratio_cutoff <= 1.0):
        raise ValueError(f"unpred_ratio_cutoff must lie in [0.0, 1.0], got {unpred_ratio_cutoff!r}.")
    if int(max_bilinear_rank) < 1:
        raise ValueError(f"max_bilinear_rank must be >= 1, got {max_bilinear_rank!r}.")

    if k_dim == 0:
        empty_mask = torch.zeros((0,), device=dev, dtype=torch.bool)
        if return_diagnostics:
            return empty_mask, ContactGuardedQuenchDiagnostics(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
        return empty_mask

    if not (
        bool(torch.isfinite(z_cand).all().item())
        and bool(torch.isfinite(z_cand_next).all().item())
        and bool(torch.isfinite(s_ctrl).all().item())
        and bool(torch.isfinite(actions).all().item())
    ):
        raise ValueError("Non-finite values (NaN/Inf) encountered in selective_contact_nullspace_mask inputs.")

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        zc0 = z_cand.to(dtype=torch.float32)
        zc1 = z_cand_next.to(dtype=torch.float32)
        sc = s_ctrl.to(dtype=torch.float32)
        act = actions.to(dtype=torch.float32)

        n_f = float(n_rows)
        sqrt_n = math.sqrt(n_f)
        log_term = math.sqrt(2.0 * math.log(max(2, k_dim)))

        z0_c = zc0 - zc0.mean(dim=0, keepdim=True)
        z1_c = zc1 - zc1.mean(dim=0, keepdim=True)
        ds = zc1 - zc0
        ds_c = ds - ds.mean(dim=0, keepdim=True)

        v0 = z0_c.square().mean(dim=0)
        v1 = z1_c.square().mean(dim=0)
        v_ds = ds_c.square().mean(dim=0)
        active_dyn = (v1 > 1.0e-8) & (v_ds > 1.0e-8)

        z0_rms = v0.sqrt().clamp_min(1.0e-6)
        z0_unit = torch.where(
            (v0 > 1.0e-8).unsqueeze(0),
            z0_c / (z0_rms.unsqueeze(0) * sqrt_n),
            torch.zeros_like(z0_c),
        )
        ds_rms = v_ds.sqrt().clamp_min(1.0e-6)
        ds_unit = torch.where(
            (v_ds > 1.0e-8).unsqueeze(0),
            ds_c / (ds_rms.unsqueeze(0) * sqrt_n),
            torch.zeros_like(ds_c),
        )

        sc_c = sc - sc.mean(dim=0, keepdim=True)
        sc_std = sc_c / sc_c.square().mean(dim=0, keepdim=True).sqrt().clamp_min(1.0e-6)
        act_c = act - act.mean(dim=0, keepdim=True)
        act_std = act_c / act_c.square().mean(dim=0, keepdim=True).sqrt().clamp_min(1.0e-6)

        # 1. Preliminary s_ctrl-only residualized linear actuator coupling (never regress onto z_cand!)
        d_c = int(sc_std.shape[1])
        gram_sc = (sc_std.T @ sc_std) + (1.0e-3 * n_f) * torch.eye(d_c, device=dev, dtype=torch.float32)
        beta_sa = torch.linalg.solve(gram_sc, sc_std.T @ act_std)
        a_res = act_std - sc_std @ beta_sa
        u_ar, s_ar, _ = torch.linalg.svd(a_res, full_matrices=False)
        cap_rank = max(1, (n_rows - 2) // 2)
        r_lin = min(cap_rank, int((s_ar > 1.0e-4 * sqrt_n).sum().item()))
        if r_lin > 0:
            r2_lin = (u_ar[:, :r_lin].T @ z0_unit).square().sum(dim=0).clamp(0.0, 1.0)
            raw_lin_null = ((math.sqrt(float(r_lin)) + log_term) ** 2) / n_f
            lin_thresh = min(0.85, float(linear_obs_safety) * raw_lin_null)
        else:
            r2_lin = torch.zeros((k_dim,), device=dev, dtype=torch.float32)
            lin_thresh = 0.85

        # 2. Bilinear contact-impulse coupling [a_std, center(s_ctrl_std (x) a_std)] (Theorem 19.2)
        m_dim = int(act_std.shape[1])
        bilin = (sc_std.unsqueeze(2) * act_std.unsqueeze(1)).reshape(n_rows, d_c * m_dim)
        bilin = bilin - bilin.mean(dim=0, keepdim=True)
        phi = torch.cat([act_std, bilin], dim=1)
        u_phi, s_phi, _ = torch.linalg.svd(phi, full_matrices=False)
        r_phi = min(int(max_bilinear_rank), cap_rank, int((s_phi > 1.0e-4 * sqrt_n).sum().item()))
        if r_phi > 0:
            r2_contact = (u_phi[:, :r_phi].T @ ds_unit).square().sum(dim=0).clamp(0.0, 1.0)
            raw_contact_null = ((math.sqrt(float(r_phi)) + log_term) ** 2) / n_f
            contact_thresh = min(0.85, float(contact_bilinear_safety) * raw_contact_null)
        else:
            r2_contact = torch.zeros((k_dim,), device=dev, dtype=torch.float32)
            contact_thresh = 0.85

        # 3. Self-AR(1) unpredicted temporal variance fraction
        cov01 = (z0_c * z1_c).mean(dim=0)
        denom01 = v0 * v1
        ar1_r2 = torch.where(denom01 > 1.0e-16, cov01.square() / denom01.clamp_min(1.0e-16), torch.zeros_like(v0)).clamp(
            0.0, 1.0
        )
        unpred_ratio = torch.where(active_dyn, 1.0 - ar1_r2, torch.zeros_like(v0))

        linear_rescued = active_dyn & (r2_lin >= lin_thresh)
        contact_rescued = active_dyn & (~linear_rescued) & (r2_contact >= contact_thresh)
        quench_mask = active_dyn & (unpred_ratio > float(unpred_ratio_cutoff)) & (~linear_rescued) & (~contact_rescued)

    if return_diagnostics:
        q_r2 = float(r2_contact[quench_mask].max().item()) if bool(quench_mask.any().item()) else 0.0
        diag = ContactGuardedQuenchDiagnostics(
            num_candidates=k_dim,
            num_quenched=int(quench_mask.sum().item()),
            num_contact_rescued=int(contact_rescued.sum().item()),
            num_linear_rescued=int(linear_rescued.sum().item()),
            max_contact_r2=float(r2_contact.max().item()),
            max_quenched_contact_r2=q_r2,
            contact_threshold=float(contact_thresh),
            linear_threshold=float(lin_thresh),
        )
        return quench_mask, diag
    return quench_mask


@dataclass(frozen=True)
class PRAGReflowDiagnostics:
    """Telemetry returned by `PRAGReflowActionDistiller.distillation_loss` (`v1.7.0`, Theorem 19 Part 3)."""

    loss_total: float
    prag_selected_cycle_mse: float
    bifurcated_fraction: float
    effective_teacher_mix: float
    student_action_rms: float


class PRAGReflowActionDistiller(nn.Module):
    """1-Step Markovian `PRAG`-Selected Reflow Action-Chunk Distiller (`v1.7.0`, Theorem 19 Parts 1 & 3).

    Distills multi-step / multi-branch action-chunk flow teachers into a single-evaluation (`O(1)`)
    deterministic student conditioned strictly on Markovian world-subspace context `cond_world`
    (omitting autoregressive `prev_chunk` inputs to eliminate perturbation and latch phase-switch lag,
    Theorem 19.1) plus a persisted deterministic antipodal anchor `e_0`.

    During online distillation, evaluates `PRAG` forward-inverse cycle consistency across antipodal
    teacher branches strictly inside `U_world` (eliminating ambient `z_bg in ker W_H` shift), applies
    a slight anchor-0 preference margin so symmetric ties consistently retain the `+e_0` Rectified
    Flow coupling, and switches automatically to `100%` `PRAG`-selected teacher targets on bifurcated
    states (`cos_sim < bifurcation_cos_cutoff`) so 1-step inference never averages `(+a*, -a*)` to `0`
    (`Theorem 19.3`).
    """

    antipodal_anchors: Tensor

    def __init__(
        self,
        cond_dim: int,
        chunk_size: int,
        action_dim: int,
        *,
        hidden_dim: int = 256,
        dropout: float = 0.0,
        max_antipodal_pairs: int = 8,
        smooth_l1_beta: float = 0.02,
        bifurcation_cos_cutoff: float = -0.20,
        seed: int = 19,
    ) -> None:
        super().__init__()
        if int(cond_dim) < 1 or int(chunk_size) < 1 or int(action_dim) < 1:
            raise ValueError(
                f"cond_dim ({cond_dim}), chunk_size ({chunk_size}), and action_dim ({action_dim}) must be >= 1."
            )
        if int(hidden_dim) < 8:
            raise ValueError(f"hidden_dim must be >= 8, got {hidden_dim!r}.")
        if int(max_antipodal_pairs) < 1:
            raise ValueError(f"max_antipodal_pairs must be >= 1, got {max_antipodal_pairs!r}.")
        if not (math.isfinite(dropout) and 0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must lie in [0.0, 1.0), got {dropout!r}.")
        if not (math.isfinite(smooth_l1_beta) and float(smooth_l1_beta) > 0.0):
            raise ValueError(f"smooth_l1_beta must be finite and > 0, got {smooth_l1_beta!r}.")
        if not (math.isfinite(bifurcation_cos_cutoff) and -1.0 <= float(bifurcation_cos_cutoff) <= 0.5):
            raise ValueError(f"bifurcation_cos_cutoff must lie in [-1.0, 0.5], got {bifurcation_cos_cutoff!r}.")

        self.cond_dim = int(cond_dim)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.flat_dim = self.chunk_size * self.action_dim
        self.hidden_dim = int(hidden_dim)
        self.max_antipodal_pairs = int(max_antipodal_pairs)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.bifurcation_cos_cutoff = float(bifurcation_cos_cutoff)

        gen = torch.Generator().manual_seed(int(seed))
        half = torch.randn((self.max_antipodal_pairs, self.flat_dim), generator=gen, dtype=torch.float32)
        paired = torch.stack([half, -half], dim=1).reshape(2 * self.max_antipodal_pairs, self.flat_dim)
        self.register_buffer("antipodal_anchors", paired)

        self.student_net = nn.Sequential(
            nn.Linear(self.cond_dim + self.flat_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.flat_dim),
        )

    def get_antipodal_anchors(self, num_branches: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Return `[num_branches, chunk_size, action_dim]` deterministic antipodal anchor seeds."""
        k_br = int(num_branches)
        if k_br < 1 or k_br > int(self.antipodal_anchors.shape[0]):
            raise ValueError(
                f"num_branches must lie in [1, {self.antipodal_anchors.shape[0]}], got {k_br}."
            )
        return self.antipodal_anchors[:k_br].to(device=device, dtype=dtype).view(
            k_br, self.chunk_size, self.action_dim
        )

    def predict_one_step(
        self,
        cond_world: Tensor,
        *,
        anchor_index: int = 0,
        anchor_override: Tensor | None = None,
        clamp_range: tuple[float, float] | None = None,
    ) -> Tensor:
        """Single-pass (`O(1)`) action-chunk prediction `[B, chunk_size, action_dim]`."""
        if cond_world.ndim != 2 or int(cond_world.shape[1]) != self.cond_dim:
            raise ValueError(
                f"cond_world must have shape [B, {self.cond_dim}], got {tuple(cond_world.shape)}."
            )
        bsz = int(cond_world.shape[0])
        if anchor_override is not None:
            if not bool(torch.isfinite(anchor_override).all().item()):
                raise ValueError("anchor_override contains NaN or Inf values.")
            if int(anchor_override.numel()) % self.flat_dim != 0 or (bsz > 0 and int(anchor_override.numel()) == 0):
                raise ValueError(
                    f"anchor_override must broadcast to [{bsz}, {self.flat_dim}], got {tuple(anchor_override.shape)}."
                )
        if bsz == 0:
            out_dt = cond_world.dtype if cond_world.dtype.is_floating_point else torch.float32
            if anchor_override is not None and int(anchor_override.numel()) not in (0, self.flat_dim):
                raise ValueError(
                    f"anchor_override must broadcast to [0, {self.flat_dim}] for B=0, got {tuple(anchor_override.shape)}."
                )
            return torch.zeros((0, self.chunk_size, self.action_dim), device=cond_world.device, dtype=out_dt)
        if not bool(torch.isfinite(cond_world).all().item()):
            raise ValueError("cond_world contains NaN or Inf values.")
        idx = int(anchor_index)
        if anchor_override is None and (idx < 0 or idx >= int(self.antipodal_anchors.shape[0])):
            raise ValueError(f"anchor_index={idx} out of range [0, {self.antipodal_anchors.shape[0] - 1}].")

        net_dt = self.student_net[0].weight.dtype
        work_dt = (
            torch.float64
            if (net_dt == torch.float64 or cond_world.dtype == torch.float64)
            else torch.float32
        )
        with torch.amp.autocast(device_type=cond_world.device.type, enabled=False):
            c_in = cond_world.to(dtype=net_dt)
            if anchor_override is not None:
                e_raw = anchor_override.reshape(-1, self.flat_dim).to(device=cond_world.device, dtype=net_dt)
                e_in = e_raw.expand(bsz, -1) if (e_raw.shape[0] == 1 and bsz != 1) else e_raw
                if e_in.shape != (bsz, self.flat_dim):
                    raise ValueError(f"anchor_override must broadcast to [{bsz}, {self.flat_dim}], got {tuple(anchor_override.shape)}.")
            else:
                e_in = self.antipodal_anchors[idx : idx + 1].to(device=cond_world.device, dtype=net_dt).expand(bsz, -1)
            out = self.student_net(torch.cat([c_in, e_in], dim=-1)).to(dtype=work_dt)
            if clamp_range is not None:
                out = out.clamp(float(clamp_range[0]), float(clamp_range[1]))
            out = out.view(bsz, self.chunk_size, self.action_dim)
        ret_dt = cond_world.dtype if cond_world.dtype.is_floating_point else work_dt
        return out.to(dtype=ret_dt)

    def forward(
        self,
        cond_world: Tensor,
        *,
        anchor_index: int = 0,
        anchor_override: Tensor | None = None,
        clamp_range: tuple[float, float] | None = None,
    ) -> Tensor:
        return self.predict_one_step(
            cond_world,
            anchor_index=anchor_index,
            anchor_override=anchor_override,
            clamp_range=clamp_range,
        )

    @torch.no_grad()
    def predict_bifurcation_gated(
        self,
        cond_world: Tensor,
        *,
        alt_anchor_index: int = 1,
        cos_cutoff: float | None = None,
        z_world: Tensor | None = None,
        predictor_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        idm_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        u_world: Tensor | None = None,
        clamp_range: tuple[float, float] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Bifurcation-gated consensus Reflow (`v1.9.0`, Theorem 21 Part 1b).

        Evaluates primary consensus anchor `0` and antipodal anchor `alt_anchor_index` in one batched
        forward pass. Whenever the two predictions agree unimodally (`cos_sim >= cutoff`), executes
        `p0` identically (`0` odd-step alternation jitter). Only on genuine symmetric-obstacle
        bifurcations (`cos_sim < cutoff`) does it commit to the `PRAG`-verified (or higher-energy)
        antipodal branch, returning `(chosen_chunk [B, K, A], is_bifurcated [B])`.
        """
        if cond_world.ndim != 2 or int(cond_world.shape[1]) != self.cond_dim:
            raise ValueError(
                f"cond_world must have shape [B, {self.cond_dim}], got {tuple(cond_world.shape)}."
            )
        alt_ix = int(alt_anchor_index)
        if alt_ix < 0 or alt_ix >= int(self.antipodal_anchors.shape[0]):
            raise ValueError(
                f"alt_anchor_index={alt_ix} out of range [0, {self.antipodal_anchors.shape[0] - 1}]."
            )
        cutoff = self.bifurcation_cos_cutoff if cos_cutoff is None else float(cos_cutoff)
        if not (math.isfinite(cutoff) and -1.0 <= cutoff <= 1.0):
            raise ValueError(f"cos_cutoff must lie in [-1.0, 1.0], got {cos_cutoff!r}.")

        bsz = int(cond_world.shape[0])
        out_dt = cond_world.dtype if cond_world.dtype.is_floating_point else torch.float32
        if bsz == 0:
            return (
                torch.zeros((0, self.chunk_size, self.action_dim), device=cond_world.device, dtype=out_dt),
                torch.zeros((0,), device=cond_world.device, dtype=torch.bool),
            )
        if alt_ix == 0:
            p0 = self.predict_one_step(cond_world, anchor_index=0, clamp_range=clamp_range)
            return p0, torch.zeros((bsz,), device=cond_world.device, dtype=torch.bool)

        net_dt = self.student_net[0].weight.dtype
        e0 = self.antipodal_anchors[0:1].to(device=cond_world.device, dtype=net_dt).expand(bsz, -1)
        e1 = self.antipodal_anchors[alt_ix : alt_ix + 1].to(device=cond_world.device, dtype=net_dt).expand(bsz, -1)
        both = self.predict_one_step(
            torch.cat([cond_world, cond_world], dim=0),
            anchor_override=torch.cat([e0, e1], dim=0),
            clamp_range=clamp_range,
        )
        p0, p1 = both.chunk(2, dim=0)
        p0_f = p0.to(dtype=torch.float32).reshape(bsz, -1)
        p1_f = p1.to(dtype=torch.float32).reshape(bsz, -1)
        n0 = p0_f.square().sum(dim=-1)
        n1 = p1_f.square().sum(dim=-1)
        f0 = F.normalize(p0_f, dim=-1)
        f1 = F.normalize(p1_f, dim=-1)
        has_nonzero_branch = (n0 > 1.0e-12) | (n1 > 1.0e-12)
        is_bif = has_nonzero_branch & ((f0 * f1).sum(dim=-1) < cutoff)
        if not bool(is_bif.any().item()):
            return p0, is_bif

        if z_world is not None and predictor_fn is not None and idm_fn is not None:
            cands = torch.stack([p0, p1], dim=1)
            sel_br, _, _ = self.select_prag_teacher_branch(
                z_world,
                cands,
                predictor_fn,
                idm_fn,
                u_world=u_world,
                horizon=1,
            )
            chosen = torch.where(is_bif.view(bsz, 1, 1), sel_br.to(dtype=p0.dtype), p0)
            return chosen, is_bif

        # Without world-model tie-breaker, pick higher-norm committed branch on bifurcations
        use_p1 = is_bif & (n1 > n0)
        chosen = torch.where(use_p1.view(bsz, 1, 1), p1, p0)
        return chosen, is_bif

    @torch.no_grad()
    def predict_two_step_midpoint(
        self,
        z_world: Tensor,
        compose_cond_fn: Callable[[Tensor], Tensor],
        predictor_fn: Callable[[Tensor, Tensor], Tensor],
        *,
        anchor_index: int = 0,
        split_step: int | None = None,
        u_world: Tensor | None = None,
        clamp_range: tuple[float, float] | None = None,
    ) -> Tensor:
        """2-step world-latent midpoint Reflow (`v1.9.0`, Theorem 21 Part 1c).

        Eliminates 1-step linear-chord rounding on sharp two-phase mechanisms (e.g. twist rotary
        door handle 90 degrees, THEN pull backward) at `O(2)` student cost (`<0.5 ms` extra):
        predicts first-phase chunk `a^{(1)}` from `z_world`, rolls `z_world` forward through the
        first `split_step` steps inside `U_world`, and re-evaluates `a^{(2)}` from the unlatched
        midpoint latent `z_mid`, returning `[a^{(1)}_{:, :split}, a^{(2)}_{:, split:}]`.
        """
        if z_world.ndim != 2:
            raise ValueError(f"z_world must be 2D [B, D], got {tuple(z_world.shape)}.")
        bsz = int(z_world.shape[0])
        out_dt = z_world.dtype if z_world.dtype.is_floating_point else torch.float32
        if bsz == 0:
            return torch.zeros((0, self.chunk_size, self.action_dim), device=z_world.device, dtype=out_dt)
        if self.chunk_size <= 1:
            return self.predict_one_step(
                compose_cond_fn(z_world),
                anchor_index=anchor_index,
                clamp_range=clamp_range,
            )
        k_half = max(1, min(self.chunk_size - 1, (self.chunk_size // 2) if split_step is None else int(split_step)))
        cond0 = compose_cond_fn(z_world)
        chunk0 = self.predict_one_step(cond0, anchor_index=anchor_index, clamp_range=clamp_range)

        pred_dt = self._resolve_callable_dtype(predictor_fn, z_world.dtype)
        d_lat = int(z_world.shape[1])
        uw_f: Tensor | None = None
        if u_world is not None:
            if u_world.ndim != 2 or int(u_world.shape[0]) != d_lat:
                raise ValueError(f"u_world must have shape [{d_lat}, d_world], got {tuple(u_world.shape)}.")
            if int(u_world.shape[1]) < 1:
                raise ValueError("u_world must have >= 1 column when provided.")
            uw_f = u_world.to(device=z_world.device, dtype=pred_dt)

        z_mid = z_world.to(dtype=pred_dt)
        for t_i in range(k_half):
            z_mid = predictor_fn(z_mid, chunk0[:, t_i, :].to(dtype=pred_dt))
            if uw_f is not None:
                z_mid = (z_mid @ uw_f) @ uw_f.T

        cond_mid = compose_cond_fn(z_mid.to(dtype=z_world.dtype))
        chunk1 = self.predict_one_step(cond_mid, anchor_index=anchor_index, clamp_range=clamp_range)
        return torch.cat([chunk0[:, :k_half, :], chunk1[:, k_half:, :]], dim=1)

    @staticmethod
    def _resolve_callable_dtype(fn: Callable[..., Tensor], fallback_dt: torch.dtype) -> torch.dtype:
        if isinstance(fn, nn.Module):
            for p in fn.parameters():
                if p.dtype.is_floating_point:
                    return p.dtype
            for b in fn.buffers():
                if b.dtype.is_floating_point:
                    return b.dtype
        return fallback_dt

    @torch.no_grad()
    def select_prag_teacher_branch(
        self,
        z_world: Tensor,
        teacher_branches: Tensor,
        predictor_fn: Callable[[Tensor, Tensor], Tensor],
        idm_fn: Callable[[Tensor, Tensor], Tensor],
        *,
        u_world: Tensor | None = None,
        horizon: int = 2,
        anchor_preference_margin: float = 0.01,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Score `[B, K_br, T, M]` antipodal branches via `U_world`-projected `PRAG` cycle consistency."""
        if z_world.ndim != 2 or int(z_world.shape[0]) < 1:
            raise ValueError(f"z_world must have shape [B >= 1, D], got {tuple(z_world.shape)}.")
        if not bool(torch.isfinite(z_world).all().item()):
            raise ValueError("z_world contains NaN or Inf values.")
        bsz, d_lat = int(z_world.shape[0]), int(z_world.shape[1])
        if (
            teacher_branches.ndim != 4
            or int(teacher_branches.shape[0]) != bsz
            or int(teacher_branches.shape[1]) < 1
            or int(teacher_branches.shape[2]) != self.chunk_size
            or int(teacher_branches.shape[3]) != self.action_dim
        ):
            raise ValueError(
                f"teacher_branches must have shape [{bsz}, K_br >= 1, {self.chunk_size}, {self.action_dim}], "
                f"got {tuple(teacher_branches.shape)}."
            )
        if teacher_branches.device != z_world.device:
            raise ValueError("z_world and teacher_branches must reside on the same device.")

        k_br = int(teacher_branches.shape[1])
        h_eff = min(max(1, int(horizon)), self.chunk_size)
        dev = z_world.device
        work_dt = (
            torch.float64
            if (z_world.dtype == torch.float64 or teacher_branches.dtype == torch.float64)
            else torch.float32
        )
        call_fallback_dt = z_world.dtype if z_world.dtype.is_floating_point else work_dt
        pred_dt = self._resolve_callable_dtype(predictor_fn, call_fallback_dt)
        idm_dt = self._resolve_callable_dtype(idm_fn, pred_dt)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            z0 = z_world.to(dtype=work_dt)
            uw: Tensor | None = None
            if u_world is not None:
                if u_world.ndim != 2 or int(u_world.shape[0]) != d_lat:
                    raise ValueError(f"u_world must have shape [{d_lat}, d_world], got {tuple(u_world.shape)}.")
                if int(u_world.shape[1]) < 1:
                    raise ValueError("u_world must have >= 1 column when provided.")
                if not bool(torch.isfinite(u_world).all().item()):
                    raise ValueError("u_world contains NaN or Inf values.")
                uw = u_world.to(device=dev, dtype=work_dt)
                z0 = (z0 @ uw) @ uw.T

            branches_f = teacher_branches.to(dtype=work_dt)
            finite_br_input = torch.isfinite(branches_f).all(dim=(-2, -1))  # [B, K_br]
            branches_clean = torch.nan_to_num(branches_f, nan=0.0, posinf=0.0, neginf=0.0)
            z_roll = z0.unsqueeze(1).expand(bsz, k_br, d_lat).reshape(bsz * k_br, d_lat)
            cycle_err = torch.zeros((bsz * k_br,), device=dev, dtype=work_dt)

            for t_i in range(h_eff):
                a_step = branches_clean[:, :, t_i, :].reshape(bsz * k_br, self.action_dim)
                z_next = predictor_fn(z_roll.to(dtype=pred_dt), a_step.to(dtype=pred_dt)).to(dtype=work_dt)
                if uw is not None:
                    z_next = (z_next @ uw) @ uw.T
                a_back = idm_fn(z_roll.to(dtype=idm_dt), z_next.to(dtype=idm_dt)).to(dtype=work_dt)
                cycle_err = cycle_err + (a_back - a_step).square().mean(dim=-1)
                z_roll = z_next

            cycle_err_mat = (cycle_err / float(h_eff)).view(bsz, k_br)
            finite_br = finite_br_input & torch.isfinite(cycle_err_mat)
            if not bool(finite_br.any(dim=1).all().item()):
                raise ValueError(
                    "All candidate teacher_branches produced non-finite values or PRAG cycle error for at least one sample."
                )

            scored = cycle_err_mat.clone()
            if k_br > 1 and float(anchor_preference_margin) > 0.0:
                scored[:, 1:] = scored[:, 1:] + float(anchor_preference_margin)
            # Tiny deterministic tie-break toward lower branch index so exact ties pick branch 0 (+e_0)
            scored = scored + (1.0e-7 * torch.arange(k_br, device=dev, dtype=work_dt).unsqueeze(0))
            scored = torch.where(finite_br, scored, torch.full_like(scored, float("inf")))
            best_idx = scored.argmin(dim=1)
            row_ix = torch.arange(bsz, device=dev)
            best_branch = branches_clean[row_ix, best_idx]
            best_mse = cycle_err_mat[row_ix, best_idx]
        return best_branch, best_idx, best_mse

    def distillation_loss(
        self,
        cond_world: Tensor,
        z_world: Tensor,
        teacher_branches: Tensor,
        predictor_fn: Callable[[Tensor, Tensor], Tensor],
        idm_fn: Callable[[Tensor, Tensor], Tensor],
        *,
        target_chunk: Tensor | None = None,
        u_world: Tensor | None = None,
        teacher_mix: float = 0.35,
        horizon: int = 2,
        anchor_preference_margin: float = 0.01,
        sample_weights: Tensor | None = None,
        valid_mask: Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, PRAGReflowDiagnostics]:
        """Train 1-step Reflow student against `PRAG`-selected teacher branch (`Theorem 19.3`)."""
        if not (math.isfinite(teacher_mix) and 0.0 <= float(teacher_mix) <= 1.0):
            raise ValueError(f"teacher_mix must lie in [0.0, 1.0], got {teacher_mix!r}.")
        if cond_world.ndim != 2 or int(cond_world.shape[1]) != self.cond_dim:
            raise ValueError(
                f"cond_world must have shape [B >= 1, {self.cond_dim}], got {tuple(cond_world.shape)}."
            )
        bsz = int(cond_world.shape[0])
        if bsz < 1:
            raise ValueError("distillation_loss requires batch size B >= 1.")
        if not bool(torch.isfinite(cond_world).all().item()):
            raise ValueError("cond_world contains NaN or Inf values.")

        dev = cond_world.device
        if valid_mask is not None:
            if valid_mask.ndim not in (2, 3) or tuple(int(x) for x in valid_mask.shape[:2]) != (bsz, self.chunk_size):
                raise ValueError(
                    f"valid_mask must have shape [{bsz}, {self.chunk_size}] or "
                    f"[{bsz}, {self.chunk_size}, 1|{self.action_dim}], got {tuple(valid_mask.shape)}."
                )
            if valid_mask.ndim == 3 and int(valid_mask.shape[2]) not in (1, self.action_dim):
                raise ValueError(
                    f"3D valid_mask last dim must be 1 or {self.action_dim}, got {int(valid_mask.shape[2])}."
                )
        if sample_weights is not None:
            if sample_weights.ndim not in (1, 2) or int(sample_weights.numel()) != bsz or int(sample_weights.shape[0]) != bsz:
                raise ValueError(
                    f"sample_weights must have shape [{bsz}] or [{bsz}, 1], got {tuple(sample_weights.shape)}."
                )

        best_branch, _, best_mse = self.select_prag_teacher_branch(
            z_world,
            teacher_branches,
            predictor_fn,
            idm_fn,
            u_world=u_world,
            horizon=horizon,
            anchor_preference_margin=anchor_preference_margin,
        )

        net_dt = self.student_net[0].weight.dtype
        work_dt = (
            torch.float64
            if (
                net_dt == torch.float64
                or cond_world.dtype == torch.float64
                or best_branch.dtype == torch.float64
            )
            else torch.float32
        )
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            best_branch_w = best_branch.to(dtype=work_dt)
            k_br = int(teacher_branches.shape[1])
            if k_br >= 2:
                b0_raw = teacher_branches[:, 0].to(dtype=work_dt).reshape(bsz, -1)
                b1_raw = teacher_branches[:, 1].to(dtype=work_dt).reshape(bsz, -1)
                finite_01 = torch.isfinite(b0_raw).all(dim=-1) & torch.isfinite(b1_raw).all(dim=-1)
                b0 = torch.nan_to_num(b0_raw, nan=0.0, posinf=0.0, neginf=0.0)
                b1 = torch.nan_to_num(b1_raw, nan=0.0, posinf=0.0, neginf=0.0)
                cos_01 = F.cosine_similarity(b0, b1, dim=-1, eps=1.0e-6)
                is_bifurcated = (~finite_01) | (cos_01 < self.bifurcation_cos_cutoff)
            else:
                is_bifurcated = torch.zeros((bsz,), device=dev, dtype=torch.bool)

            if target_chunk is None:
                eff_mix = torch.ones((bsz, 1, 1), device=dev, dtype=work_dt)
                a_target = best_branch_w
            else:
                if target_chunk.shape != (bsz, self.chunk_size, self.action_dim) or target_chunk.device != dev:
                    raise ValueError(
                        f"target_chunk must match shape {(bsz, self.chunk_size, self.action_dim)} on {dev}, "
                        f"got {tuple(target_chunk.shape)}@{target_chunk.device}."
                    )
                if not bool(torch.isfinite(target_chunk).all().item()):
                    raise ValueError("target_chunk contains NaN or Inf values.")
                base_mix = torch.full((bsz,), float(teacher_mix), device=dev, dtype=work_dt)
                # Automatic bifurcation guard (Theorem 19.3): use 100% PRAG-selected branch on symmetric modes!
                eff_mix = torch.where(is_bifurcated, torch.ones_like(base_mix), base_mix).view(bsz, 1, 1)
                a_target = (1.0 - eff_mix) * target_chunk.to(dtype=work_dt) + eff_mix * best_branch_w

            pred_stu = self.predict_one_step(cond_world.to(dtype=work_dt), anchor_index=0)
            per_elem = F.smooth_l1_loss(pred_stu, a_target, beta=self.smooth_l1_beta, reduction="none")

            if valid_mask is not None:
                vm = valid_mask.to(device=dev, dtype=work_dt)
                if vm.ndim == 2:
                    vm = vm.unsqueeze(-1)
                vm_b = vm.expand_as(per_elem)
                row_den = vm_b.sum(dim=(-2, -1))
                per_row = (per_elem * vm_b).sum(dim=(-2, -1)) / row_den.clamp_min(1.0)
                row_has_valid = (row_den > 0.0).to(dtype=work_dt)
            else:
                per_row = per_elem.mean(dim=(-2, -1))
                row_has_valid = torch.ones((bsz,), device=dev, dtype=work_dt)

            if sample_weights is not None:
                sw = sample_weights.reshape(bsz).to(device=dev, dtype=work_dt).clamp_min(0.0) * row_has_valid
                loss = (per_row * sw).sum() / sw.sum().clamp_min(1.0e-6)
            elif valid_mask is not None:
                loss = (per_row * row_has_valid).sum() / row_has_valid.sum().clamp_min(1.0)
            else:
                loss = per_row.mean()

        if return_diagnostics:
            diag = PRAGReflowDiagnostics(
                loss_total=float(loss.detach().item()),
                prag_selected_cycle_mse=float(best_mse.mean().item()),
                bifurcated_fraction=float(is_bifurcated.to(dtype=torch.float32).mean().item()),
                effective_teacher_mix=float(eff_mix.mean().item()),
                student_action_rms=float(pred_stu.detach().square().mean().sqrt().item()),
            )
            return loss, diag
        return loss
