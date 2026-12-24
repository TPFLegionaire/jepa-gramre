"""Multi-Task Shared-Actuator Gramian Co-Training & Zero-Shot Sim-to-Wild Nullspace Invariance (`v1.5.0`, Theorem 17).

Solves three open problems exposed by single-task digital-twin `Sim-to-Real` and action-blind JEPA
supply-demand regularizers (`SADL`, arXiv:2611.21596; `INTACT`, arXiv:2607.26056):
  1. **Multi-Task Shared-Actuator Marchenko-Pastur Recovery (`Theorem 17.1`):**
     Centers static per-task workspace fixture offsets within each task `m in {0, ..., M-1}` and
     pools all `M * N_task` transitions to estimate the shared robot Controllability Gramian
     `W_SNR^shared`. Pooling shrinks the finite-sample Wishart noise edge by `1 / M`, recovering
     fine wrist and gripper joints (`1:30..1:50` visual gain) that fall below the single-task
     Marchenko-Pastur edge, while unmixing nonlinear holonomic ego-shadows across all tasks.
  2. **Undiluted Per-Task Object Observability Union (`Theorem 17.2`):**
     Evaluates ego-holonomy-cleaned Kalman Observability `O_H^(m)` and sparse Fisher-Wachter
     contact-transitive discovery *within* each task `m` (avoiding `1 / M` cross-task dilution
     when task `m` manipulates object `m` while leaving other objects idle), applies a Tracy-Widom
     `sqrt(log M)` multiple-testing union guard, and forms the orthogonal direct sum
     `U_world = U_ctrl^shared (+) orth(U_obj^(0) U ... U U_obj^(M-1))`.
  3. **Zero-Shot `Sim-to-Wild` Nullspace Quenching (`Theorem 17.3 & 17.4a`):**
     Quenches uncontrolled digital-twin table colors, shaders, lighting domes, and wrist-camera
     room-backdrop sweeps in `ker W_H^shared n (n_m ker O_H^(m))`, while coupling BN-free pre-projector
     log-det supply strictly to causal `U_world` demand rather than action-blind full-rank covariance.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from jepa_gramreg.gramreg import controllable_supply_coupling_loss
from jepa_gramreg.numerics import (
    effective_rank,
    ledoit_wolf_covariance,
    no_tf32_float64_context,
)
from jepa_gramreg.subspace_flow import (
    _build_od_ego_poly,
    _orthonormal_cols_sign_canonical,
    align_subspace_procrustes,
    infer_contact_transitive_subspace,
)


@dataclass(frozen=True)
class MultiTaskSubspaceDiagnostics:
    """Telemetry returned by `infer_multitask_world_subspace` (`v1.5.0`, Theorem 17)."""

    num_tasks: int
    total_samples: int
    controllable_rank: int
    pooled_passive_rank: int
    per_task_object_ranks: tuple[int, ...]
    union_object_rank: int
    world_rank: int
    holonomic_shadow_pruned_rank: int
    quenched_null_rank: int
    ambient_dim: int
    shared_ctrl_mp_threshold: float
    single_task_equiv_mp_threshold: float
    ctrl_snr_eigenvalues_desc: tuple[float, ...]


@dataclass(frozen=True)
class MultiTaskGramRegDiagnostics:
    """Telemetry emitted by `multitask_sim2wild_gramreg_loss` (`v1.5.0`, Theorem 17)."""

    loss_total: float
    loss_cov: float
    loss_nullspace: float
    loss_supply: float
    num_tasks: int
    controllable_rank: int
    union_object_rank: int
    world_rank: int
    holonomic_shadow_pruned_rank: int
    quenched_null_rank: int
    effective_rank: float
    shared_ctrl_mp_threshold: float


def _normalize_task_ids(task_ids: Tensor | None, n_rows: int, device: torch.device) -> Tensor:
    if task_ids is None:
        return torch.zeros((n_rows,), device=device, dtype=torch.long)
    tid = task_ids.reshape(-1)
    if int(tid.shape[0]) != n_rows:
        raise ValueError(f"task_ids length {int(tid.shape[0])} must match batch rows {n_rows}.")
    tid_long = tid.to(device=device, dtype=torch.long)
    if tid_long.numel() > 0 and bool((tid_long < 0).any().item()):
        raise ValueError("task_ids must be non-negative integers (>= 0).")
    return tid_long


@torch.no_grad()
def _extract_single_task_passive_directions(
    z0_m: Tensor,
    u0_m: Tensor,
    z1_m: Tensor,
    u_ctrl: Tensor,
    u_rem: Tensor,
    *,
    num_tasks_union: int,
    obs_mp_safety: float,
    ctc_quench_deadzone: bool,
    ctc_state_var_floor: float,
    max_cols: int,
) -> Tensor:
    """Extract ego-holonomy-cleaned task-specific passive object axes in `span(u_rem)` for one task `m`."""
    n_m = int(z0_m.shape[0])
    d_amb = int(z0_m.shape[1])
    d_rem = int(u_rem.shape[1])
    if max_cols <= 0 or d_rem <= 0 or n_m < 28:
        return torch.zeros((d_amb, 0), device=z0_m.device, dtype=torch.float64)

    z0c = z0_m - z0_m.mean(dim=0, keepdim=True)
    z1c = z1_m - z0_m.mean(dim=0, keepdim=True)
    u0c = u0_m - u0_m.mean(dim=0, keepdim=True)

    s0 = z0c @ u_ctrl
    s1 = z1c @ u_ctrl
    qr0 = z0c @ u_rem
    qr1 = z1c @ u_rem

    ps0 = _build_od_ego_poly(s0)
    ps1 = _build_od_ego_poly(s1)
    if ps0.shape[1] > 0:
        g_ps = (ps0.T @ ps0) / float(n_m) + 1.0e-4 * torch.eye(
            ps0.shape[1], device=z0_m.device, dtype=torch.float64
        )
        w_ps = torch.linalg.solve(g_ps, (ps0.T @ qr0) / float(n_m))
        qr0_c = qr0 - ps0 @ w_ps
        qr1_c = qr1 - ps1 @ w_ps
        u_res = u0c - ps0 @ torch.linalg.solve(g_ps, (ps0.T @ u0c) / float(n_m))
    else:
        qr0_c = qr0
        qr1_c = qr1
        u_res = u0c

    qr0_c = qr0_c - qr0_c.mean(dim=0, keepdim=True)
    qr1_c = qr1_c - qr1_c.mean(dim=0, keepdim=True)

    # Include contact-coupling innovation on s1 unexplained by (s0, u0)
    su0 = torch.cat([s0, u0c], dim=-1)
    g_su = (su0.T @ su0) / float(n_m) + 1.0e-3 * torch.eye(
        su0.shape[1], device=z0_m.device, dtype=torch.float64
    )
    s1_res = s1 - su0 @ torch.linalg.solve(g_su, (su0.T @ s1) / float(n_m))
    s1_tot_v = torch.clamp(s1.var(dim=0, unbiased=False), min=1.0e-8)
    s1_keep = (s1_res.var(dim=0, unbiased=False) / s1_tot_v) > 0.12
    y_obs = torch.cat([u_res, s1_res[:, s1_keep]], dim=-1) if bool(s1_keep.any().item()) else u_res
    y_obs = y_obs - y_obs.mean(dim=0, keepdim=True)

    cov_y = (y_obs.T @ y_obs) / float(n_m)
    ev_y, vc_y = torch.linalg.eigh(0.5 * (cov_y + cov_y.T))
    ev_y_max = float(ev_y.max().item()) if ev_y.numel() > 0 else 0.0
    act_y = ev_y > max(1.0e-6, 0.03 * ev_y_max)
    p_yo = int(act_y.sum().item())

    cov_q = (qr0_c.T @ qr0_c) / float(n_m)
    ev_q, vc_q = torch.linalg.eigh(0.5 * (cov_q + cov_q.T))
    ev_q_max = float(ev_q.max().item()) if ev_q.numel() > 0 else 0.0
    var_gate = float(ctc_state_var_floor) if ctc_quench_deadzone else 1.0e-5
    act_q = ev_q > var_gate
    d_rem_o = int(act_q.sum().item())
    if p_yo == 0 or d_rem_o == 0 or ev_q_max <= 1.0e-6:
        return torch.zeros((d_amb, 0), device=z0_m.device, dtype=torch.float64)

    yo_w = (y_obs @ vc_y[:, act_y]) / torch.sqrt(torch.clamp(ev_y[act_y], min=1.0e-8)).unsqueeze(0)
    ev_qa = ev_q[act_q]
    vc_qa = vc_q[:, act_q]
    fl_q = max(0.035 if not ctc_quench_deadzone else 0.14, 0.015 * ev_q_max)
    inv_sq = 1.0 / torch.sqrt(torch.clamp(ev_qa, min=fl_q))
    if ctc_quench_deadzone:
        inv_sq = torch.clamp(ev_qa / max(fl_q, 1.0e-12), 0.0, 1.0) * inv_sq
    mq_sub = vc_qa * inv_sq.unsqueeze(0)
    qr_w = qr0_c @ mq_sub

    g_qo = (qr_w.T @ yo_w) / float(n_m)
    o_mat = g_qo @ g_qo.T
    r2_asc, vo_asc = torch.linalg.eigh(0.5 * (o_mat + o_mat.T))
    r2_desc = torch.clamp(torch.flip(r2_asc, dims=[0]), min=0.0, max=1.0)
    vo_desc = torch.flip(vo_asc, dims=[1])

    # Tracy-Widom sqrt(log M) multiple-testing pad prevents false-positive clutter selection over M tasks
    union_pad = 1.15 + 0.35 * math.sqrt(max(0.0, math.log(float(max(1, num_tasks_union)))))
    n_eff = max(float(n_m - int(u_ctrl.shape[1])), 20.0)
    mp_o = min(
        0.85,
        float(obs_mp_safety) * (((math.sqrt(float(d_rem_o)) + math.sqrt(float(p_yo)) + union_pad) ** 2) / n_eff),
    )

    n_cand = int((r2_desc > mp_o).sum().item())
    cols: list[Tensor] = []
    for j in range(n_cand):
        if len(cols) >= max_cols:
            break
        wj = mq_sub @ vo_desc[:, j : j + 1]
        qo0 = qr0_c @ wj
        qo1 = qr1_c @ wj
        qo0 = qo0 - qo0.mean()
        qo1 = qo1 - qo1.mean()
        den = float(((qo0 ** 2).sum() * (qo1 ** 2).sum()).item()) + 1.0e-12
        pers = float((qo0 * qo1).sum().item() ** 2) / den
        if pers >= 0.38:
            amb_v = u_rem @ wj
            nv = float(amb_v.norm().item())
            if nv > 1.0e-8:
                cols.append(amb_v / nv)

    if not cols:
        return torch.zeros((d_amb, 0), device=z0_m.device, dtype=torch.float64)
    return _orthonormal_cols_sign_canonical(torch.cat(cols, dim=1))


@torch.no_grad()
def infer_multitask_world_subspace(
    z_t: Tensor,
    a_t: Tensor,
    z_next: Tensor,
    *,
    task_ids: Tensor | None = None,
    horizon: int = 5,
    ridge: float = 1.0e-3,
    free_space_quantile: float = 0.68,
    fisher_wachter_safety: float = 1.35,
    impulse_cca_safety: float = 1.65,
    min_contact_event_fraction: float = 0.015,
    obs_mp_safety: float = 1.30,
    ctc_quench_deadzone: bool = False,
    ctc_state_var_floor: float = 0.03,
    ctrl_quenched_var_floor: float = 0.05,
    union_singular_floor: float = 0.25,
    max_world_dim: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, MultiTaskSubspaceDiagnostics]:
    """Infer `U_world = U_ctrl^shared (+) U_obj^union` across `M >= 1` co-trained tasks (`Theorem 17`).

    Returns `(u_world [D, d_w], u_ctrl [D, d_c], u_obj_union [D, d_obj], diagnostics)`.
    """
    if z_t.ndim != 2 or a_t.ndim != 2 or z_next.ndim != 2:
        raise ValueError("z_t, a_t, and z_next must be 2D [N, D] / [N, A] tensors.")
    n_rows, d_amb = int(z_t.shape[0]), int(z_t.shape[1])
    if z_next.shape != (n_rows, d_amb) or int(a_t.shape[0]) != n_rows:
        raise ValueError(
            f"Mismatched transition shapes: z_t={tuple(z_t.shape)}, a_t={tuple(a_t.shape)}, z_next={tuple(z_next.shape)}."
        )
    orig_dt = z_t.dtype if z_t.dtype.is_floating_point else torch.float32
    dev = z_t.device
    tids = _normalize_task_ids(task_ids, n_rows, dev)
    uniq_tasks = torch.unique(tids, sorted=True)
    m_tasks = max(1, int(uniq_tasks.numel()))
    cap = d_amb if max_world_dim is None else max(1, min(d_amb, int(max_world_dim)))

    with no_tf32_float64_context():
        z0 = z_t.detach().to(dtype=torch.float64)
        z1 = z_next.detach().to(dtype=torch.float64)
        u0 = a_t.detach().to(dtype=torch.float64)

        # 1. Subtract per-task static workspace fixture offsets before pooling shared-actuator transitions
        z0_pool = z0.clone()
        z1_pool = z1.clone()
        u0_pool = u0.clone()
        for t_val in uniq_tasks.tolist():
            m_mask = tids == int(t_val)
            n_slice = int(m_mask.sum().item())
            if n_slice >= 2:
                mu_zm = z0[m_mask].mean(dim=0, keepdim=True)
                mu_um = u0[m_mask].mean(dim=0, keepdim=True)
                z0_pool[m_mask] = z0[m_mask] - mu_zm
                z1_pool[m_mask] = z1[m_mask] - mu_zm
                u0_pool[m_mask] = u0[m_mask] - mu_um
            elif n_slice == 1 and m_tasks > 1:
                # Zero uncenterable singleton task slice so static per-task fixture offsets cannot leak into z0_pool
                z0_pool[m_mask] = 0.0
                z1_pool[m_mask] = 0.0
                u0_pool[m_mask] = 0.0

        _, u_ctrl_p, u_pass_p, ctc_diag = infer_contact_transitive_subspace(
            z0_pool,
            u0_pool,
            z1_pool,
            horizon=horizon,
            ridge=ridge,
            free_space_quantile=free_space_quantile,
            fisher_wachter_safety=fisher_wachter_safety,
            impulse_cca_safety=impulse_cca_safety,
            min_contact_event_fraction=min_contact_event_fraction,
            include_precontact_observability=True,
            obs_mp_safety=obs_mp_safety,
            ctc_quench_deadzone=ctc_quench_deadzone,
            ctc_state_var_floor=ctc_state_var_floor,
            ctrl_quenched_var_floor=ctrl_quenched_var_floor,
            max_world_dim=cap,
        )
        uc64 = _orthonormal_cols_sign_canonical(u_ctrl_p.to(dtype=torch.float64))
        u_pass_pool64 = u_pass_p.to(dtype=torch.float64)
        d_ctrl = int(uc64.shape[1])
        d_pool_pass = int(u_pass_pool64.shape[1])

        m_prim = int(u0.shape[1])
        n_avg_task = max(float(n_rows) / float(m_tasks), 16.0)
        mp_1task = 3.2 * (((1.0 + (float(d_amb) / n_avg_task) ** 0.5) ** 2) * (float(m_prim) / n_avg_task))

        rem_budget = max(0, cap - d_ctrl)
        per_task_ranks: list[int] = []

        if rem_budget == 0 or d_ctrl >= d_amb:
            empty_obj = torch.zeros((d_amb, 0), device=dev, dtype=orig_dt)
            diag_cap = MultiTaskSubspaceDiagnostics(
                num_tasks=m_tasks,
                total_samples=n_rows,
                controllable_rank=d_ctrl,
                pooled_passive_rank=0,
                per_task_object_ranks=tuple(0 for _ in range(m_tasks)),
                union_object_rank=0,
                world_rank=d_ctrl,
                holonomic_shadow_pruned_rank=int(ctc_diag.holonomic_shadow_pruned_rank),
                quenched_null_rank=max(0, d_amb - d_ctrl),
                ambient_dim=d_amb,
                shared_ctrl_mp_threshold=float(ctc_diag.ctrl_mp_threshold),
                single_task_equiv_mp_threshold=float(mp_1task),
                ctrl_snr_eigenvalues_desc=ctc_diag.ctrl_snr_eigenvalues_desc,
            )
            return uc64.to(dtype=orig_dt), uc64.to(dtype=orig_dt), empty_obj, diag_cap

        uf_c, _, _ = torch.linalg.svd(uc64, full_matrices=True)
        u_perp = uf_c[:, d_ctrl:]  # [D, d_amb - d_ctrl]

        obj_blocks: list[Tensor] = []
        if d_pool_pass > 0:
            up_orth = u_pass_pool64 - uc64 @ (uc64.T @ u_pass_pool64)
            if float(up_orth.norm().item()) > 1.0e-6:
                obj_blocks.append(_orthonormal_cols_sign_canonical(up_orth))

        if m_tasks == 1:
            per_task_ranks.append(d_pool_pass)
        else:
            for t_val in uniq_tasks.tolist():
                m_mask = tids == int(t_val)
                u_tm = _extract_single_task_passive_directions(
                    z0[m_mask],
                    u0[m_mask],
                    z1[m_mask],
                    uc64,
                    u_perp,
                    num_tasks_union=m_tasks,
                    obs_mp_safety=obs_mp_safety,
                    ctc_quench_deadzone=ctc_quench_deadzone,
                    ctc_state_var_floor=ctc_state_var_floor,
                    max_cols=rem_budget,
                )
                per_task_ranks.append(int(u_tm.shape[1]))
                if u_tm.shape[1] > 0:
                    obj_blocks.append(u_tm)

        if not obj_blocks:
            u_obj64 = torch.zeros((d_amb, 0), device=dev, dtype=torch.float64)
        else:
            cat_obj = torch.cat(obj_blocks, dim=1)
            cat_orth = cat_obj - uc64 @ (uc64.T @ cat_obj)
            # Rank-revealing SVD deduplicates shared object coordinates across tasks while preserving task-unique objects
            u_svd, s_vals, _ = torch.linalg.svd(cat_orth, full_matrices=False)
            keep_s = s_vals > float(union_singular_floor)
            k_obj = min(rem_budget, int(keep_s.sum().item()))
            if k_obj > 0:
                u_obj_raw = u_svd[:, :k_obj]
                u_obj_raw = u_obj_raw - uc64 @ (uc64.T @ u_obj_raw)
                u_obj64 = _orthonormal_cols_sign_canonical(u_obj_raw)
            else:
                u_obj64 = torch.zeros((d_amb, 0), device=dev, dtype=torch.float64)

        d_obj = int(u_obj64.shape[1])
        u_world64 = (
            _orthonormal_cols_sign_canonical(torch.cat([uc64, u_obj64], dim=1))
            if d_obj > 0
            else uc64
        )
        d_world = int(u_world64.shape[1])

    diag = MultiTaskSubspaceDiagnostics(
        num_tasks=m_tasks,
        total_samples=n_rows,
        controllable_rank=d_ctrl,
        pooled_passive_rank=d_pool_pass,
        per_task_object_ranks=tuple(per_task_ranks),
        union_object_rank=d_obj,
        world_rank=d_world,
        holonomic_shadow_pruned_rank=int(ctc_diag.holonomic_shadow_pruned_rank),
        quenched_null_rank=max(0, d_amb - d_world),
        ambient_dim=d_amb,
        shared_ctrl_mp_threshold=float(ctc_diag.ctrl_mp_threshold),
        single_task_equiv_mp_threshold=float(mp_1task),
        ctrl_snr_eigenvalues_desc=ctc_diag.ctrl_snr_eigenvalues_desc,
    )
    return (
        u_world64.to(dtype=orig_dt),
        uc64.to(dtype=orig_dt),
        u_obj64.to(dtype=orig_dt),
        diag,
    )


def multitask_sim2wild_gramreg_loss(
    z_t: Tensor,
    a_t: Tensor,
    z_next: Tensor,
    *,
    task_ids: Tensor | None = None,
    h_t: Tensor | None = None,
    h_next: Tensor | None = None,
    ref_transitions: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    horizon: int = 5,
    temper_alpha: float = 0.25,
    nullspace_weight: float = 0.65,
    ctrl_threshold_rel: float = 1.0e-4,
    passive_var_weight: float = 0.85,
    free_space_quantile: float = 0.68,
    fisher_wachter_safety: float = 1.35,
    impulse_cca_safety: float = 1.65,
    min_contact_event_fraction: float = 0.015,
    obs_mp_safety: float = 1.30,
    ctc_state_var_floor: float = 0.03,
    min_var_per_ctrl_dim: float = 0.85,
    supply_weight: float = 0.35,
    min_supply_floor: float = 0.35,
    logdet_alpha: float = 4.0,
    decorr_weight: float = 0.15,
    ridge: float = 1.0e-3,
    min_shrinkage: float = 1.0e-3,
    quench_nullspace: bool = True,
    prev_anchor_bases: tuple[Tensor | None, Tensor | None] | None = None,
    out_anchor_bases: list[tuple[Tensor, Tensor]] | None = None,
    out_latent_subspace: list[tuple[Tensor, Tensor, MultiTaskSubspaceDiagnostics]] | None = None,
    force_cpu_eigh: bool = False,
) -> tuple[Tensor, MultiTaskGramRegDiagnostics]:
    """Multi-Task Shared-Actuator & `Sim-to-Wild` Nullspace-Quenching JEPA Regularizer (`Theorem 17`)."""
    orig_dtype = z_t.dtype
    out_dtype = orig_dtype if orig_dtype.is_floating_point else torch.float32

    with no_tf32_float64_context():
        z0_64 = z_t.to(dtype=torch.float64)
        z1_64 = z_next.to(dtype=torch.float64)
        u0_64 = a_t.to(dtype=torch.float64)
        n_b, dim = int(z0_64.shape[0]), int(z0_64.shape[1])
        tids_live = _normalize_task_ids(task_ids, n_b, z0_64.device)

        cov_shrunk, _ = ledoit_wolf_covariance(z0_64, min_shrinkage=min_shrinkage)
        s_trace = torch.clamp(torch.trace(cov_shrunk).detach(), min=1.0, max=float(dim) * 4.0)
        use_preproj_anchor = (
            h_t is not None
            and h_next is not None
            and h_t.ndim == 2
            and h_next.shape == h_t.shape
            and int(h_t.shape[0]) == n_b
            and int(h_t.shape[1]) <= dim * 4
        )
        z_target0_64: Tensor | None = None
        z_target1_64: Tensor | None = None
        h_dual0_64: Tensor | None = None

        with torch.no_grad():
            eig_dev = torch.device("cpu") if force_cpu_eigh else z0_64.device
            if use_preproj_anchor:
                assert h_t is not None and h_next is not None
                h0_64 = h_t.detach().to(device=z0_64.device, dtype=torch.float64)
                h1_64 = h_next.detach().to(device=z0_64.device, dtype=torch.float64)
                if ref_transitions is not None and ref_transitions[0].shape[1] == h0_64.shape[1]:
                    z0d = ref_transitions[0].detach().to(device=eig_dev, dtype=torch.float64)
                    u0d = ref_transitions[1].detach().to(device=eig_dev, dtype=torch.float64)
                    z1d = ref_transitions[2].detach().to(device=eig_dev, dtype=torch.float64)
                    tids_d = ref_transitions[3].detach().to(device=eig_dev, dtype=torch.long)
                else:
                    z0d = h0_64.to(device=eig_dev)
                    u0d = u0_64.detach().to(device=eig_dev)
                    z1d = h1_64.to(device=eig_dev)
                    tids_d = tids_live.to(device=eig_dev)
            elif ref_transitions is not None and ref_transitions[0].shape[1] == dim:
                z0d = ref_transitions[0].detach().to(device=eig_dev, dtype=torch.float64)
                u0d = ref_transitions[1].detach().to(device=eig_dev, dtype=torch.float64)
                z1d = ref_transitions[2].detach().to(device=eig_dev, dtype=torch.float64)
                tids_d = ref_transitions[3].detach().to(device=eig_dev, dtype=torch.long)
            else:
                z0d = z0_64.detach().to(device=eig_dev)
                u0d = u0_64.detach().to(device=eig_dev)
                z1d = z1_64.detach().to(device=eig_dev)
                tids_d = tids_live.to(device=eig_dev)

            u_world_eig, u_ctrl_eig, u_pass_eig, mt_diag = infer_multitask_world_subspace(
                z0d,
                u0d,
                z1d,
                task_ids=tids_d,
                horizon=horizon,
                ridge=ridge,
                free_space_quantile=free_space_quantile,
                fisher_wachter_safety=fisher_wachter_safety,
                impulse_cca_safety=impulse_cca_safety,
                min_contact_event_fraction=min_contact_event_fraction,
                obs_mp_safety=obs_mp_safety,
                ctc_quench_deadzone=(not use_preproj_anchor),
                ctc_state_var_floor=ctc_state_var_floor,
                ctrl_quenched_var_floor=1.0e-5 if use_preproj_anchor else 0.05,
                max_world_dim=dim,
            )
            u_ctrl_src = u_ctrl_eig.to(device=z0_64.device, dtype=torch.float64)
            u_pass_src = u_pass_eig.to(device=z0_64.device, dtype=torch.float64)

            if use_preproj_anchor:
                c_k = min(dim, int(u_ctrl_src.shape[1]))
                p_k = min(max(0, dim - c_k), int(u_pass_src.shape[1]))
                u_ctrl_src = u_ctrl_src[:, :c_k]
                u_pass_src = u_pass_src[:, :p_k]

                def _align_partial(u_cur: Tensor, u_prev: Tensor | None) -> Tensor:
                    if u_prev is None or u_cur.shape[0] != u_prev.shape[0]:
                        return u_cur
                    kc = min(int(u_cur.shape[1]), int(u_prev.shape[1]))
                    if kc <= 0:
                        return u_cur
                    u_prev_d = u_prev.to(device=z0_64.device, dtype=torch.float64)
                    if int(u_cur.shape[1]) == int(u_prev.shape[1]):
                        ua, _ = align_subspace_procrustes(u_cur, u_prev_d)
                        blended = 0.75 * u_prev_d + 0.25 * ua
                        ub_s, _, vhb_s = torch.linalg.svd(blended, full_matrices=False)
                        return ub_s @ vhb_s
                    ov = u_cur.T @ u_prev_d[:, :kc]
                    u_o, _, vh_o = torch.linalg.svd(ov, full_matrices=True)
                    first_kc = u_o[:, :kc] @ vh_o
                    r_full = torch.cat([first_kc, u_o[:, kc:]], dim=1) if int(u_cur.shape[1]) > kc else first_kc
                    return u_cur @ r_full

                if prev_anchor_bases is not None:
                    prev_uc, prev_up = prev_anchor_bases
                    u_ctrl_src = _align_partial(u_ctrl_src, prev_uc)
                    u_pass_src = _align_partial(u_pass_src, prev_up)
                if out_anchor_bases is not None:
                    out_anchor_bases.append((u_ctrl_src.detach().clone(), u_pass_src.detach().clone()))

                h_ref_64 = z0d.to(device=z0_64.device, dtype=torch.float64)
                mu_h = h_ref_64.mean(dim=0, keepdim=True)
                eye_d = torch.eye(dim, device=z0_64.device, dtype=torch.float64)

                def _whiten_proj(u_b: Tensor) -> tuple[Tensor, Tensor]:
                    k_b = int(u_b.shape[1])
                    if k_b == 0:
                        empty = torch.zeros((n_b, 0), device=z0_64.device, dtype=torch.float64)
                        return empty, empty
                    s_ref = (h_ref_64 - mu_h) @ u_b
                    cov_r = (s_ref.T @ s_ref) / float(max(1, int(s_ref.shape[0]))) + 1.0e-5 * torch.eye(
                        k_b, device=z0_64.device, dtype=torch.float64
                    )
                    ev_r, vc_r = torch.linalg.eigh(0.5 * (cov_r + cov_r.T))
                    m_w = (vc_r * (1.0 / torch.sqrt(torch.clamp(ev_r, min=1.0e-6))).unsqueeze(0)) @ vc_r.T
                    return ((h0_64 - mu_h) @ u_b) @ m_w, ((h1_64 - mu_h) @ u_b) @ m_w

                sc0_w, sc1_w = _whiten_proj(u_ctrl_src)
                sp0_w, sp1_w = _whiten_proj(u_pass_src)
                u_ctrl_64 = eye_d[:, :c_k]
                u_pass_64 = eye_d[:, c_k : c_k + p_k]
            else:
                u_ctrl_64 = u_ctrl_src
                u_pass_64 = u_pass_src
                sc0_w = sc1_w = sp0_w = sp1_w = torch.zeros((n_b, 0), device=z0_64.device, dtype=torch.float64)
                if out_latent_subspace is not None:
                    out_latent_subspace.append(
                        (
                            u_world_eig.detach().to(dtype=out_dtype),
                            u_ctrl_eig.detach().to(dtype=out_dtype),
                            mt_diag,
                        )
                    )

            ctrl_count = int(u_ctrl_64.shape[1])
            pass_count = int(u_pass_64.shape[1])
            holo_pruned = int(mt_diag.holonomic_shadow_pruned_rank)

            if ctrl_count > 0 and mt_diag.ctrl_snr_eigenvalues_desc:
                snr_avail = min(ctrl_count, len(mt_diag.ctrl_snr_eigenvalues_desc))
                snr_raw = torch.tensor(
                    mt_diag.ctrl_snr_eigenvalues_desc[:snr_avail],
                    device=z0_64.device,
                    dtype=torch.float64,
                )
                if snr_avail < ctrl_count:
                    pad = torch.full(
                        (ctrl_count - snr_avail,),
                        float(snr_raw[-1].item()),
                        device=z0_64.device,
                        dtype=torch.float64,
                    )
                    snr_raw = torch.cat([snr_raw, pad], dim=0)
                rel_keep = snr_raw >= float(ctrl_threshold_rel) * torch.clamp(snr_raw[0], min=1.0e-8)
                if not bool(rel_keep.all().item()):
                    snr_raw = snr_raw[rel_keep]
                    if use_preproj_anchor:
                        if sc0_w.shape[1] == rel_keep.shape[0]:
                            sc0_w = sc0_w[:, rel_keep]
                            sc1_w = sc1_w[:, rel_keep]
                        ctrl_count = int(sc0_w.shape[1])
                        u_ctrl_64 = eye_d[:, :ctrl_count]
                        p_k_new = min(max(0, dim - ctrl_count), int(sp0_w.shape[1]))
                        sp0_w = sp0_w[:, :p_k_new]
                        sp1_w = sp1_w[:, :p_k_new]
                        u_pass_64 = eye_d[:, ctrl_count : ctrl_count + p_k_new]
                        pass_count = p_k_new
                    else:
                        u_ctrl_64 = u_ctrl_64[:, rel_keep]
                        ctrl_count = int(u_ctrl_64.shape[1])
            else:
                snr_raw = torch.ones((max(1, ctrl_count),), device=z0_64.device, dtype=torch.float64)

            world_count = ctrl_count + pass_count
            if ctrl_count == 0:
                sigma_target = torch.eye(dim, device=z0_64.device, dtype=torch.float64) * (s_trace / float(dim))
                u_world_active: Tensor | None = None
            else:
                pos_ctrl = torch.clamp(snr_raw, min=1.0e-8)
                l_ref = torch.clamp(torch.median(pos_ctrl), min=1.0e-8)
                raw_w_ctrl = 1.0 + float(temper_alpha) * torch.log1p(pos_ctrl / l_ref)

                s_min_floor = max(1.0, float(world_count) * float(min_var_per_ctrl_dim))
                s_base = (
                    torch.tensor(s_min_floor, device=z0_64.device, dtype=torch.float64)
                    if use_preproj_anchor
                    else s_trace
                )
                s_eff = torch.clamp(s_base, min=s_min_floor, max=float(dim) * 4.0)
                if pass_count > 0 and u_pass_64.shape[1] == pass_count:
                    pass_raw_val = float(passive_var_weight) * float(raw_w_ctrl.mean().item())
                    raw_pass = torch.full((pass_count,), pass_raw_val, device=z0_64.device, dtype=torch.float64)
                    raw_all = torch.cat([raw_w_ctrl, raw_pass], dim=0)
                    w_all = s_eff * (raw_all / torch.clamp(raw_all.sum(), min=1.0e-8))
                    u_world_active = torch.cat([u_ctrl_64, u_pass_64], dim=1)
                    w_active = w_all
                    sigma_target = (u_world_active * w_all.unsqueeze(0)) @ u_world_active.T
                else:
                    w_ctrl = s_eff * (raw_w_ctrl / torch.clamp(raw_w_ctrl.sum(), min=1.0e-8))
                    u_world_active = u_ctrl_64
                    w_active = w_ctrl
                    sigma_target = (u_ctrl_64 * w_ctrl.unsqueeze(0)) @ u_ctrl_64.T

                if use_preproj_anchor and world_count > 0:
                    sw0 = torch.cat([sc0_w, sp0_w], dim=1) if pass_count > 0 else sc0_w
                    sw1 = torch.cat([sc1_w, sp1_w], dim=1) if pass_count > 0 else sc1_w
                    scale_w = torch.sqrt(torch.clamp(w_active, min=1.0e-6)).unsqueeze(0)
                    z_target0_64 = (sw0 * scale_w) @ u_world_active.T
                    z_target1_64 = (sw1 * scale_w) @ u_world_active.T
                    d_h = int(h_ref_64.shape[1])
                    hc_ref = h_ref_64 - mu_h
                    cov_href = (hc_ref.T @ hc_ref) / float(max(1, int(hc_ref.shape[0]))) + 1.0e-4 * torch.eye(
                        d_h, device=z0_64.device, dtype=torch.float64
                    )
                    h_dual0_64 = torch.linalg.solve(cov_href, (h0_64 - mu_h).T).T

                sigma_target = 0.5 * (sigma_target + sigma_target.T)
                if not quench_nullspace and u_world_active is not None:
                    p_perp = torch.eye(dim, device=z0_64.device, dtype=torch.float64) - (
                        u_world_active @ u_world_active.T
                    )
                    sigma_target = 0.5 * (sigma_target + p_perp @ cov_shrunk.detach() @ p_perp + (sigma_target + p_perp @ cov_shrunk.detach() @ p_perp).T)

        loss_cov64 = F.mse_loss(cov_shrunk, sigma_target.detach())
        n_null = dim - world_count if (ctrl_count > 0 and quench_nullspace) else 0
        if u_world_active is not None and n_null > 0 and nullspace_weight > 0.0:
            zc = z0_64 - z0_64.mean(dim=0, keepdim=True)
            proj_world = (zc @ u_world_active.detach()) @ u_world_active.detach().T
            z_null = zc - proj_world
            loss_null64 = torch.sum(z_null * z_null) / float(n_b * n_null)
        else:
            loss_null64 = torch.zeros((), device=z0_64.device, dtype=torch.float64)

        if z_target0_64 is not None and z_target1_64 is not None and quench_nullspace:
            mu_z = z0_64.mean(dim=0, keepdim=True)
            err0_64 = (z0_64 - mu_z) - z_target0_64.detach()
            loss_align64 = 0.5 * (
                F.mse_loss(err0_64, torch.zeros_like(err0_64))
                + F.mse_loss(z1_64 - mu_z.detach(), z_target1_64.detach())
            )
            if h_dual0_64 is not None:
                oblique_grad_mat = (h_dual0_64.detach().T @ err0_64) / float(max(1, n_b))
                loss_align64 = loss_align64 + 2.5 * torch.mean(oblique_grad_mat * oblique_grad_mat)
            loss_gram64 = 2.0 * loss_align64 + float(nullspace_weight) * loss_null64
        else:
            loss_gram64 = loss_cov64 + float(nullspace_weight) * loss_null64

    backbone_feats = h_t if h_t is not None else z_t
    if supply_weight > 0.0:
        sup_dim = int(backbone_feats.shape[1])
        sup_rank = max(1, min(sup_dim, world_count))
        loss_sup, _, _, _ = controllable_supply_coupling_loss(
            backbone_feats,
            controllable_rank=sup_rank,
            latent_dim=sup_dim,
            min_supply_floor=min_supply_floor,
            logdet_alpha=logdet_alpha,
            decorr_weight=decorr_weight,
        )
        total_out = loss_gram64.to(dtype=out_dtype) + float(supply_weight) * loss_sup.to(dtype=out_dtype)
        sup_val = float(loss_sup.detach().item())
    else:
        total_out = loss_gram64.to(dtype=out_dtype)
        sup_val = 0.0

    diag = MultiTaskGramRegDiagnostics(
        loss_total=float(total_out.detach().item()),
        loss_cov=float(loss_cov64.detach().item()),
        loss_nullspace=float(loss_null64.detach().item()),
        loss_supply=sup_val,
        num_tasks=int(mt_diag.num_tasks),
        controllable_rank=ctrl_count,
        union_object_rank=pass_count,
        world_rank=world_count,
        holonomic_shadow_pruned_rank=holo_pruned,
        quenched_null_rank=max(0, dim - world_count),
        effective_rank=effective_rank(z_t),
        shared_ctrl_mp_threshold=float(mt_diag.shared_ctrl_mp_threshold),
    )
    return total_out, diag


class MultiTaskSharedActuatorGramReg(nn.Module):
    """Multi-Task Shared-Actuator & `Sim-to-Wild` JEPA Regularizer (`v1.5.0`, Theorem 17).

    Maintains an optional task-tagged rolling FIFO transition window (`window_size=512`) so small
    multi-task SGD minibatches accumulate `M * N` shared-actuator Controllability Gramian power and
    per-task Kalman Observability power while differentiating strictly through the live minibatch.
    """

    def __init__(
        self,
        *,
        horizon: int = 5,
        temper_alpha: float = 0.25,
        nullspace_weight: float = 0.65,
        ctrl_threshold_rel: float = 1.0e-4,
        passive_var_weight: float = 0.85,
        free_space_quantile: float = 0.68,
        fisher_wachter_safety: float = 1.35,
        impulse_cca_safety: float = 1.65,
        min_contact_event_fraction: float = 0.015,
        obs_mp_safety: float = 1.30,
        ctc_state_var_floor: float = 0.03,
        min_var_per_ctrl_dim: float = 0.85,
        supply_weight: float = 0.35,
        min_supply_floor: float = 0.35,
        logdet_alpha: float = 4.0,
        decorr_weight: float = 0.15,
        ridge: float = 1.0e-3,
        window_size: int = 512,
        force_cpu_eigh: bool = False,
    ) -> None:
        super().__init__()
        if not (math.isfinite(min_contact_event_fraction) and 0.0 <= float(min_contact_event_fraction) < 1.0):
            raise ValueError(
                f"min_contact_event_fraction must be finite in [0.0, 1.0), got {min_contact_event_fraction!r}."
            )
        self.horizon = int(horizon)
        self.temper_alpha = float(temper_alpha)
        self.nullspace_weight = float(nullspace_weight)
        self.ctrl_threshold_rel = float(ctrl_threshold_rel)
        self.passive_var_weight = float(passive_var_weight)
        self.free_space_quantile = float(free_space_quantile)
        self.fisher_wachter_safety = float(fisher_wachter_safety)
        self.impulse_cca_safety = float(impulse_cca_safety)
        self.min_contact_event_fraction = float(min_contact_event_fraction)
        self.obs_mp_safety = float(obs_mp_safety)
        self.ctc_state_var_floor = float(ctc_state_var_floor)
        self.min_var_per_ctrl_dim = float(min_var_per_ctrl_dim)
        self.supply_weight = float(supply_weight)
        self.min_supply_floor = float(min_supply_floor)
        self.logdet_alpha = float(logdet_alpha)
        self.decorr_weight = float(decorr_weight)
        self.ridge = float(ridge)
        self.window_size = max(0, int(window_size))
        self.force_cpu_eigh = bool(force_cpu_eigh)

        self.last_diagnostics: MultiTaskGramRegDiagnostics | None = None
        self.last_latent_subspace: tuple[Tensor, Tensor, MultiTaskSubspaceDiagnostics] | None = None
        self._buf_z0: Tensor | None = None
        self._buf_u0: Tensor | None = None
        self._buf_z1: Tensor | None = None
        self._buf_tid: Tensor | None = None
        self._prev_uc_src: Tensor | None = None
        self._prev_up_src: Tensor | None = None

    def reset_window(self) -> None:
        self._buf_z0 = None
        self._buf_u0 = None
        self._buf_z1 = None
        self._buf_tid = None
        self._prev_uc_src = None
        self._prev_up_src = None
        self.last_latent_subspace = None

    @torch.no_grad()
    def _update_and_get_window(
        self,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        task_ids: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor] | None:
        if self.window_size <= 0 or int(z_t.shape[0]) >= self.window_size:
            return None
        z0d = z_t.detach().to(dtype=torch.float32)
        u0d = a_t.detach().to(dtype=torch.float32)
        z1d = z_next.detach().to(dtype=torch.float32)
        tidd = task_ids.detach().to(dtype=torch.long)

        if not self.training:
            if (
                self._buf_z0 is not None
                and self._buf_u0 is not None
                and self._buf_z1 is not None
                and self._buf_tid is not None
                and self._buf_z0.device == z0d.device
                and self._buf_z0.shape[1] == z0d.shape[1]
                and self._buf_u0.shape[1] == u0d.shape[1]
            ):
                return (
                    torch.cat([self._buf_z0, z0d], dim=0)[-self.window_size :],
                    torch.cat([self._buf_u0, u0d], dim=0)[-self.window_size :],
                    torch.cat([self._buf_z1, z1d], dim=0)[-self.window_size :],
                    torch.cat([self._buf_tid, tidd], dim=0)[-self.window_size :],
                )
            return None

        if (
            self._buf_z0 is None
            or self._buf_u0 is None
            or self._buf_z1 is None
            or self._buf_tid is None
            or self._buf_z0.device != z0d.device
            or self._buf_z0.shape[1] != z0d.shape[1]
            or self._buf_u0.shape[1] == 0
            or self._buf_u0.shape[1] != u0d.shape[1]
        ):
            self._buf_z0 = z0d[-self.window_size :].clone()
            self._buf_u0 = u0d[-self.window_size :].clone()
            self._buf_z1 = z1d[-self.window_size :].clone()
            self._buf_tid = tidd[-self.window_size :].clone()
        else:
            self._buf_z0 = torch.cat([self._buf_z0, z0d], dim=0)[-self.window_size :].clone()
            self._buf_u0 = torch.cat([self._buf_u0, u0d], dim=0)[-self.window_size :].clone()
            self._buf_z1 = torch.cat([self._buf_z1, z1d], dim=0)[-self.window_size :].clone()
            self._buf_tid = torch.cat([self._buf_tid, tidd], dim=0)[-self.window_size :].clone()
        return self._buf_z0, self._buf_u0, self._buf_z1, self._buf_tid

    def get_window_transitions(
        self,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        task_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        tids = _normalize_task_ids(task_ids, int(z_t.shape[0]), z_t.device)
        if (
            self._buf_z0 is not None
            and self._buf_u0 is not None
            and self._buf_z1 is not None
            and self._buf_tid is not None
            and self._buf_z0.device == z_t.device
            and self._buf_z0.shape[1] == z_t.shape[1]
            and self._buf_u0.shape[1] == a_t.shape[1]
            and int(self._buf_z0.shape[0]) > int(z_t.shape[0])
        ):
            return self._buf_z0, self._buf_u0, self._buf_z1, self._buf_tid
        return z_t.detach(), a_t.detach(), z_next.detach(), tids.detach()

    def forward(
        self,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        *,
        task_ids: Tensor | None = None,
        h_t: Tensor | None = None,
        h_next: Tensor | None = None,
        update_window: bool = True,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, MultiTaskGramRegDiagnostics]:
        tids = _normalize_task_ids(task_ids, int(z_t.shape[0]), z_t.device)
        use_h_win = (
            h_t is not None
            and h_next is not None
            and h_t.ndim == 2
            and h_next.shape == h_t.shape
            and int(h_t.shape[0]) == int(z_t.shape[0])
            and int(h_t.shape[1]) <= int(z_t.shape[1]) * 4
        )
        win_0 = h_t if use_h_win else z_t
        win_1 = h_next if use_h_win else z_next
        assert win_0 is not None and win_1 is not None
        if update_window:
            ref_tr = self._update_and_get_window(win_0, a_t, win_1, tids)
        elif (
            self.window_size > 0
            and self._buf_z0 is not None
            and self._buf_u0 is not None
            and self._buf_z1 is not None
            and self._buf_tid is not None
        ):
            ref_tr = (self._buf_z0, self._buf_u0, self._buf_z1, self._buf_tid)
        else:
            ref_tr = None
        quench_active = True
        if ref_tr is not None and self.window_size > 0:
            warmup_target = min(self.window_size, 256)
            if int(ref_tr[0].shape[0]) < warmup_target:
                quench_active = False
        out_bases: list[tuple[Tensor, Tensor]] = []
        out_lat: list[tuple[Tensor, Tensor, MultiTaskSubspaceDiagnostics]] = []
        loss, diag = multitask_sim2wild_gramreg_loss(
            z_t,
            a_t,
            z_next,
            task_ids=tids,
            h_t=h_t,
            h_next=h_next,
            ref_transitions=ref_tr,
            horizon=self.horizon,
            temper_alpha=self.temper_alpha,
            nullspace_weight=self.nullspace_weight,
            ctrl_threshold_rel=self.ctrl_threshold_rel,
            passive_var_weight=self.passive_var_weight,
            free_space_quantile=self.free_space_quantile,
            fisher_wachter_safety=self.fisher_wachter_safety,
            impulse_cca_safety=self.impulse_cca_safety,
            min_contact_event_fraction=self.min_contact_event_fraction,
            obs_mp_safety=self.obs_mp_safety,
            ctc_state_var_floor=self.ctc_state_var_floor,
            min_var_per_ctrl_dim=self.min_var_per_ctrl_dim,
            supply_weight=self.supply_weight,
            min_supply_floor=self.min_supply_floor,
            logdet_alpha=self.logdet_alpha,
            decorr_weight=self.decorr_weight,
            ridge=self.ridge,
            quench_nullspace=quench_active,
            prev_anchor_bases=(self._prev_uc_src, self._prev_up_src),
            out_anchor_bases=out_bases if self.training else None,
            out_latent_subspace=out_lat,
            force_cpu_eigh=self.force_cpu_eigh,
        )
        if out_bases:
            self._prev_uc_src, self._prev_up_src = out_bases[-1]
        self.last_latent_subspace = out_lat[-1] if out_lat else None
        self.last_diagnostics = diag
        if return_diagnostics:
            return loss, diag
        return loss
