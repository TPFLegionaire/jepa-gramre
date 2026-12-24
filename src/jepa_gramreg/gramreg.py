"""Balanced-GramReg: Log-tempered controllability-Gramian spectral regularization for JEPAs."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from jepa_gramreg.numerics import (
    bn_free_logdet_capacity,
    compute_gramian_spectrum_fast,
    effective_rank,
    estimate_linear_dynamics_ridge,
    ledoit_wolf_covariance,
    no_tf32_float64_context,
    safe_symmetric_eigh,
    solve_discrete_lqr_guarded,
)


@dataclass(frozen=True)
class GramRegDiagnostics:
    """Structured telemetry emitted by BalancedGramReg on every forward evaluation."""

    loss_total: float
    loss_cov: float
    loss_nullspace: float
    effective_rank: float
    controllable_rank: int
    dynamics_r2: float
    shrinkage_delta: float
    gramian_condition_number: float
    riccati_converged: bool
    riccati_residual: float


def balanced_gramreg_loss(
    z_t: Tensor,
    a_t: Tensor,
    z_next: Tensor,
    *,
    horizon: int = 6,
    temper_alpha: float = 0.25,
    nullspace_weight: float = 0.40,
    ctrl_threshold_rel: float = 1.0e-3,
    ridge: float = 1.0e-3,
    min_shrinkage: float = 1.0e-3,
    differentiable_gramian: bool = False,
    verify_riccati: bool = False,
    max_riccati_residual: float = 1.0e-4,
    force_cpu_eigh: bool = False,
    min_var_per_ctrl_dim: float = 0.0,
) -> tuple[Tensor, GramRegDiagnostics]:
    """Compute Balanced-GramReg loss in guarded float64, safe for bf16/fp16 and ViT D >> m*H.

    Constructs the basis-invariant log-tempered controllability-Gramian covariance target:
        Sigma_Gram = U_ctrl diag(w_ctrl) U_ctrl^T
    where w_k = S_trace * (1 + alpha * log(1 + lambda_k / lambda_ref)) / Z_norm on controllable
    directions (`lambda_k > ctrl_threshold_rel * lambda_max`), while quenching variance in the
    orthogonal uncontrollable nullspace `(I - U_ctrl U_ctrl^T)` without materializing a D x D
    nullspace basis when `m * H < D`.
    """
    orig_dtype = z_t.dtype
    out_dtype = orig_dtype if orig_dtype.is_floating_point else torch.float32

    with no_tf32_float64_context():
        z0_64 = z_t.to(dtype=torch.float64)
        z1_64 = z_next.to(dtype=torch.float64)
        u0_64 = a_t.to(dtype=torch.float64)
        dim = z0_64.shape[1]

        cov_shrunk, shrinkage = ledoit_wolf_covariance(z0_64, min_shrinkage=min_shrinkage)
        s_trace = torch.clamp(torch.trace(cov_shrunk).detach(), min=1.0, max=float(dim) * 4.0)

        if differentiable_gramian:
            a_mat, b_mat, dyn_r2 = estimate_linear_dynamics_ridge(z0_64, u0_64, z1_64, ridge=ridge)
        else:
            with torch.no_grad():
                a_mat, b_mat, dyn_r2 = estimate_linear_dynamics_ridge(
                    z0_64.detach(), u0_64.detach(), z1_64.detach(), ridge=ridge
                )

        riccati_ok = True
        riccati_res = 0.0
        if verify_riccati:
            with torch.no_grad():
                ric = solve_discrete_lqr_guarded(
                    a_mat.detach(),
                    b_mat.detach(),
                    tol=max_riccati_residual,
                )
                riccati_ok = ric.converged
                riccati_res = ric.rel_residual

        if differentiable_gramian:
            # Differentiable path uses Lorentzian-damped SafeSymmetricEigh on W_H
            from jepa_gramreg.numerics import compute_controllability_gramian

            _, gramian = compute_controllability_gramian(a_mat, b_mat, horizon=horizon)
            eigvals_all, eigvecs_all = safe_symmetric_eigh(gramian, force_cpu_eigh=force_cpu_eigh)
            eigvals_r = torch.clamp(eigvals_all.to(dtype=torch.float64), min=0.0)
            u_r = eigvecs_all.to(dtype=torch.float64)
        else:
            eigvals_r, u_r = compute_gramian_spectrum_fast(
                a_mat,
                b_mat,
                horizon=horizon,
                force_cpu_eigh=force_cpu_eigh,
            )

        l_max = torch.clamp(eigvals_r.max(), min=1.0e-8)
        ctrl_mask = eigvals_r > (ctrl_threshold_rel * l_max)
        ctrl_count = int(ctrl_mask.sum().detach().item())

        if not riccati_ok or ctrl_count == 0:
            # Fail-safe fallback when early random (A_z, B_z) is unstabilizable or zero-gain:
            # preserve unit floor variance without injecting corrupted Gramian directions.
            sigma_target = torch.eye(dim, device=z0_64.device, dtype=torch.float64) * (s_trace / float(dim))
            loss_cov64 = F.mse_loss(cov_shrunk, sigma_target)
            loss_null64 = torch.zeros((), device=z0_64.device, dtype=torch.float64)
            cond_num = float("inf") if ctrl_count == 0 else 1.0
        else:
            pos_ctrl = eigvals_r[ctrl_mask]
            l_ref = torch.clamp(torch.median(pos_ctrl).detach(), min=1.0e-8)
            cond_num = float((pos_ctrl.max() / torch.clamp(pos_ctrl.min(), min=1.0e-12)).detach().item())

            raw_w = torch.where(
                ctrl_mask,
                1.0 + float(temper_alpha) * torch.log1p(eigvals_r / l_ref),
                torch.zeros_like(eigvals_r),
            )
            s_eff = torch.clamp(
                s_trace,
                min=max(1.0, float(ctrl_count) * float(min_var_per_ctrl_dim)),
                max=float(dim) * 4.0,
            )
            w_eig = s_eff * (raw_w / torch.clamp(raw_w.sum(), min=1.0e-8))

            # Basis-invariant target covariance: Sigma_Gram = U_r diag(w_eig) U_r^T
            sigma_target = (u_r * w_eig.unsqueeze(0)) @ u_r.T
            sigma_target = 0.5 * (sigma_target + sigma_target.T)
            if not differentiable_gramian:
                sigma_target = sigma_target.detach()

            loss_cov64 = F.mse_loss(cov_shrunk, sigma_target)

            # Quench orthogonal uncontrollable nullspace without building D x (D - r) basis:
            # ||z_c (I - U_ctrl U_ctrl^T)||_F^2 / (B * (D - ctrl_count))
            n_null = dim - ctrl_count
            if n_null > 0 and nullspace_weight > 0.0:
                u_ctrl_active = u_r[:, ctrl_mask]
                if not differentiable_gramian:
                    u_ctrl_active = u_ctrl_active.detach()
                zc = z0_64 - z0_64.mean(dim=0, keepdim=True)
                proj_ctrl = (zc @ u_ctrl_active) @ u_ctrl_active.T
                z_null = zc - proj_ctrl
                loss_null64 = torch.sum(z_null * z_null) / float(z0_64.shape[0] * n_null)
            else:
                loss_null64 = torch.zeros((), device=z0_64.device, dtype=torch.float64)

        total64 = loss_cov64 + float(nullspace_weight) * loss_null64

    diag = GramRegDiagnostics(
        loss_total=float(total64.detach().item()),
        loss_cov=float(loss_cov64.detach().item()),
        loss_nullspace=float(loss_null64.detach().item()),
        effective_rank=effective_rank(z_t),
        controllable_rank=ctrl_count,
        dynamics_r2=dyn_r2,
        shrinkage_delta=shrinkage,
        gramian_condition_number=cond_num,
        riccati_converged=riccati_ok,
        riccati_residual=riccati_res,
    )
    return total64.to(dtype=out_dtype), diag


class BalancedGramReg(nn.Module):
    """Drop-in PyTorch regularizer replacing isotropic VICReg/SIGReg covariance penalties."""

    def __init__(
        self,
        *,
        horizon: int = 6,
        temper_alpha: float = 0.25,
        nullspace_weight: float = 0.40,
        ctrl_threshold_rel: float = 1.0e-3,
        ridge: float = 1.0e-3,
        min_shrinkage: float = 1.0e-3,
        differentiable_gramian: bool = False,
        verify_riccati: bool = False,
        max_riccati_residual: float = 1.0e-4,
        force_cpu_eigh: bool = False,
        min_var_per_ctrl_dim: float = 0.0,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.temper_alpha = temper_alpha
        self.nullspace_weight = nullspace_weight
        self.ctrl_threshold_rel = ctrl_threshold_rel
        self.ridge = ridge
        self.min_shrinkage = min_shrinkage
        self.differentiable_gramian = differentiable_gramian
        self.verify_riccati = verify_riccati
        self.max_riccati_residual = max_riccati_residual
        self.force_cpu_eigh = force_cpu_eigh
        self.min_var_per_ctrl_dim = float(min_var_per_ctrl_dim)
        self.last_diagnostics: GramRegDiagnostics | None = None

    def forward(
        self,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        *,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, GramRegDiagnostics]:
        loss, diag = balanced_gramreg_loss(
            z_t,
            a_t,
            z_next,
            horizon=self.horizon,
            temper_alpha=self.temper_alpha,
            nullspace_weight=self.nullspace_weight,
            ctrl_threshold_rel=self.ctrl_threshold_rel,
            ridge=self.ridge,
            min_shrinkage=self.min_shrinkage,
            differentiable_gramian=self.differentiable_gramian,
            verify_riccati=self.verify_riccati,
            max_riccati_residual=self.max_riccati_residual,
            force_cpu_eigh=self.force_cpu_eigh,
            min_var_per_ctrl_dim=self.min_var_per_ctrl_dim,
        )
        self.last_diagnostics = diag
        if return_diagnostics:
            return loss, diag
        return loss


@dataclass(frozen=True)
class SupplyCoupledDiagnostics:
    """Telemetry for BN-free controllable supply-demand coupling (`v0.4.0`)."""

    loss_total: float
    loss_gramreg: float
    loss_supply: float
    loss_decorr: float
    backbone_supply_k: float
    controllable_demand_q: float
    gramreg_diag: GramRegDiagnostics


def controllable_supply_coupling_loss(
    h_t: Tensor,
    *,
    controllable_rank: int,
    latent_dim: int,
    min_supply_floor: float = 0.35,
    logdet_alpha: float = 4.0,
    decorr_weight: float = 0.15,
    eps: float = 1.0e-2,
) -> tuple[Tensor, Tensor, float, float]:
    """BatchNorm-free pre-projector supply penalty coupled strictly to controllable demand.

    Prevents pre-projector backbone `H` rank collapse across seeds (`SADL`, arXiv:2611.21596)
    without `BatchNorm1d` temporal leakage (Issue #8), without cached `D(0)` shape drift (Issue #9),
    and without rewarding uncontrollable background features (`arXiv:2612.26987` Theorem 10).
    """
    supply_k, decorr_loss = bn_free_logdet_capacity(h_t, alpha=logdet_alpha)
    ctrl_share = float(controllable_rank) / float(max(latent_dim, 1))
    demand_q = max(float(min_supply_floor), min(1.0, ctrl_share))

    q_t = torch.tensor(demand_q, device=h_t.device, dtype=torch.float64)
    k_64 = supply_k.to(dtype=torch.float64)
    hinge = F.relu(torch.log((q_t + float(eps)) / (k_64 + float(eps)))) ** 2
    supply_pen = (hinge + float(decorr_weight) * decorr_loss.to(dtype=torch.float64)).to(dtype=supply_k.dtype)
    return supply_pen, decorr_loss, float(supply_k.detach().item()), demand_q


class SupplyCoupledBalancedGramReg(nn.Module):
    """Couples BN-free pre-projector `H` supply (`SADL`/`J_0`) with `BalancedGramReg` demand on `Z`."""

    def __init__(
        self,
        *,
        horizon: int = 6,
        temper_alpha: float = 0.25,
        nullspace_weight: float = 0.40,
        ctrl_threshold_rel: float = 1.0e-3,
        supply_weight: float = 0.50,
        min_supply_floor: float = 0.35,
        logdet_alpha: float = 4.0,
        decorr_weight: float = 0.15,
        ridge: float = 1.0e-3,
        force_cpu_eigh: bool = False,
        min_var_per_ctrl_dim: float = 0.0,
    ) -> None:
        super().__init__()
        self.gramreg = BalancedGramReg(
            horizon=horizon,
            temper_alpha=temper_alpha,
            nullspace_weight=nullspace_weight,
            ctrl_threshold_rel=ctrl_threshold_rel,
            ridge=ridge,
            force_cpu_eigh=force_cpu_eigh,
            min_var_per_ctrl_dim=min_var_per_ctrl_dim,
        )
        self.supply_weight = float(supply_weight)
        self.min_supply_floor = float(min_supply_floor)
        self.logdet_alpha = float(logdet_alpha)
        self.decorr_weight = float(decorr_weight)
        self.last_diagnostics: SupplyCoupledDiagnostics | None = None

    def forward(
        self,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        *,
        h_t: Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, SupplyCoupledDiagnostics]:
        loss_gram, g_diag = self.gramreg(z_t, a_t, z_next, return_diagnostics=True)
        backbone_feats = h_t if h_t is not None else z_t

        if self.supply_weight > 0.0:
            loss_sup, loss_dec, sup_k, dem_q = controllable_supply_coupling_loss(
                backbone_feats,
                controllable_rank=g_diag.controllable_rank,
                latent_dim=z_t.shape[1],
                min_supply_floor=self.min_supply_floor,
                logdet_alpha=self.logdet_alpha,
                decorr_weight=self.decorr_weight,
            )
            total = loss_gram + self.supply_weight * loss_sup.to(dtype=loss_gram.dtype)
        else:
            loss_sup = torch.zeros_like(loss_gram)
            loss_dec = torch.zeros_like(loss_gram)
            sup_k = 0.0
            dem_q = 0.0
            total = loss_gram

        diag = SupplyCoupledDiagnostics(
            loss_total=float(total.detach().item()),
            loss_gramreg=g_diag.loss_total,
            loss_supply=float(loss_sup.detach().item()),
            loss_decorr=float(loss_dec.detach().item()),
            backbone_supply_k=sup_k,
            controllable_demand_q=dem_q,
            gramreg_diag=g_diag,
        )
        self.last_diagnostics = diag
        if return_diagnostics:
            return total, diag
        return total


@dataclass(frozen=True)
class KalmanGramRegDiagnostics:
    """Telemetry for `KalmanMinimalGramReg` (`v1.0.0`, Theorem 12)."""

    loss_total: float
    loss_cov: float
    loss_nullspace: float
    loss_supply: float
    controllable_rank: int
    observable_object_rank: int
    minimal_task_rank: int
    quenched_null_rank: int
    effective_rank: float
    max_obs_canonical_r2: float
    obs_mp_threshold: float


def kalman_minimal_gramreg_loss(
    z_t: Tensor,
    a_t: Tensor,
    z_next: Tensor,
    *,
    h_t: Tensor | None = None,
    obs_targets: Tensor | None = None,
    horizon: int = 6,
    temper_alpha: float = 0.25,
    nullspace_weight: float = 0.55,
    ctrl_threshold_rel: float = 1.0e-4,
    obs_mp_safety: float = 1.30,
    obs_var_weight: float = 0.85,
    min_var_per_ctrl_dim: float = 0.85,
    supply_weight: float = 0.35,
    min_supply_floor: float = 0.35,
    logdet_alpha: float = 4.0,
    decorr_weight: float = 0.15,
    ridge: float = 1.0e-3,
    min_shrinkage: float = 1.0e-3,
    force_cpu_eigh: bool = False,
) -> tuple[Tensor, KalmanGramRegDiagnostics]:
    """Kalman Minimal-Realization JEPA Regularizer (`v1.0.0`, Lean 4.36.0 Theorem 12).

    Unifies Controllability Gramian `W_H` shaping on actuated robot modes (`U_ctrl`) with
    Marchenko-Pastur canonical Causal Observability `O_H` preservation on pre-contact passive
    task objects (`U_obs subset U_ctrl^perp`, where `B_z = 0` prior to grasp), while quenching
    only the true minimal-realization distractor nullspace `ker W_H n ker O_H`.
    """
    orig_dtype = z_t.dtype
    out_dtype = orig_dtype if orig_dtype.is_floating_point else torch.float32

    with no_tf32_float64_context():
        z0_64 = z_t.to(dtype=torch.float64)
        z1_64 = z_next.to(dtype=torch.float64)
        u0_64 = a_t.to(dtype=torch.float64)
        n_b, dim = int(z0_64.shape[0]), int(z0_64.shape[1])

        cov_shrunk, _ = ledoit_wolf_covariance(z0_64, min_shrinkage=min_shrinkage)
        s_trace = torch.clamp(torch.trace(cov_shrunk).detach(), min=1.0, max=float(dim) * 4.0)

        with torch.no_grad():
            from jepa_gramreg.subspace_flow import infer_kalman_task_subspace

            eig_dev = torch.device("cpu") if force_cpu_eigh else z0_64.device
            z0d = z0_64.detach().to(device=eig_dev)
            z1d = z1_64.detach().to(device=eig_dev)
            u0d = u0_64.detach().to(device=eig_dev)
            otd = obs_targets.detach().to(device=eig_dev) if obs_targets is not None else None

            _, u_ctrl_eig, u_obs_eig, k_diag = infer_kalman_task_subspace(
                z0d,
                u0d,
                z1d,
                obs_targets=otd,
                horizon=horizon,
                ridge=ridge,
                obs_mp_safety=obs_mp_safety,
                obs_var_floor=0.14,
                obs_quench_deadzone=True,
                ctrl_quenched_var_floor=0.05,
            )
            u_ctrl_64 = u_ctrl_eig.to(device=z0_64.device, dtype=torch.float64)
            u_obs_64 = u_obs_eig.to(device=z0_64.device, dtype=torch.float64)
            ctrl_count = int(k_diag.controllable_rank)
            obs_count = int(k_diag.observable_rank)
            max_obs_r2 = float(k_diag.obs_canonical_r2_desc[0]) if k_diag.obs_canonical_r2_desc else 0.0
            mp_obs_thresh = float(k_diag.obs_mp_threshold)

            if ctrl_count > 0 and k_diag.ctrl_snr_eigenvalues_desc:
                snr_raw = torch.tensor(
                    k_diag.ctrl_snr_eigenvalues_desc[:ctrl_count],
                    device=z0_64.device,
                    dtype=torch.float64,
                )
                rel_keep = snr_raw >= float(ctrl_threshold_rel) * torch.clamp(snr_raw[0], min=1.0e-8)
                if not bool(rel_keep.all().item()):
                    u_ctrl_64 = u_ctrl_64[:, rel_keep]
                    snr_raw = snr_raw[rel_keep]
                    ctrl_count = int(u_ctrl_64.shape[1])
            else:
                snr_raw = torch.ones((max(1, ctrl_count),), device=z0_64.device, dtype=torch.float64)

            task_count = ctrl_count + obs_count

            if ctrl_count == 0:
                sigma_target = torch.eye(dim, device=z0_64.device, dtype=torch.float64) * (s_trace / float(dim))
                u_task_active: Tensor | None = None
            else:
                pos_ctrl = torch.clamp(snr_raw, min=1.0e-8)
                l_ref = torch.clamp(torch.median(pos_ctrl), min=1.0e-8)
                raw_w_ctrl = 1.0 + float(temper_alpha) * torch.log1p(pos_ctrl / l_ref)

                s_eff = torch.clamp(
                    s_trace,
                    min=max(1.0, float(task_count) * float(min_var_per_ctrl_dim)),
                    max=float(dim) * 4.0,
                )
                if obs_count > 0 and u_obs_64.shape[1] == obs_count:
                    obs_raw_val = float(obs_var_weight) * float(raw_w_ctrl.mean().item())
                    raw_obs = torch.full(
                        (obs_count,), obs_raw_val, device=z0_64.device, dtype=torch.float64
                    )
                    raw_all = torch.cat([raw_w_ctrl, raw_obs], dim=0)
                    w_all = s_eff * (raw_all / torch.clamp(raw_all.sum(), min=1.0e-8))
                    u_task_active = torch.cat([u_ctrl_64, u_obs_64], dim=1)
                    sigma_target = (u_task_active * w_all.unsqueeze(0)) @ u_task_active.T
                else:
                    w_ctrl = s_eff * (raw_w_ctrl / torch.clamp(raw_w_ctrl.sum(), min=1.0e-8))
                    u_task_active = u_ctrl_64
                    sigma_target = (u_ctrl_64 * w_ctrl.unsqueeze(0)) @ u_ctrl_64.T

                sigma_target = 0.5 * (sigma_target + sigma_target.T)

        loss_cov64 = F.mse_loss(cov_shrunk, sigma_target.detach())
        n_null = dim - task_count if ctrl_count > 0 else 0
        if u_task_active is not None and n_null > 0 and nullspace_weight > 0.0:
            zc = z0_64 - z0_64.mean(dim=0, keepdim=True)
            proj_task = (zc @ u_task_active.detach()) @ u_task_active.detach().T
            z_null = zc - proj_task
            loss_null64 = torch.sum(z_null * z_null) / float(n_b * n_null)
        else:
            loss_null64 = torch.zeros((), device=z0_64.device, dtype=torch.float64)

        loss_gram64 = loss_cov64 + float(nullspace_weight) * loss_null64

    backbone_feats = h_t if h_t is not None else z_t
    if supply_weight > 0.0:
        loss_sup, _, _, _ = controllable_supply_coupling_loss(
            backbone_feats,
            controllable_rank=max(1, ctrl_count + obs_count),
            latent_dim=dim,
            min_supply_floor=min_supply_floor,
            logdet_alpha=logdet_alpha,
            decorr_weight=decorr_weight,
        )
        total_out = loss_gram64.to(dtype=out_dtype) + float(supply_weight) * loss_sup.to(dtype=out_dtype)
        sup_val = float(loss_sup.detach().item())
    else:
        total_out = loss_gram64.to(dtype=out_dtype)
        sup_val = 0.0

    diag = KalmanGramRegDiagnostics(
        loss_total=float(total_out.detach().item()),
        loss_cov=float(loss_cov64.detach().item()),
        loss_nullspace=float(loss_null64.detach().item()),
        loss_supply=sup_val,
        controllable_rank=ctrl_count,
        observable_object_rank=obs_count,
        minimal_task_rank=ctrl_count + obs_count,
        quenched_null_rank=max(0, dim - (ctrl_count + obs_count)),
        effective_rank=effective_rank(z_t),
        max_obs_canonical_r2=max_obs_r2,
        obs_mp_threshold=mp_obs_thresh,
    )
    return total_out, diag


class KalmanMinimalGramReg(nn.Module):
    """Kalman Minimal-Realization regularizer (`W_H + O_H` duality, `v1.0.0`, Theorem 12).

    Preserves both directly actuated robot modes (`W_H > tau_w`) and pre-contact passive task
    manipulands (`O_H > tau_o`, e.g. resting pegs, sockets, or blocks prior to contact) while
    quenching true `ker W_H n ker O_H` background clutter.
    """

    def __init__(
        self,
        *,
        horizon: int = 6,
        temper_alpha: float = 0.25,
        nullspace_weight: float = 0.55,
        ctrl_threshold_rel: float = 1.0e-4,
        obs_mp_safety: float = 1.30,
        obs_var_weight: float = 0.85,
        min_var_per_ctrl_dim: float = 0.85,
        supply_weight: float = 0.35,
        min_supply_floor: float = 0.35,
        logdet_alpha: float = 4.0,
        decorr_weight: float = 0.15,
        ridge: float = 1.0e-3,
        force_cpu_eigh: bool = False,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.temper_alpha = temper_alpha
        self.nullspace_weight = nullspace_weight
        self.ctrl_threshold_rel = ctrl_threshold_rel
        self.obs_mp_safety = float(obs_mp_safety)
        self.obs_var_weight = float(obs_var_weight)
        self.min_var_per_ctrl_dim = float(min_var_per_ctrl_dim)
        self.supply_weight = float(supply_weight)
        self.min_supply_floor = float(min_supply_floor)
        self.logdet_alpha = float(logdet_alpha)
        self.decorr_weight = float(decorr_weight)
        self.ridge = float(ridge)
        self.force_cpu_eigh = force_cpu_eigh
        self.last_diagnostics: KalmanGramRegDiagnostics | None = None

    def forward(
        self,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        *,
        h_t: Tensor | None = None,
        obs_targets: Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, KalmanGramRegDiagnostics]:
        loss, diag = kalman_minimal_gramreg_loss(
            z_t,
            a_t,
            z_next,
            h_t=h_t,
            obs_targets=obs_targets,
            horizon=self.horizon,
            temper_alpha=self.temper_alpha,
            nullspace_weight=self.nullspace_weight,
            ctrl_threshold_rel=self.ctrl_threshold_rel,
            obs_mp_safety=self.obs_mp_safety,
            obs_var_weight=self.obs_var_weight,
            min_var_per_ctrl_dim=self.min_var_per_ctrl_dim,
            supply_weight=self.supply_weight,
            min_supply_floor=self.min_supply_floor,
            logdet_alpha=self.logdet_alpha,
            decorr_weight=self.decorr_weight,
            ridge=self.ridge,
            force_cpu_eigh=self.force_cpu_eigh,
        )
        self.last_diagnostics = diag
        if return_diagnostics:
            return loss, diag
        return loss


@dataclass(frozen=True)
class ContactTransitiveGramRegDiagnostics:
    """Telemetry emitted by `contact_transitive_gramreg_loss` (`v1.1.0`, Theorem 13)."""

    loss_total: float
    loss_cov: float
    loss_nullspace: float
    loss_supply: float
    controllable_rank: int
    contact_transitive_rank: int
    precontact_observable_rank: int
    world_rank: int
    holonomic_shadow_pruned_rank: int
    quenched_null_rank: int
    effective_rank: float
    max_fisher_contact_ratio: float
    fisher_wachter_threshold: float


def contact_transitive_gramreg_loss(
    z_t: Tensor,
    a_t: Tensor,
    z_next: Tensor,
    *,
    h_t: Tensor | None = None,
    h_next: Tensor | None = None,
    obs_targets: Tensor | None = None,
    ref_transitions: tuple[Tensor, Tensor, Tensor] | None = None,
    horizon: int = 5,
    temper_alpha: float = 0.25,
    nullspace_weight: float = 0.60,
    ctrl_threshold_rel: float = 1.0e-4,
    passive_var_weight: float = 0.85,
    free_space_quantile: float = 0.68,
    fisher_wachter_safety: float = 1.35,
    impulse_cca_safety: float = 1.65,
    min_contact_event_fraction: float = 0.015,
    include_precontact_observability: bool = True,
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
    out_latent_subspace: list[tuple[Tensor, Tensor, Any]] | None = None,
    force_cpu_eigh: bool = False,
) -> tuple[Tensor, ContactTransitiveGramRegDiagnostics]:
    """Contact-Transitive Controllability & Holonomic-Immunity JEPA Regularizer (`v1.1.0`, Theorem 13).

    Shapes covariance onto the physical world subspace `U_world = span(U_ctrl U U_ctc U U_obs)`:
      - `U_ctrl`: Directly and multi-step motor-controllable ego states, unmixed from instantaneous
        nonlinear holonomic shadows / wrist-camera background shifts `psi(s_ego)`.
      - `U_ctc`: Passive multi-object states discovered purely from sparse (`~3-10%`) undirected
        random-play collisions via Fisher-Wachter contact-to-free innovation ratios and canonical
        actuator-impulse unmixing.
      - `U_obs`: Optional pre-contact observable task objects (strictly generalizing `v1.0` Theorem 12).
      - Quenches `(I - U_world U_world^T)` across slow wallpaper, Gaussian Noisy-TV, bursty Noisy-TV
        scene cuts, and memoryless action-correlated ego-shadows.
    """
    orig_dtype = z_t.dtype
    out_dtype = orig_dtype if orig_dtype.is_floating_point else torch.float32

    with no_tf32_float64_context():
        z0_64 = z_t.to(dtype=torch.float64)
        z1_64 = z_next.to(dtype=torch.float64)
        u0_64 = a_t.to(dtype=torch.float64)
        n_b, dim = int(z0_64.shape[0]), int(z0_64.shape[1])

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
            from jepa_gramreg.subspace_flow import infer_contact_transitive_subspace

            eig_dev = torch.device("cpu") if force_cpu_eigh else z0_64.device
            if use_preproj_anchor:
                assert h_t is not None and h_next is not None
                h0_64 = h_t.detach().to(device=z0_64.device, dtype=torch.float64)
                h1_64 = h_next.detach().to(device=z0_64.device, dtype=torch.float64)
                if ref_transitions is not None and obs_targets is None and ref_transitions[0].shape[1] == h0_64.shape[1]:
                    z0d = ref_transitions[0].detach().to(device=eig_dev, dtype=torch.float64)
                    u0d = ref_transitions[1].detach().to(device=eig_dev, dtype=torch.float64)
                    z1d = ref_transitions[2].detach().to(device=eig_dev, dtype=torch.float64)
                    otd = None
                else:
                    z0d = h0_64.to(device=eig_dev)
                    u0d = u0_64.detach().to(device=eig_dev)
                    z1d = h1_64.to(device=eig_dev)
                    otd = obs_targets.detach().to(device=eig_dev) if obs_targets is not None else None
            elif ref_transitions is not None and obs_targets is None:
                z0d = ref_transitions[0].detach().to(device=eig_dev, dtype=torch.float64)
                u0d = ref_transitions[1].detach().to(device=eig_dev, dtype=torch.float64)
                z1d = ref_transitions[2].detach().to(device=eig_dev, dtype=torch.float64)
                otd = None
            else:
                z0d = z0_64.detach().to(device=eig_dev)
                u0d = u0_64.detach().to(device=eig_dev)
                z1d = z1_64.detach().to(device=eig_dev)
                otd = obs_targets.detach().to(device=eig_dev) if obs_targets is not None else None

            u_world_eig, u_ctrl_eig, u_pass_eig, ctc_diag = infer_contact_transitive_subspace(
                z0d,
                u0d,
                z1d,
                obs_targets=otd,
                horizon=horizon,
                ridge=ridge,
                free_space_quantile=free_space_quantile,
                fisher_wachter_safety=fisher_wachter_safety,
                impulse_cca_safety=impulse_cca_safety,
                min_contact_event_fraction=min_contact_event_fraction,
                include_precontact_observability=include_precontact_observability,
                obs_mp_safety=obs_mp_safety,
                ctc_quench_deadzone=(not use_preproj_anchor),
                ctc_state_var_floor=ctc_state_var_floor,
                ctrl_quenched_var_floor=1.0e-5 if use_preproj_anchor else 0.05,
                max_world_dim=dim,
            )
            u_ctrl_src = u_ctrl_eig.to(device=z0_64.device, dtype=torch.float64)
            u_pass_src = u_pass_eig.to(device=z0_64.device, dtype=torch.float64)
            if use_preproj_anchor:
                from jepa_gramreg.subspace_flow import align_subspace_procrustes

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
                    # Rectangular Procrustes: align the best kc-dim subspace of u_cur to u_prev[:, :kc]
                    ov = u_cur.T @ u_prev_d[:, :kc]  # [k_cur, kc]
                    u_o, _, vh_o = torch.linalg.svd(ov, full_matrices=True)
                    first_kc = u_o[:, :kc] @ vh_o
                    if int(u_cur.shape[1]) > kc:
                        r_full = torch.cat([first_kc, u_o[:, kc:]], dim=1)
                    else:
                        r_full = first_kc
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
                    out_latent_subspace.append((u_world_eig.detach(), u_ctrl_eig.detach(), ctc_diag))
            ctrl_count = int(u_ctrl_64.shape[1])
            ctc_count = min(max(0, dim - ctrl_count), int(ctc_diag.contact_transitive_rank))
            obs_count = min(max(0, dim - ctrl_count - ctc_count), int(ctc_diag.precontact_observable_rank))
            pass_count = int(u_pass_64.shape[1])
            holo_pruned = int(ctc_diag.holonomic_shadow_pruned_rank)
            max_f_ratio = (
                float(ctc_diag.fisher_contact_ratios_desc[0])
                if ctc_diag.fisher_contact_ratios_desc
                else 0.0
            )
            f_thresh = float(ctc_diag.fisher_wachter_threshold)

            if ctrl_count > 0 and ctc_diag.ctrl_snr_eigenvalues_desc:
                snr_avail = min(ctrl_count, len(ctc_diag.ctrl_snr_eigenvalues_desc))
                snr_raw = torch.tensor(
                    ctc_diag.ctrl_snr_eigenvalues_desc[:snr_avail],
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
                        ctc_count = min(pass_count, int(ctc_diag.contact_transitive_rank))
                        obs_count = min(max(0, pass_count - ctc_count), int(ctc_diag.precontact_observable_rank))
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
                s_eff = torch.clamp(
                    s_base,
                    min=s_min_floor,
                    max=float(dim) * 4.0,
                )
                if pass_count > 0 and u_pass_64.shape[1] == pass_count:
                    pass_raw_val = float(passive_var_weight) * float(raw_w_ctrl.mean().item())
                    raw_pass = torch.full(
                        (pass_count,), pass_raw_val, device=z0_64.device, dtype=torch.float64
                    )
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
                else:
                    h_dual0_64 = None

                sigma_target = 0.5 * (sigma_target + sigma_target.T)
                if not quench_nullspace and u_world_active is not None:
                    # During rolling-window warmup, hold the orthogonal complement neutral at its current
                    # detached covariance so Adam never quenches unbumped objects prior to first contact.
                    p_perp = torch.eye(dim, device=z0_64.device, dtype=torch.float64) - (
                        u_world_active @ u_world_active.T
                    )
                    sigma_target = sigma_target + p_perp @ cov_shrunk.detach() @ p_perp
                    sigma_target = 0.5 * (sigma_target + sigma_target.T)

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
                # Precision-dual oblique normal-equation penalty || (1/n) Sigma_h^{-1} H^T (Z - Z_target) ||_F^2
                # preconditions collinear shadow + high-contrast clutter valleys to exact O(1) condition number.
                oblique_grad_mat = (h_dual0_64.detach().T @ err0_64) / float(max(1, n_b))
                loss_oblique64 = torch.mean(oblique_grad_mat * oblique_grad_mat)
                loss_align64 = loss_align64 + 2.5 * loss_oblique64
            loss_gram64 = 2.0 * loss_align64 + float(nullspace_weight) * loss_null64
        else:
            loss_gram64 = loss_cov64 + float(nullspace_weight) * loss_null64

    backbone_feats = h_t if h_t is not None else z_t
    if supply_weight > 0.0:
        sup_dim = int(backbone_feats.shape[1])
        sup_rank = sup_dim if use_preproj_anchor else max(1, world_count)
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

    diag = ContactTransitiveGramRegDiagnostics(
        loss_total=float(total_out.detach().item()),
        loss_cov=float(loss_cov64.detach().item()),
        loss_nullspace=float(loss_null64.detach().item()),
        loss_supply=sup_val,
        controllable_rank=ctrl_count,
        contact_transitive_rank=ctc_count,
        precontact_observable_rank=obs_count,
        world_rank=world_count,
        holonomic_shadow_pruned_rank=holo_pruned,
        quenched_null_rank=max(0, dim - world_count),
        effective_rank=effective_rank(z_t),
        max_fisher_contact_ratio=max_f_ratio,
        fisher_wachter_threshold=f_thresh,
    )
    return total_out, diag


class ContactTransitiveGramReg(nn.Module):
    """Contact-Transitive Controllability & Holonomic-Immunity regularizer (`CTC-JEPA`, `v1.1.0`, Theorem 13).

    Maintains an optional non-persistent rolling FIFO transition window (`window_size=384`) during
    training so small SGD minibatches (`batch_size=32..128`) under sparse (`~4%`) undirected object
    collisions accumulate statistical power for Fisher-Wachter contact discovery while differentiating
    strictly through the live minibatch `z_t`.
    """

    def __init__(
        self,
        *,
        horizon: int = 5,
        temper_alpha: float = 0.25,
        nullspace_weight: float = 0.60,
        ctrl_threshold_rel: float = 1.0e-4,
        passive_var_weight: float = 0.85,
        free_space_quantile: float = 0.68,
        fisher_wachter_safety: float = 1.35,
        impulse_cca_safety: float = 1.65,
        min_contact_event_fraction: float = 0.015,
        include_precontact_observability: bool = True,
        obs_mp_safety: float = 1.30,
        ctc_state_var_floor: float = 0.03,
        min_var_per_ctrl_dim: float = 0.85,
        supply_weight: float = 0.35,
        min_supply_floor: float = 0.35,
        logdet_alpha: float = 4.0,
        decorr_weight: float = 0.15,
        ridge: float = 1.0e-3,
        window_size: int = 384,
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
        self.include_precontact_observability = bool(include_precontact_observability)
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
        self.last_diagnostics: ContactTransitiveGramRegDiagnostics | None = None
        self.last_latent_subspace: tuple[Tensor, Tensor, Any] | None = None
        self._buf_z0: Tensor | None = None
        self._buf_u0: Tensor | None = None
        self._buf_z1: Tensor | None = None
        self._prev_uc_src: Tensor | None = None
        self._prev_up_src: Tensor | None = None

    def reset_window(self) -> None:
        """Clear the non-persistent rolling transition window."""
        self._buf_z0 = None
        self._buf_u0 = None
        self._buf_z1 = None
        self._prev_uc_src = None
        self._prev_up_src = None
        self.last_latent_subspace = None

    @torch.no_grad()
    def _update_and_get_window(self, z_t: Tensor, a_t: Tensor, z_next: Tensor) -> tuple[Tensor, Tensor, Tensor] | None:
        if self.window_size <= 0 or int(z_t.shape[0]) >= self.window_size:
            return None
        z0d = z_t.detach().to(dtype=torch.float32)
        u0d = a_t.detach().to(dtype=torch.float32)
        z1d = z_next.detach().to(dtype=torch.float32)
        if not self.training:
            if (
                self._buf_z0 is not None
                and self._buf_u0 is not None
                and self._buf_z1 is not None
                and self._buf_z0.device == z0d.device
                and self._buf_z0.shape[1] == z0d.shape[1]
                and self._buf_u0.shape[1] == u0d.shape[1]
            ):
                return (
                    torch.cat([self._buf_z0, z0d], dim=0)[-self.window_size :],
                    torch.cat([self._buf_u0, u0d], dim=0)[-self.window_size :],
                    torch.cat([self._buf_z1, z1d], dim=0)[-self.window_size :],
                )
            return None

        if (
            self._buf_z0 is None
            or self._buf_u0 is None
            or self._buf_z1 is None
            or self._buf_z0.device != z0d.device
            or self._buf_z0.shape[1] != z0d.shape[1]
            or self._buf_u0.shape[1] != u0d.shape[1]
        ):
            self._buf_z0 = z0d[-self.window_size :].clone()
            self._buf_u0 = u0d[-self.window_size :].clone()
            self._buf_z1 = z1d[-self.window_size :].clone()
        else:
            self._buf_z0 = torch.cat([self._buf_z0, z0d], dim=0)[-self.window_size :].clone()
            self._buf_u0 = torch.cat([self._buf_u0, u0d], dim=0)[-self.window_size :].clone()
            self._buf_z1 = torch.cat([self._buf_z1, z1d], dim=0)[-self.window_size :].clone()
        return self._buf_z0, self._buf_u0, self._buf_z1

    def get_window_transitions(self, z_t: Tensor, a_t: Tensor, z_next: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return buffered rolling transitions (or `(z_t, a_t, z_next)` when unbuffered)."""
        if (
            self._buf_z0 is not None
            and self._buf_u0 is not None
            and self._buf_z1 is not None
            and self._buf_z0.device == z_t.device
            and self._buf_z0.shape[1] == z_t.shape[1]
            and self._buf_u0.shape[1] == a_t.shape[1]
            and int(self._buf_z0.shape[0]) > int(z_t.shape[0])
        ):
            return self._buf_z0, self._buf_u0, self._buf_z1
        return z_t.detach(), a_t.detach(), z_next.detach()

    def forward(
        self,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        *,
        h_t: Tensor | None = None,
        h_next: Tensor | None = None,
        obs_targets: Tensor | None = None,
        update_window: bool = True,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, ContactTransitiveGramRegDiagnostics]:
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
        if obs_targets is not None:
            ref_tr = None
        elif update_window:
            ref_tr = self._update_and_get_window(win_0, a_t, win_1)
        elif (
            self.window_size > 0
            and self._buf_z0 is not None
            and self._buf_u0 is not None
            and self._buf_z1 is not None
        ):
            ref_tr = (self._buf_z0, self._buf_u0, self._buf_z1)
        else:
            ref_tr = None
        quench_active = True
        if ref_tr is not None and self.window_size > 0:
            warmup_target = min(self.window_size, 256)
            if int(ref_tr[0].shape[0]) < warmup_target:
                quench_active = False
        out_bases: list[tuple[Tensor, Tensor]] = []
        out_lat: list[tuple[Tensor, Tensor, Any]] = []
        loss, diag = contact_transitive_gramreg_loss(
            z_t,
            a_t,
            z_next,
            h_t=h_t,
            h_next=h_next,
            obs_targets=obs_targets,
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
            include_precontact_observability=self.include_precontact_observability,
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
