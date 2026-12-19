"""Balanced-GramReg: Log-tempered controllability-Gramian spectral regularization for JEPAs."""

from __future__ import annotations

from dataclasses import dataclass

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
