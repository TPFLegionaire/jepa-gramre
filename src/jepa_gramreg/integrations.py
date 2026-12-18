"""Drop-in integrations for facebookresearch/eb_jepa, rbalestr-lab/lejepa, and frozen JEPAs.

Includes explicit upstream-license opt-in enforcement (`Domain 3`) so non-commercial
(`CC-BY-NC-4.0`) or copyleft (`GPL`) external model weights are never silently downloaded
or misrepresented as MIT-licensed assets.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from jepa_gramreg.gramreg import BalancedGramReg, GramRegDiagnostics
from jepa_gramreg.numerics import (
    compute_gramian_spectrum_fast,
    estimate_linear_dynamics_ridge,
    no_tf32_float64_context,
    solve_discrete_lqr_guarded,
)

NON_PERMISSIVE_LICENSE_PREFIXES = ("CC-BY-NC", "GPL", "AGPL", "CUSTOM-NC", "RESEARCH-ONLY")


def require_upstream_license_opt_in(
    checkpoint_id: str,
    upstream_license: str,
    *,
    accept_upstream_license: bool = False,
) -> None:
    """Block silent loading of non-commercial or copyleft external weights under MIT defaults."""
    norm = upstream_license.strip().upper()
    is_restricted = any(norm.startswith(pref) for pref in NON_PERMISSIVE_LICENSE_PREFIXES)
    if is_restricted and not accept_upstream_license:
        raise PermissionError(
            f"External checkpoint '{checkpoint_id}' is governed by upstream license "
            f"'{upstream_license}', which is NOT covered by jepa-gramreg's MIT license. "
            f"Review the upstream license terms and pass accept_upstream_license=True explicitly."
        )


class EBJEPAGramRegLoss(nn.Module):
    """Drop-in action-conditioned JEPA objective for `facebookresearch/eb_jepa` (arXiv:2602.03604).

    Replaces isotropic `alpha * L_var + beta * L_cov` in AC-Video-JEPA (Eq. 13):
        L_total = pred_coeff * L_pred + gramreg_coeff * L_GramReg + sim_coeff * L_sim + idm_coeff * L_IDM
    """

    def __init__(
        self,
        *,
        pred_coeff: float = 1.0,
        gramreg_coeff: float = 1.2,
        idm_coeff: float = 1.0,
        sim_coeff: float = 0.0,
        horizon: int = 6,
        temper_alpha: float = 0.25,
        nullspace_weight: float = 0.40,
    ) -> None:
        super().__init__()
        self.pred_coeff = float(pred_coeff)
        self.gramreg_coeff = float(gramreg_coeff)
        self.idm_coeff = float(idm_coeff)
        self.sim_coeff = float(sim_coeff)
        self.gramreg = BalancedGramReg(
            horizon=horizon,
            temper_alpha=temper_alpha,
            nullspace_weight=nullspace_weight,
        )

    def forward(
        self,
        *,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        z_next_pred: Tensor,
        a_t_pred: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        l_pred = F.mse_loss(z_next_pred, z_next.detach())
        l_gram, diag = self.gramreg(z_t, a_t, z_next, return_diagnostics=True)
        l_sim = F.mse_loss(z_t, z_next) if self.sim_coeff > 0.0 else torch.zeros_like(l_pred)
        l_idm = (
            F.mse_loss(a_t_pred, a_t)
            if (a_t_pred is not None and self.idm_coeff > 0.0)
            else torch.zeros_like(l_pred)
        )

        total = (
            self.pred_coeff * l_pred
            + self.gramreg_coeff * l_gram
            + self.sim_coeff * l_sim
            + self.idm_coeff * l_idm
        )
        logs = {
            "loss/total": float(total.detach().item()),
            "loss/pred": float(l_pred.detach().item()),
            "loss/gramreg": diag.loss_total,
            "loss/gramreg_cov": diag.loss_cov,
            "loss/gramreg_null": diag.loss_nullspace,
            "loss/idm": float(l_idm.detach().item()),
            "loss/sim": float(l_sim.detach().item()),
            "gramreg/erank": diag.effective_rank,
            "gramreg/ctrl_rank": float(diag.controllable_rank),
            "gramreg/dynamics_r2": diag.dynamics_r2,
        }
        return total, logs


class LeJEPAGramRegLoss(nn.Module):
    """Drop-in regularizer compatible with `rbalestr-lab/lejepa` (arXiv:2511.08544) & bf16 training.

    Applies `BalancedGramReg` across controllable modes and optionally evaluates a `lejepa`
    slicing test (`lejepa.multivariate.SlicingUnivariateTest`) strictly on controllable or
    residual projections rather than whitening unstable eigenvalues to unit variance.
    """

    def __init__(
        self,
        *,
        horizon: int = 6,
        temper_alpha: float = 0.25,
        nullspace_weight: float = 0.40,
        auxiliary_slicing_fn: Callable[[Tensor], Tensor] | None = None,
        auxiliary_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.gramreg = BalancedGramReg(
            horizon=horizon,
            temper_alpha=temper_alpha,
            nullspace_weight=nullspace_weight,
        )
        self.auxiliary_slicing_fn = auxiliary_slicing_fn
        self.auxiliary_weight = float(auxiliary_weight)

    def forward(self, z_t: Tensor, a_t: Tensor, z_next: Tensor) -> Tensor:
        loss_gram = self.gramreg(z_t, a_t, z_next)
        if self.auxiliary_slicing_fn is None or self.auxiliary_weight <= 0.0:
            return loss_gram
        # Standardize embeddings by target std before Gaussianity slicing test so higher-order
        # non-Gaussianity is penalized without overriding Gramian variance ratios!
        z_f32 = z_t.to(dtype=torch.float32)
        std = torch.sqrt(torch.var(z_f32, dim=0, keepdim=True, unbiased=False) + 1.0e-5).detach()
        z_normed = (z_f32 - z_f32.mean(dim=0, keepdim=True)) / std
        aux_loss = self.auxiliary_slicing_fn(z_normed).to(dtype=loss_gram.dtype)
        return loss_gram + self.auxiliary_weight * aux_loss


class NullspaceGramianAdapter(nn.Module):
    """Post-hoc linear controllable-subspace adapter for FROZEN pretrained JEPA encoders.

    Fits a lightweight projection `z_ctrl = (z - mu) @ W_adapt` in <1 GPU minute on frozen
    transition tuples `(z_t, a_t, z_next)` without backpropagating through the frozen backbone:
      1. Projects out uncontrollable exogenous nuisance directions (lighting shifts / moving distractors).
      2. Rescales controllable modes to the log-tempered Balanced-GramReg spectrum.
      3. Fits local linear `(A_ctrl, B_ctrl)` and guarded LQR feedback gain `K_ctrl`.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int | None = None,
        *,
        horizon: int = 6,
        temper_alpha: float = 0.25,
        ridge: float = 1.0e-3,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim if out_dim is not None else in_dim
        self.horizon = horizon
        self.temper_alpha = temper_alpha
        self.ridge = ridge

        self.register_buffer("mean_z", torch.zeros(1, in_dim))
        self.register_buffer("proj_w", torch.eye(in_dim, self.out_dim))
        self.register_buffer("a_ctrl", torch.eye(self.out_dim))
        self.register_buffer("b_ctrl", torch.zeros(self.out_dim, 1))
        self.register_buffer("lqr_gain", torch.zeros(1, self.out_dim))
        self.fitted_r2: float = 0.0
        self.riccati_converged: bool = False

    def forward(self, z_frozen: Tensor) -> Tensor:
        zc = z_frozen - self.mean_z.to(device=z_frozen.device, dtype=z_frozen.dtype)
        return zc @ self.proj_w.to(device=z_frozen.device, dtype=z_frozen.dtype)

    @torch.no_grad()
    def fit_closed_form(
        self,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        *,
        q_weight: float = 1.0,
        r_weight: float = 0.15,
    ) -> dict[str, float | bool]:
        """Fit controllable nullspace-stripping projection & LQR gain in closed form (float64)."""
        with no_tf32_float64_context():
            z0 = z_t.detach().to(dtype=torch.float64)
            z1 = z_next.detach().to(dtype=torch.float64)
            u0 = a_t.detach().to(dtype=torch.float64)

            mu = 0.5 * (z0.mean(dim=0, keepdim=True) + z1.mean(dim=0, keepdim=True))
            z0c = z0 - mu
            z1c = z1 - mu
            u0c = u0 - u0.mean(dim=0, keepdim=True)

            # Stage 1: Canonical Correlation Analysis (CCA) between [z_t, a_t] and z_{t+1}.
            # Scale-invariant: recovers predictable dynamics even when isotropic SIGReg attenuated
            # unstable modes by 100x beneath high-variance unpredictable visual distractors.
            n_b = float(max(z0c.shape[0] - 1, 1))
            reg_x = torch.cat([z0c, u0c], dim=-1)

            def _whiten(mat: Tensor) -> tuple[Tensor, Tensor]:
                cov = (mat.T @ mat) / n_b
                ev, vecs = torch.linalg.eigh(0.5 * (cov + cov.T))
                floor = torch.clamp(ev.max(), min=1.0e-12) * 1.0e-11
                inv_s = vecs @ torch.diag(1.0 / torch.sqrt(torch.clamp(ev, min=floor))) @ vecs.T
                return mat @ inv_s, inv_s

            xw, _ = _whiten(reg_x)
            yw, inv_y = _whiten(z1c)
            _, s_cca, vh_cca = torch.linalg.svd((xw.T @ yw) / n_b, full_matrices=False)

            # Keep predictable modes (above finite-sample noise floor) up to candidate pool size
            noise_cutoff = min(0.75, max(0.35, 2.2 * (float(self.in_dim) / max(n_b, 1.0)) ** 0.5))
            n_above = int((s_cca > noise_cutoff).sum().item())
            k_cand = max(min(self.out_dim, vh_cca.shape[0]), min(n_above, min(self.in_dim, self.out_dim * 3)))
            w_cca = inv_y @ vh_cca[:k_cand, :].T  # [in_dim, k_cand]

            # Stage 2: Inside the predictable subspace, compute the Controllability Gramian W_H
            # so predictable-but-uncontrollable static backgrounds (z_{t+1} = z_t, B = 0) are
            # rejected alongside unpredictable moving distractors.
            zp0 = z0c @ w_cca
            zp1 = z1c @ w_cca
            a_p, b_p, _ = estimate_linear_dynamics_ridge(zp0, u0c, zp1, ridge=self.ridge)
            eigvals_g, u_g = compute_gramian_spectrum_fast(a_p, b_p, horizon=self.horizon)

            k_keep = min(self.out_dim, u_g.shape[1])
            top_eigs = eigvals_g[-k_keep:]
            top_u = u_g[:, -k_keep:]

            l_ref = torch.clamp(torch.median(top_eigs), min=1.0e-8)
            scales = torch.sqrt(1.0 + float(self.temper_alpha) * torch.log1p(top_eigs / l_ref))
            w_adapt = w_cca @ top_u
            col_rms = torch.sqrt(torch.mean((z0c @ w_adapt) ** 2, dim=0, keepdim=True) + 1.0e-10)
            w_adapt = (w_adapt / col_rms) * scales.unsqueeze(0)

            if k_keep < self.out_dim:
                pad = torch.zeros((self.in_dim, self.out_dim - k_keep), device=z0.device, dtype=torch.float64)
                w_adapt = torch.cat([w_adapt, pad], dim=1)

            z_ctrl0 = z0c @ w_adapt
            z_ctrl1 = z1c @ w_adapt
            a_c, b_c, r2_ctrl = estimate_linear_dynamics_ridge(z_ctrl0, u0, z_ctrl1, ridge=self.ridge)
            ric = solve_discrete_lqr_guarded(a_c, b_c, q_weight=q_weight, r_weight=r_weight)

            self.mean_z = mu.to(dtype=torch.float32)
            self.proj_w = w_adapt.to(dtype=torch.float32)
            self.a_ctrl = a_c.to(dtype=torch.float32)
            self.b_ctrl = b_c.to(dtype=torch.float32)
            self.lqr_gain = ric.gain_k.to(dtype=torch.float32)
            self.fitted_r2 = r2_ctrl
            self.riccati_converged = ric.converged

        return {
            "controllable_r2": r2_ctrl,
            "riccati_converged": ric.converged,
            "riccati_residual": ric.rel_residual,
            "kept_rank": float(k_keep),
        }
