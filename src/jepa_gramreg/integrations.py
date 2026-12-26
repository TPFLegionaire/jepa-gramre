"""Drop-in integrations for facebookresearch/eb_jepa, rbalestr-lab/lejepa, and frozen JEPAs.

Includes explicit upstream-license opt-in enforcement (`Domain 3`) so non-commercial
(`CC-BY-NC-4.0`) or copyleft (`GPL`) external model weights are never silently downloaded
or misrepresented as MIT-licensed assets.
"""

from __future__ import annotations

import os
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from jepa_gramreg.belief import compute_spatial_softmax_precision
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
        orig_dt = z_frozen.dtype if z_frozen.dtype.is_floating_point else torch.float32
        z32 = z_frozen.to(dtype=torch.float32)
        mu32 = self.mean_z.to(device=z_frozen.device, dtype=torch.float32)
        w32 = self.proj_w.to(device=z_frozen.device, dtype=torch.float32)
        with torch.amp.autocast(device_type=z_frozen.device.type, enabled=False):
            out = (z32 - mu32) @ w32
        return out.to(dtype=orig_dt)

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


class SpatialSoftmaxPool2d(nn.Module):
    """Sub-patch coordinate-preserving readout (`[expected_x, expected_y, mean_act]` per channel).

    Breaks the `1x1 avgpool` Data Processing Inequality ceiling (`R^2 = 0.506`) on thin-rod and
    small-object control (`LeWAM`, arXiv:2610.12818; `Dense-LeJEPA` collapse fix) by extracting
    continuous 2D spatial expectation coordinates in `[-1, 1]^2` alongside channel activations.
    """

    def __init__(self, temperature: float = 0.15, *, include_second_moments: bool = False) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError("temperature must be > 0.")
        self.temperature = float(temperature)
        self.include_second_moments = bool(include_second_moments)
        self.out_multiplier = 6 if self.include_second_moments else 3

    def forward_with_attention(
        self,
        feat_map: Tensor,
        *,
        grid_hw: tuple[int, int] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return `(pooled [B, (3 or 6)*C], spatial_attn [B, C, H*W])` for keypoint/moment readout & heatmaps."""
        if feat_map.ndim == 3:
            bsz, n_tok, channels = feat_map.shape
            if grid_hw is None:
                side = int(round(n_tok ** 0.5))
                if side * side != n_tok:
                    raise ValueError(f"Pass grid_hw=(H, W) explicitly for non-square token count N={n_tok}.")
                h_sz, w_sz = side, side
            else:
                h_sz, w_sz = grid_hw
            fmap = feat_map.transpose(1, 2).reshape(bsz, channels, h_sz, w_sz)
        elif feat_map.ndim == 4:
            bsz, channels, h_sz, w_sz = feat_map.shape
            fmap = feat_map
        else:
            raise ValueError(f"Expected 3D [B, N, C] or 4D [B, C, H, W], got {tuple(feat_map.shape)}.")

        orig_dtype = fmap.dtype
        out_dt = orig_dtype if orig_dtype.is_floating_point else torch.float32
        if int(bsz) == 0:
            return (
                torch.zeros((0, self.out_multiplier * channels), device=fmap.device, dtype=out_dt),
                torch.zeros((0, channels, h_sz * w_sz), device=fmap.device, dtype=torch.float32),
            )
        f32 = fmap.to(dtype=torch.float32)
        flat = f32.reshape(bsz, channels, h_sz * w_sz)
        # Per-channel spatial standardization across (H * W) makes keypoint attention invariant to
        # global contrast and brightness shifts (`c * I + b`) while keeping peak-to-mean salience.
        sp_mean = flat.mean(dim=-1, keepdim=True)
        sp_std = torch.sqrt(flat.var(dim=-1, unbiased=False, keepdim=True) + 1.0e-5)
        flat_norm = (flat - sp_mean) / sp_std
        attn = F.softmax(flat_norm / self.temperature, dim=-1)

        ys = torch.linspace(-1.0, 1.0, steps=h_sz, device=fmap.device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, steps=w_sz, device=fmap.device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coords_x = grid_x.reshape(1, 1, h_sz * w_sz)
        coords_y = grid_y.reshape(1, 1, h_sz * w_sz)

        exp_x = torch.sum(attn * coords_x, dim=-1)
        exp_y = torch.sum(attn * coords_y, dim=-1)
        peak_salience = flat_norm.amax(dim=-1) * 0.25
        if self.include_second_moments:
            dx = coords_x - exp_x.unsqueeze(-1)
            dy = coords_y - exp_y.unsqueeze(-1)
            var_x = torch.sum(attn * (dx * dx), dim=-1)
            var_y = torch.sum(attn * (dy * dy), dim=-1)
            cov_xy = torch.sum(attn * (dx * dy), dim=-1)
            pooled = torch.cat([exp_x, exp_y, peak_salience, var_x, var_y, cov_xy], dim=-1)
        else:
            pooled = torch.cat([exp_x, exp_y, peak_salience], dim=-1)
        return pooled.to(dtype=out_dt), attn

    def forward(self, feat_map: Tensor, *, grid_hw: tuple[int, int] | None = None) -> Tensor:
        """Accepts `[B, C, H, W]` feature maps or `[B, N_patches, C]` ViT patch tokens."""
        pooled, _ = self.forward_with_attention(feat_map, grid_hw=grid_hw)
        return pooled


def visible_masked_patch_loss(
    student_tokens: Tensor,
    teacher_tokens: Tensor,
    masked_patch_bool: Tensor,
    *,
    context_weight: float = 0.50,
    patch_weights: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Visible + masked patch latent anchoring (`360-JEPA`, arXiv:2612.22573) with single-GPU scaling.

    Supervises BOTH masked tokens (`masked_patch_bool == True`) and already-visible context tokens
    (`~masked_patch_bool`, weighted by `context_weight = 0.50`) against normalized detached teacher
    tokens. Prevents pretrained ViT representations (`DINOv3` / `V-JEPA 2.1`) from drifting during
    low-LR (`2e-6`) adaptation without requiring 8-GPU `world / 8` distributed scaling.
    """
    if student_tokens.shape != teacher_tokens.shape or student_tokens.ndim != 3:
        raise ValueError("student_tokens and teacher_tokens must have matching shape [B, N, D].")
    bsz, n_tok, _ = student_tokens.shape
    mask = masked_patch_bool.to(device=student_tokens.device, dtype=torch.bool)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0).expand(bsz, n_tok)
    if mask.shape != (bsz, n_tok):
        raise ValueError(f"Expected masked_patch_bool [{bsz}, {n_tok}], got {tuple(mask.shape)}.")

    target = F.layer_norm(teacher_tokens.detach().to(dtype=torch.float32), (teacher_tokens.shape[-1],))
    pred = F.layer_norm(student_tokens.to(dtype=torch.float32), (student_tokens.shape[-1],))
    token_err = F.l1_loss(pred, target, reduction="none").mean(dim=-1)  # [B, N]

    if patch_weights is not None:
        w = patch_weights.to(device=student_tokens.device, dtype=torch.float32)
        if w.ndim == 1:
            w = w.unsqueeze(0).expand(bsz, n_tok)
    else:
        w = torch.ones_like(token_err)

    w_masked = w * mask.to(dtype=torch.float32)
    w_visible = w * (~mask).to(dtype=torch.float32)

    loss_masked = torch.sum(token_err * w_masked) / torch.clamp(torch.sum(w_masked), min=1.0e-6)
    loss_visible = torch.sum(token_err * w_visible) / torch.clamp(torch.sum(w_visible), min=1.0e-6)
    total = loss_masked + float(context_weight) * loss_visible
    out_dtype = student_tokens.dtype if student_tokens.dtype.is_floating_point else torch.float32
    return total.to(dtype=out_dtype), {
        "loss/patch_total": float(total.detach().item()),
        "loss/patch_masked": float(loss_masked.detach().item()),
        "loss/patch_visible": float(loss_visible.detach().item()),
    }


def extract_spatial_patch_tokens(
    tokens: Tensor,
    *,
    num_prefix_tokens: int = 0,
    grid_hw: tuple[int, int] | None = None,
) -> tuple[Tensor, tuple[int, int]]:
    """Strip `[CLS]` and register prefix tokens (`DINOv2`: 1, `DINOv3`: 5, `V-JEPA`: 0) cleanly.

    Prevents silent spatial-grid misalignment when passing `model.forward_features(img)` outputs
    of shape `[B, P + H*W, D]` into 2D spatial pooling or masked-patch objectives.
    """
    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D token tensor [B, N_tot, D], got {tuple(tokens.shape)}.")
    if num_prefix_tokens < 0 or num_prefix_tokens >= tokens.shape[1]:
        raise ValueError(f"Invalid num_prefix_tokens={num_prefix_tokens} for N={tokens.shape[1]}.")

    spatial = tokens[:, num_prefix_tokens:, :]
    n_sp = spatial.shape[1]
    if grid_hw is not None:
        if grid_hw[0] * grid_hw[1] != n_sp:
            raise ValueError(
                f"Spatial token count {n_sp} (after stripping {num_prefix_tokens} prefix tokens) "
                f"does not match grid_hw={grid_hw}."
            )
        return spatial, grid_hw

    side = int(round(n_sp ** 0.5))
    if side * side != n_sp:
        raise ValueError(
            f"Non-square spatial token count {n_sp} (num_prefix_tokens={num_prefix_tokens}); "
            f"pass grid_hw=(H, W) explicitly or verify num_prefix_tokens."
        )
    return spatial, (side, side)


class PretrainedViTGramRegAdapter(nn.Module):
    """Zero-inference-overhead pretrained ViT (`DINOv2` / `DINOv3` / `V-JEPA 2.1`) control micro-adapter.

    Combines:
      1. Automatic prefix-token stripping (`num_prefix_tokens=1` for `DINOv2`, `5` for `DINOv3`),
         trainable `1x1` keypoint filter, and contrast-invariant `SpatialSoftmaxPool2d` + `LayerNorm`
         projector (preserving sub-patch thin-rod/object geometry without `BatchNorm1d` leakage).
      2. Optional training-time `visible_masked_patch_loss` (`context_weight=0.50`) + ultra-low
         backbone LR (`encoder_lr=2e-6`) so pretrained patch backbones adapt in minutes on one GPU.
      3. At deployment (`forward`), both the EMA teacher and token predictor are omitted for zero
         extra backbone FLOPs.
    """

    def __init__(
        self,
        token_dim: int,
        latent_dim: int,
        *,
        spatial_channels: int | None = None,
        attended_value_dim: int = 0,
        num_prefix_tokens: int = 0,
        grid_hw: tuple[int, int] | None = None,
        softmax_temp: float = 0.15,
        context_weight: float = 0.50,
        task_cond_dim: int = 0,
        task_query_heads: int = 2,
        include_second_moments: bool = False,
    ) -> None:
        super().__init__()
        if attended_value_dim < 0:
            raise ValueError("attended_value_dim must be >= 0.")
        if task_cond_dim < 0:
            raise ValueError("task_cond_dim must be >= 0.")
        if task_cond_dim > 0 and task_query_heads <= 0:
            raise ValueError("task_query_heads must be >= 1 when task_cond_dim > 0.")
        self.token_dim = token_dim
        self.latent_dim = latent_dim
        sp_ch = spatial_channels if spatial_channels is not None else max(16, min(token_dim, 4 * latent_dim))
        self.spatial_channels = sp_ch
        self.attended_value_dim = int(attended_value_dim)
        self.num_prefix_tokens = int(num_prefix_tokens)
        self.grid_hw = grid_hw
        self.context_weight = float(context_weight)
        self.task_cond_dim = int(task_cond_dim)
        self.task_query_heads = int(task_query_heads) if self.task_cond_dim > 0 else 0
        self.include_second_moments = bool(include_second_moments)
        kp_mult = 6 if self.include_second_moments else 3
        self.kp_out_multiplier = kp_mult
        # Trainable 1x1 token-space keypoint filter BEFORE SpatialSoftmax rotates pretrained ViT
        # patch embeddings toward controllable objects/keypoints prior to spatial argmax pooling.
        self.token_filter = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, sp_ch),
        )
        self.value_filter: nn.Module | None = (
            nn.Sequential(
                nn.LayerNorm(token_dim),
                nn.Linear(token_dim, self.attended_value_dim),
            )
            if self.attended_value_dim > 0
            else None
        )
        self.task_query_net: nn.Module | None = (
            nn.Sequential(
                nn.Linear(self.task_cond_dim, max(64, 4 * self.task_cond_dim)),
                nn.SiLU(),
                nn.Linear(max(64, 4 * self.task_cond_dim), token_dim * self.task_query_heads),
            )
            if self.task_cond_dim > 0
            else None
        )
        self.task_spatial_pool: SpatialSoftmaxPool2d | None = (
            SpatialSoftmaxPool2d(
                temperature=softmax_temp,
                include_second_moments=self.include_second_moments,
            )
            if self.task_cond_dim > 0
            else None
        )
        self.spatial_pool = SpatialSoftmaxPool2d(
            temperature=softmax_temp,
            include_second_moments=self.include_second_moments,
        )
        self.last_task_attn: Tensor | None = None
        pre_dim = sp_ch * (kp_mult + self.attended_value_dim) + kp_mult * self.task_query_heads
        self.pre_projector_dim = int(pre_dim)
        self.projector = nn.Sequential(
            nn.LayerNorm(pre_dim),
            nn.Linear(pre_dim, max(2 * latent_dim, 16)),
            nn.SiLU(),
            nn.Linear(max(2 * latent_dim, 16), latent_dim),
        )
        self.token_predictor = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.SiLU(),
            nn.Linear(token_dim, token_dim),
        )

    def _strip_prefix(self, patch_tokens: Tensor) -> tuple[Tensor, tuple[int, int]]:
        return extract_spatial_patch_tokens(
            patch_tokens,
            num_prefix_tokens=self.num_prefix_tokens,
            grid_hw=self.grid_hw,
        )

    def encode_pre_projector_with_attention(
        self,
        patch_tokens: Tensor,
        *,
        task_cond: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, tuple[int, int]]:
        """Return `(H_t, spatial_attn [B, K, H*W], grid_hw)` for sub-patch readout and heatmaps."""
        orig_dt = patch_tokens.dtype if patch_tokens.dtype.is_floating_point else torch.float32
        ad_dt = next(self.token_filter.parameters()).dtype
        spatial_tok_raw, hw = self._strip_prefix(patch_tokens)
        bsz_sp = int(spatial_tok_raw.shape[0])
        spatial_tok = spatial_tok_raw.to(dtype=ad_dt)
        keypoint_maps = self.token_filter(spatial_tok)
        pooled, attn = self.spatial_pool.forward_with_attention(keypoint_maps, grid_hw=hw)
        if self.value_filter is not None:
            vals = self.value_filter(spatial_tok).to(dtype=torch.float32)  # [B, N, V]
            att_vals = torch.einsum("bkn,bnv->bkv", attn, vals).reshape(
                bsz_sp, self.spatial_channels * self.attended_value_dim
            )
            pooled = torch.cat([pooled.to(dtype=torch.float32), att_vals], dim=-1).to(dtype=ad_dt)
        if self.task_query_net is not None and self.task_spatial_pool is not None:
            if task_cond is None:
                raise ValueError("task_cond must be provided when PretrainedViTGramRegAdapter has task_cond_dim > 0.")
            if task_cond.ndim != 2 or int(task_cond.shape[1]) != self.task_cond_dim:
                raise ValueError(
                    f"task_cond must have shape [B_or_1, {self.task_cond_dim}], got {tuple(task_cond.shape)}."
                )
            tc_in = task_cond.to(device=spatial_tok.device, dtype=ad_dt)
            if int(tc_in.shape[0]) == 1 and bsz_sp != 1:
                tc_in = tc_in.expand(bsz_sp, -1)
            elif int(tc_in.shape[0]) != bsz_sp:
                raise ValueError(
                    f"Batch size mismatch between patch_tokens ({bsz_sp}) and task_cond ({tc_in.shape[0]})."
                )
            if bsz_sp == 0:
                task_kp = torch.zeros(
                    (0, self.kp_out_multiplier * self.task_query_heads),
                    device=spatial_tok.device,
                    dtype=torch.float32,
                )
                self.last_task_attn = torch.zeros(
                    (0, self.task_query_heads, int(spatial_tok.shape[1])),
                    device=spatial_tok.device,
                    dtype=torch.float32,
                )
            else:
                q_raw = self.task_query_net(tc_in).view(
                    bsz_sp, self.task_query_heads, self.token_dim
                )
                q_tok = F.normalize(q_raw.to(dtype=torch.float32), dim=-1)
                tok_norm = F.layer_norm(spatial_tok.to(dtype=torch.float32), (self.token_dim,))
                sim_maps = torch.einsum("bkd,bnd->bnk", q_tok, tok_norm)
                task_kp, task_attn = self.task_spatial_pool.forward_with_attention(sim_maps, grid_hw=hw)
                self.last_task_attn = task_attn
            pooled = torch.cat([pooled.to(dtype=torch.float32), task_kp.to(dtype=torch.float32)], dim=-1).to(
                dtype=ad_dt
            )
        else:
            self.last_task_attn = None
        return pooled.to(dtype=orig_dt), attn, hw

    def encode_pre_projector(self, patch_tokens: Tensor, *, task_cond: Tensor | None = None) -> Tensor:
        """Extract BN-free spatial-keypoint coordinates + optional attended values and task spotlight `H_t`."""
        h_t, _, _ = self.encode_pre_projector_with_attention(patch_tokens, task_cond=task_cond)
        return h_t

    def forward(self, patch_tokens: Tensor, *, task_cond: Tensor | None = None) -> Tensor:
        """Zero-overhead inference path: maps ViT tokens `[B, P + N, D_tok]` -> control latent `Z_t`."""
        orig_dt = patch_tokens.dtype if patch_tokens.dtype.is_floating_point else torch.float32
        h_t = self.encode_pre_projector(patch_tokens, task_cond=task_cond)
        proj_dt = next(self.projector.parameters()).dtype
        return self.projector(h_t.to(dtype=proj_dt)).to(dtype=orig_dt)

    def compute_patch_anchor_loss(
        self,
        student_tokens: Tensor,
        teacher_tokens: Tensor,
        masked_patch_bool: Tensor,
        *,
        patch_weights: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        stu_sp, _ = self._strip_prefix(student_tokens)
        tea_sp, _ = self._strip_prefix(teacher_tokens)
        pred_tokens = self.token_predictor(stu_sp)
        return visible_masked_patch_loss(
            pred_tokens,
            tea_sp,
            masked_patch_bool,
            context_weight=self.context_weight,
            patch_weights=patch_weights,
        )

    def parameter_groups(
        self,
        backbone: nn.Module,
        *,
        encoder_lr: float = 2.0e-6,
        adapter_lr: float = 3.0e-4,
        weight_decay: float = 1.0e-4,
    ) -> list[dict[str, object]]:
        """Return AdamW parameter groups (`2e-6` backbone micro-LR vs. `3e-4` adapter LR)."""
        enc_params = [p for p in backbone.parameters() if p.requires_grad]
        head_params = [p for p in self.parameters() if p.requires_grad]
        groups: list[dict[str, object]] = []
        if enc_params:
            groups.append({"params": enc_params, "lr": float(encoder_lr), "weight_decay": float(weight_decay)})
        if head_params:
            groups.append({"params": head_params, "lr": float(adapter_lr), "weight_decay": float(weight_decay)})
        return groups


class DINOv2ControlAdapter(nn.Module):
    """Turnkey `DINOv2` (`Apache-2.0`) + `PretrainedViTGramRegAdapter` wrapper for RGB control.

    Lazily loads `timm` pretrained `DINOv2` models (default `vit_small_patch14_dinov2.lvd142m`,
    `Apache-2.0` safetensors) so core `jepa-gramreg` installs require only `torch` and `numpy`.
    Supports freezing early Transformer blocks (`unfreeze_last_n_blocks=2`) for `<6 GB` VRAM
    single-GPU `bfloat16` micro-adaptation at `encoder_lr = 2e-6`.
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        token_dim: int = 384,
        latent_dim: int = 4,
        num_prefix_tokens: int = 1,
        spatial_channels: int = 12,
        attended_value_dim: int = 6,
        softmax_temp: float = 0.15,
        context_weight: float = 0.50,
        velocity_scale: float = 4.0,
        include_second_moments: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.velocity_scale = float(velocity_scale)
        self.adapter = PretrainedViTGramRegAdapter(
            token_dim=token_dim,
            latent_dim=latent_dim,
            spatial_channels=spatial_channels,
            attended_value_dim=attended_value_dim,
            num_prefix_tokens=num_prefix_tokens,
            softmax_temp=softmax_temp,
            context_weight=context_weight,
            include_second_moments=include_second_moments,
        )
        self.register_buffer(
            "img_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "img_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        *,
        upstream_license: str = "Apache-2.0",
        accept_upstream_license: bool = False,
        pretrained: bool = True,
        unfreeze_last_n_blocks: int = 2,
        latent_dim: int = 4,
        spatial_channels: int = 12,
        attended_value_dim: int = 6,
        softmax_temp: float = 0.15,
        context_weight: float = 0.50,
        velocity_scale: float = 4.0,
        include_second_moments: bool = False,
    ) -> "DINOv2ControlAdapter":
        require_upstream_license_opt_in(
            model_name,
            upstream_license,
            accept_upstream_license=accept_upstream_license,
        )
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        import timm

        backbone = timm.create_model(model_name, pretrained=pretrained, dynamic_img_size=True)
        for p in backbone.parameters():
            p.requires_grad_(False)
        if unfreeze_last_n_blocks > 0 and hasattr(backbone, "blocks"):
            for blk in list(backbone.blocks)[-unfreeze_last_n_blocks:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
            if hasattr(backbone, "norm"):
                for p in backbone.norm.parameters():
                    p.requires_grad_(True)

        t_dim = int(getattr(backbone, "embed_dim", 384))
        n_pref = int(getattr(backbone, "num_prefix_tokens", 1))
        return cls(
            backbone,
            token_dim=t_dim,
            latent_dim=latent_dim,
            num_prefix_tokens=n_pref,
            spatial_channels=spatial_channels,
            attended_value_dim=attended_value_dim,
            softmax_temp=softmax_temp,
            context_weight=context_weight,
            velocity_scale=velocity_scale,
            include_second_moments=include_second_moments,
        )

    def normalize_rgb(self, img_01: Tensor) -> Tensor:
        """Normalize `[B, 3, H, W]` RGB floats in `[0, 1]` with ImageNet statistics."""
        mu = self.img_mean.to(device=img_01.device, dtype=img_01.dtype)
        sd = self.img_std.to(device=img_01.device, dtype=img_01.dtype)
        return (img_01 - mu) / sd

    def extract_tokens(self, img_01: Tensor) -> Tensor:
        bb_param = next(self.backbone.parameters(), None)
        bb_dt = bb_param.dtype if (bb_param is not None and bb_param.dtype.is_floating_point) else img_01.dtype
        x = self.normalize_rgb(img_01.to(dtype=bb_dt))
        if x.ndim == 4:
            h_in, w_in = int(x.shape[-2]), int(x.shape[-1])
            pe_mod = getattr(self.backbone, "patch_embed", None)
            p_raw = getattr(pe_mod, "patch_size", getattr(self.backbone, "patch_size", (14, 14)))
            ph = int(p_raw[0]) if isinstance(p_raw, (tuple, list)) else int(p_raw)
            pw = int(p_raw[1]) if isinstance(p_raw, (tuple, list)) else int(p_raw)
            if ph > 1 and pw > 1 and ((h_in % ph) != 0 or (w_in % pw) != 0):
                h_tgt = max(ph, ((h_in + ph - 1) // ph) * ph)
                w_tgt = max(pw, ((w_in + pw - 1) // pw) * pw)
                if int(x.shape[0]) > 0:
                    x = F.interpolate(x, size=(h_tgt, w_tgt), mode="bilinear", align_corners=False)
                else:
                    x = torch.zeros((0, int(x.shape[1]), h_tgt, w_tgt), device=x.device, dtype=x.dtype)
        raw = self.backbone.forward_features(x) if hasattr(self.backbone, "forward_features") else self.backbone(x)
        if isinstance(raw, dict):
            if "x_norm_patchtokens" in raw:
                patch_t = raw["x_norm_patchtokens"]
                cls_t = raw.get("x_norm_clstoken")
                if cls_t is not None and self.adapter.num_prefix_tokens == 1:
                    if cls_t.ndim == 2:
                        cls_t = cls_t.unsqueeze(1)
                    return torch.cat([cls_t, patch_t], dim=1)
                if self.adapter.num_prefix_tokens > 0:
                    pad_p = torch.zeros(
                        (patch_t.shape[0], self.adapter.num_prefix_tokens, patch_t.shape[2]),
                        device=patch_t.device,
                        dtype=patch_t.dtype,
                    )
                    return torch.cat([pad_p, patch_t], dim=1)
                return patch_t
        return raw

    def encode_single(self, img_01: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return `(z_pos [B, latent_dim], h_pre [B, sp_ch*(3+V)], raw_tokens [B, P+N, D_tok])`."""
        orig_dt = img_01.dtype if img_01.dtype.is_floating_point else torch.float32
        toks = self.extract_tokens(img_01)
        ad_dt = next(self.adapter.parameters()).dtype
        h_pre = self.adapter.encode_pre_projector(toks.to(dtype=ad_dt))
        z_pos = self.adapter.projector(h_pre)
        return z_pos.to(dtype=orig_dt), h_pre.to(dtype=orig_dt), toks.to(dtype=orig_dt)

    def encode_multicam_with_gates(
        self,
        cam_imgs_01: Tensor | list[Tensor],
        *,
        cam_adapters: nn.ModuleList | list[PretrainedViTGramRegAdapter] | tuple[PretrainedViTGramRegAdapter, ...] | None = None,
        task_cond: Tensor | None = None,
        dead_pixel_std: float = 2.5e-3,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Batched multi-camera `DINOv2` keypoint-spotlight readout + blackout precision gates (`Theorem 20.2`).

        Runs all `C` camera views (`[B, C, 3, H, W]` or `list` of `C` `[B, 3, H, W]` tensors in `[0, 1]`)
        through a single shared `DINOv2` ViT batch pass when spatial resolutions match, extracts
        per-camera `SpatialSoftmaxPool2d` keypoints + spotlight-attended patch values, and returns
        `(h_cams [B, C, F_pre], z_cams [B, C, D_lat], cam_gates [B, C])` with exact `0.0` gate and
        zeroed features on blacked-out, NaN, or uniform-glare camera frames.
        """
        if isinstance(cam_imgs_01, Tensor):
            if cam_imgs_01.ndim != 5 or int(cam_imgs_01.shape[2]) != 3:
                raise ValueError(
                    f"Expected 5D [B, C, 3, H, W] cam_imgs_01 tensor, got {tuple(cam_imgs_01.shape)}."
                )
            cams = [cam_imgs_01[:, c_i] for c_i in range(int(cam_imgs_01.shape[1]))]
        else:
            cams = list(cam_imgs_01)
            if not cams:
                raise ValueError("cam_imgs_01 list must contain at least 1 camera tensor.")
            for c_t in cams:
                if c_t.ndim != 4 or int(c_t.shape[1]) != 3:
                    raise ValueError(f"Each camera tensor must have shape [B, 3, H, W], got {tuple(c_t.shape)}.")

        n_cams = len(cams)
        if cam_adapters is not None and len(cam_adapters) != n_cams:
            raise ValueError(f"cam_adapters length {len(cam_adapters)} must match camera count {n_cams}.")
        bsz = int(cams[0].shape[0])
        orig_dt = cams[0].dtype if cams[0].dtype.is_floating_point else torch.float32

        finite_masks: list[Tensor] = []
        clean_cams_f32: list[Tensor] = []
        for c_t in cams:
            if int(c_t.shape[0]) != bsz:
                raise ValueError("All camera tensors must share the same batch size B.")
            cf = c_t.to(dtype=torch.float32)
            fin = torch.isfinite(cf).flatten(1).all(dim=-1)
            finite_masks.append(fin)
            clean_cams_f32.append(torch.clamp(torch.nan_to_num(cf, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0))

        if bsz == 0:
            ad0 = cam_adapters[0] if cam_adapters is not None else self.adapter
            for c_i in range(n_cams):
                ad_c = cam_adapters[c_i] if cam_adapters is not None else self.adapter
                req_tc = int(getattr(ad_c, "task_cond_dim", 0))
                if req_tc > 0:
                    if task_cond is None:
                        raise ValueError("task_cond must be provided when PretrainedViTGramRegAdapter has task_cond_dim > 0.")
                    if task_cond.ndim != 2 or int(task_cond.shape[1]) != req_tc or int(task_cond.shape[0]) not in (0, 1):
                        raise ValueError(
                            f"task_cond must have shape [0_or_1, {req_tc}] for B=0, got {tuple(task_cond.shape)}."
                        )
            out_dev = cams[0].device
            return (
                torch.zeros((0, n_cams, int(ad0.pre_projector_dim)), device=out_dev, dtype=orig_dt),
                torch.zeros((0, n_cams, int(ad0.latent_dim)), device=out_dev, dtype=orig_dt),
                torch.zeros((0, n_cams), device=out_dev, dtype=orig_dt),
            )

        same_hw = all(c_t.shape[-2:] == clean_cams_f32[0].shape[-2:] for c_t in clean_cams_f32)
        if same_hw and n_cams > 1:
            stacked = torch.cat(clean_cams_f32, dim=0)  # [C * B, 3, H, W]
            toks_all = self.extract_tokens(stacked)
            toks_per_cam = list(toks_all.split([bsz] * n_cams, dim=0))
        else:
            toks_per_cam = [self.extract_tokens(c_t) for c_t in clean_cams_f32]

        h_list: list[Tensor] = []
        z_list: list[Tensor] = []
        g_list: list[Tensor] = []
        for c_i in range(n_cams):
            ad_mod = cam_adapters[c_i] if cam_adapters is not None else self.adapter
            ad_dt = next(ad_mod.parameters()).dtype
            tc_arg = task_cond if getattr(ad_mod, "task_cond_dim", 0) > 0 else None
            h_c, attn_c, _ = ad_mod.encode_pre_projector_with_attention(
                toks_per_cam[c_i].to(dtype=ad_dt),
                task_cond=tc_arg,
            )
            z_c = ad_mod.projector(h_c)
            gate_c = compute_spatial_softmax_precision(
                attn_c,
                raw_image=clean_cams_f32[c_i],
                dead_pixel_std=dead_pixel_std,
            )
            gate_c = torch.where(finite_masks[c_i], gate_c, torch.zeros_like(gate_c))
            alive = (gate_c > 0.0).unsqueeze(-1)
            h_c = torch.where(alive, h_c.to(dtype=orig_dt), torch.zeros_like(h_c, dtype=orig_dt))
            z_c = torch.where(alive, z_c.to(dtype=orig_dt), torch.zeros_like(z_c, dtype=orig_dt))
            h_list.append(h_c)
            z_list.append(z_c)
            g_list.append(gate_c.to(dtype=orig_dt))

        return (
            torch.stack(h_list, dim=1),
            torch.stack(z_list, dim=1),
            torch.stack(g_list, dim=1),
        )

    def encode_pair(self, img_prev_01: Tensor, img_curr_01: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return kinematic pair latent `([z_curr, vel_scale*(z_curr - z_prev)], h_curr, curr_tokens)`."""
        z_prev, _, _ = self.encode_single(img_prev_01)
        z_curr, h_curr, toks_curr = self.encode_single(img_curr_01)
        z_pair = torch.cat([z_curr, (z_curr - z_prev) * self.velocity_scale], dim=-1)
        return z_pair, h_curr, toks_curr

    def forward(self, img_01: Tensor) -> Tensor:
        """Single-frame inference (`[B, 3, H, W]` -> `[B, latent_dim]`) or frame-pair `[B, 6, H, W]`."""
        if img_01.shape[1] == 6:
            z_pair, _, _ = self.encode_pair(img_01[:, :3], img_01[:, 3:])
            return z_pair
        z_pos, _, _ = self.encode_single(img_01)
        return z_pos
