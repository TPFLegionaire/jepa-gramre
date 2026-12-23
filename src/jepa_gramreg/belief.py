"""Multi-Camera Occlusion Belief Filtering & Object Permanence in `U_world` (`v1.3.0`, Theorem 15).

Resolves single-frame Markov breakdown and unweighted multi-camera concatenation corruption in
action-conditioned JEPA policies:
  1. Computes per-camera `SpatialSoftmax` peak-concentration & dead-frame image gates `g_{t,c} >= 0`
     that assign exact `0.0` precision to blacked-out, NaN-dropped, lens-occluded, or uniform-glare
     camera views while remaining invariant to linear exposure shifts on active views.
  2. Fuses the causal `U_world` 1-step JEPA transition prior `w_{t|t-1} = P_world(F(w_{t-1|t-1}, a_{t-1}))`
     with precision-gated multi-camera projections `P_world(z_{t,c})`, guaranteeing:
       - Exact zero error injection from arbitrarily corrupted `tau_{t,c} = 0` views (Theorem 15.2),
       - Strict posterior variance contraction below open-loop dynamics and single-view encoding (Theorem 15.3),
       - Bounded object permanence during simultaneous multi-camera occlusion (Theorem 15.4), and
       - Clutter-free causal world velocity / contact-slip memory `dw_t in U_world` (Theorem 15.5).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class BeliefFilterDiagnostics:
    """Diagnostics for `KalmanWorldBeliefFilter` precision-gated fusion."""

    prior_precision: float
    mean_camera_precisions: tuple[float, ...]
    active_camera_fraction: float
    total_blackout_fraction: float
    mean_belief_velocity_norm: float


def _orthonormalize_world_basis(world_basis: Tensor | None, latent_dim: int, device: torch.device) -> Tensor | None:
    """Return an orthonormal float32 basis `[D, d_w]` (via QR if non-orthonormal), or `None` for full space."""
    if world_basis is None:
        return None
    if world_basis.ndim != 2 or world_basis.shape[0] != latent_dim:
        raise ValueError(
            f"world_basis must have shape [{latent_dim}, d_world], got {tuple(world_basis.shape)}."
        )
    if world_basis.shape[1] == 0:
        return None
    uw = world_basis.to(device=device, dtype=torch.float32)
    gram_err = float((uw.T @ uw - torch.eye(uw.shape[1], device=device, dtype=torch.float32)).abs().max().item())
    if gram_err > 1.0e-4:
        q, r = torch.linalg.qr(uw)
        d = torch.diagonal(r)
        sgn = torch.where(d >= 0.0, torch.ones_like(d), -torch.ones_like(d))
        uw = q * sgn.unsqueeze(0)
    return uw


def _project_world(z: Tensor, uw: Tensor | None) -> Tensor:
    """Project last dimension of `z [..., D]` onto `span(uw)`."""
    if uw is None:
        return z
    uw_cast = uw.to(device=z.device, dtype=z.dtype)
    return (z @ uw_cast) @ uw_cast.T


def compute_camera_image_gate(
    img: Tensor,
    *,
    dead_pixel_std: float = 2.5e-3,
    ramp_pixel_std: float = 1.5e-2,
) -> Tensor:
    """Compute dead/blackout/whiteout image gate `g_img in [0, 1]` from interior camera pixels.

    Inspects the interior crop (`2:-2` when `H, W >= 8`) BEFORE convolutional zero-padding can
    synthesize artificial border rings on constant blacked-out or `MEAN_STD`-shifted frames.
    """
    if img.ndim == 5:
        img = img[:, -1]
    if img.ndim != 4:
        raise ValueError(f"Expected 4D camera tensor [B, C, H, W], got {tuple(img.shape)}.")
    bsz, _, h_sz, w_sz = img.shape
    x = img.to(dtype=torch.float32)
    finite_frame = torch.isfinite(x).reshape(bsz, -1).all(dim=-1)
    x_clean = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    crop = x_clean[:, :, 2 : h_sz - 2, 2 : w_sz - 2] if (h_sz >= 8 and w_sz >= 8) else x_clean
    sp_std = crop.reshape(bsz, crop.shape[1], -1).std(dim=-1, unbiased=False).amax(dim=-1)
    span = max(1.0e-6, float(ramp_pixel_std) - float(dead_pixel_std))
    gate = torch.clamp((sp_std - float(dead_pixel_std)) / span, min=0.0, max=1.0)
    return torch.where(finite_frame, gate, torch.zeros_like(gate))


def compute_spatial_softmax_precision(
    attn_probs: Tensor,
    *,
    raw_image: Tensor | None = None,
    min_concentration: float = 0.04,
    dead_pixel_std: float = 2.5e-3,
) -> Tensor:
    """Compute per-sample camera observation gate `g_{b} in [0, 1]` from `SpatialSoftmax` probabilities.

    Measures normalized negative Shannon entropy `1 - H(p)/log(N)` across spatial locations `N = H*W`,
    returning exact `0.0` on uniform/uninformative attention maps or dead/blacked-out/NaN frames.
    """
    if attn_probs.ndim != 3:
        raise ValueError(f"Expected attn_probs [B, K, N], got {tuple(attn_probs.shape)}.")
    bsz, _, n_locs = attn_probs.shape
    if n_locs <= 1:
        base = torch.ones((bsz,), device=attn_probs.device, dtype=torch.float32)
    else:
        p = attn_probs.to(dtype=torch.float32)
        finite_p = torch.isfinite(p).reshape(bsz, -1).all(dim=-1)
        p_safe = torch.clamp(torch.nan_to_num(p, nan=1.0 / float(n_locs)), min=1.0e-12)
        p_safe = p_safe / p_safe.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        ent = -(p_safe * torch.log(p_safe)).sum(dim=-1) / math.log(float(n_locs))  # [B, K] in [0, 1]
        conc = torch.clamp(1.0 - ent, min=0.0, max=1.0).mean(dim=-1)  # [B]
        denom = max(1.0e-6, 1.0 - float(min_concentration))
        base = torch.clamp((conc - float(min_concentration)) / denom, min=0.0, max=1.0)
        base = torch.where(finite_p, base, torch.zeros_like(base))

    if raw_image is not None:
        img_gate = compute_camera_image_gate(raw_image, dead_pixel_std=dead_pixel_std)
        base = base * img_gate.to(device=base.device, dtype=base.dtype)
    return base


class KalmanWorldBeliefFilter(nn.Module):
    """Precision-weighted causal `U_world` belief & velocity filter (`Theorem 15`).

    Supports both:
      - Stateless multi-step sequence filtering (`filter_sequence`) for training on video chunks, and
      - Stateful online episode filtering (`reset`, `step`, `record_action`) for closed-loop control.
    """

    def __init__(
        self,
        latent_dim: int,
        num_cameras: int = 1,
        *,
        init_prior_precision: float = 1.0,
        init_camera_precision: float = 2.5,
        min_prior_precision: float = 0.05,
        velocity_ema_beta: float = 0.35,
        learnable_precisions: bool = True,
    ) -> None:
        super().__init__()
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}.")
        if num_cameras < 1:
            raise ValueError(f"num_cameras must be >= 1, got {num_cameras}.")
        if not (math.isfinite(init_prior_precision) and init_prior_precision > 0.0):
            raise ValueError(f"init_prior_precision must be finite and > 0, got {init_prior_precision!r}.")
        if not (math.isfinite(init_camera_precision) and init_camera_precision > 0.0):
            raise ValueError(f"init_camera_precision must be finite and > 0, got {init_camera_precision!r}.")
        if not (0.0 <= velocity_ema_beta < 1.0):
            raise ValueError(f"velocity_ema_beta must lie in [0, 1), got {velocity_ema_beta!r}.")

        self.latent_dim = int(latent_dim)
        self.num_cameras = int(num_cameras)
        self.min_prior_precision = float(min_prior_precision)
        self.velocity_ema_beta = float(velocity_ema_beta)

        def _inv_softplus(y: float) -> float:
            y_c = max(1.0e-4, y)
            return math.log(math.expm1(y_c)) if y_c < 20.0 else y_c

        p_raw = torch.tensor(
            _inv_softplus(max(1.0e-4, init_prior_precision - min_prior_precision)),
            dtype=torch.float32,
        )
        c_raw = torch.full(
            (self.num_cameras,),
            _inv_softplus(init_camera_precision),
            dtype=torch.float32,
        )
        if learnable_precisions:
            self.raw_prior_precision = nn.Parameter(p_raw)
            self.raw_camera_precisions = nn.Parameter(c_raw)
        else:
            self.register_buffer("raw_prior_precision", p_raw)
            self.register_buffer("raw_camera_precisions", c_raw)

        # Transient online rollout buffers (non-persistent so checkpoints never serialize stale episode states)
        self._belief_state: Tensor | None = None
        self._velocity_state: Tensor | None = None
        self._last_action: Tensor | None = None
        self._has_state: Tensor | None = None
        self._has_action: Tensor | None = None

    @property
    def prior_precision(self) -> Tensor:
        return F.softplus(self.raw_prior_precision) + self.min_prior_precision

    @property
    def camera_base_precisions(self) -> Tensor:
        return F.softplus(self.raw_camera_precisions) + 1.0e-3

    def reset(self, env_mask: Tensor | None = None) -> None:
        """Clear online belief & velocity memory (or reset subset of envs where `env_mask == True`)."""
        if env_mask is None or self._belief_state is None:
            self._belief_state = None
            self._velocity_state = None
            self._last_action = None
            self._has_state = None
            self._has_action = None
            return
        mask_1d = env_mask.to(device=self._belief_state.device, dtype=torch.bool).reshape(-1)
        if mask_1d.shape[0] != self._belief_state.shape[0] or bool(mask_1d.all().item()):
            self._belief_state = None
            self._velocity_state = None
            self._last_action = None
            self._has_state = None
            self._has_action = None
            return
        mask_col = mask_1d.unsqueeze(-1)
        bel_clean = torch.nan_to_num(self._belief_state, nan=0.0, posinf=0.0, neginf=0.0)
        self._belief_state = torch.where(mask_col, torch.zeros_like(bel_clean), bel_clean)
        if self._velocity_state is not None:
            vel_clean = torch.nan_to_num(self._velocity_state, nan=0.0, posinf=0.0, neginf=0.0)
            self._velocity_state = torch.where(mask_col, torch.zeros_like(vel_clean), vel_clean)
        if self._last_action is not None:
            if self._last_action.shape[0] != mask_1d.shape[0]:
                self._last_action = None
                self._has_action = None
            else:
                act_clean = torch.nan_to_num(self._last_action, nan=0.0, posinf=0.0, neginf=0.0)
                self._last_action = torch.where(mask_col, torch.zeros_like(act_clean), act_clean)
                if self._has_action is not None and self._has_action.shape[0] == mask_1d.shape[0]:
                    self._has_action = self._has_action & (~mask_1d)
                else:
                    self._has_action = ~mask_1d
        if self._has_state is not None and self._has_state.shape[0] == mask_1d.shape[0]:
            self._has_state = self._has_state & (~mask_1d)
        else:
            self._has_state = ~mask_1d
        if not bool(self._has_state.any().item()):
            self._belief_state = None
            self._velocity_state = None
            self._last_action = None
            self._has_state = None
            self._has_action = None

    def record_action(self, action: Tensor) -> None:
        """Record the executed action `a_t [B, A]` to propagate `w_{t+1|t}` on the next `step()` call."""
        act_f = action.detach().to(dtype=torch.float32)
        finite_a = torch.isfinite(act_f).all(dim=-1)
        self._last_action = torch.nan_to_num(act_f, nan=0.0, posinf=0.0, neginf=0.0)
        self._has_action = finite_a

    def fuse_single_step(
        self,
        cam_latents: Tensor,
        cam_gates: Tensor,
        *,
        w_prior: Tensor | None = None,
        w_prev: Tensor | None = None,
        vel_prev: Tensor | None = None,
        world_basis: Tensor | None = None,
        prior_valid_mask: Tensor | None = None,
        prev_valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Fuse `[B, C, D]` camera latents with optional `w_prior [B, D]` in `U_world`.

        Returns `(w_post [B, D], vel_post [B, D], tau_cams [B, C])`.
        """
        if cam_latents.ndim != 3 or cam_latents.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Expected cam_latents [B, C, {self.latent_dim}], got {tuple(cam_latents.shape)}."
            )
        bsz, n_cams, _ = cam_latents.shape
        if cam_gates.shape != (bsz, n_cams):
            raise ValueError(f"Expected cam_gates [{bsz}, {n_cams}], got {tuple(cam_gates.shape)}.")

        orig_dtype = cam_latents.dtype if cam_latents.dtype.is_floating_point else torch.float32
        dev = cam_latents.device
        uw = _orthonormalize_world_basis(world_basis, self.latent_dim, dev)

        z_f32 = cam_latents.to(dtype=torch.float32)
        finite_cam = torch.isfinite(z_f32).all(dim=-1)  # [B, C]
        g_f32 = cam_gates.to(device=dev, dtype=torch.float32)
        finite_gate = torch.isfinite(g_f32)
        gates_clean = torch.where(
            finite_cam & finite_gate,
            torch.clamp(torch.nan_to_num(g_f32, nan=0.0, posinf=0.0, neginf=0.0), min=0.0),
            torch.zeros_like(g_f32),
        )

        base_prec = self.camera_base_precisions.to(device=dev, dtype=torch.float32)
        if n_cams <= base_prec.shape[0]:
            cam_scale = base_prec[:n_cams]
        else:
            pad_c = base_prec[-1:].expand(n_cams - base_prec.shape[0])
            cam_scale = torch.cat([base_prec, pad_c], dim=0)

        # Exact zero-precision preservation: when gates_clean == 0, tau_cams == 0.0 identically!
        tau_cams = torch.where(
            gates_clean > 0.0,
            gates_clean * cam_scale.unsqueeze(0),
            torch.zeros_like(gates_clean),
        )  # [B, C]

        # Sanitize corrupted/NaN camera tensors BEFORE multiplication so 0.0 * NaN never produces NaN (IEEE 754)
        z_safe = torch.where(
            (tau_cams > 0.0).unsqueeze(-1),
            torch.nan_to_num(z_f32, nan=0.0, posinf=0.0, neginf=0.0),
            torch.zeros_like(z_f32),
        )
        y_world = _project_world(z_safe, uw)  # [B, C, D]
        obs_num = (tau_cams.unsqueeze(-1) * y_world).sum(dim=1)  # [B, D]
        obs_tau = tau_cams.sum(dim=1, keepdim=True)  # [B, 1]

        if w_prior is not None:
            wp_f32 = w_prior.to(device=dev, dtype=torch.float32)
            finite_wp = torch.isfinite(wp_f32).all(dim=-1, keepdim=True)
            if prior_valid_mask is not None:
                finite_wp = finite_wp & prior_valid_mask.to(device=dev, dtype=torch.bool).reshape(bsz, 1)
            wp_safe = torch.where(
                finite_wp,
                torch.nan_to_num(wp_f32, nan=0.0, posinf=0.0, neginf=0.0),
                torch.zeros_like(wp_f32),
            )
            wp = _project_world(wp_safe, uw)
            tau_dyn_scalar = self.prior_precision.to(device=dev, dtype=torch.float32).reshape(1, 1)
            tau_dyn_vec = torch.where(finite_wp, tau_dyn_scalar.expand(bsz, 1), torch.zeros_like(obs_tau))
            tot_tau = tau_dyn_vec + obs_tau
            has_any = tot_tau > 1.0e-8
            w_post = torch.where(
                has_any,
                (tau_dyn_vec * wp + obs_num) / tot_tau.clamp_min(1.0e-8),
                torch.zeros((bsz, self.latent_dim), device=dev, dtype=torch.float32),
            )
        else:
            # Initial frame t=0 (no dynamics prior yet): normalize over active cameras, or 0 on total blackout
            has_obs = obs_tau > 1.0e-8
            w_post = torch.where(
                has_obs,
                obs_num / obs_tau.clamp_min(1.0e-8),
                torch.zeros((bsz, self.latent_dim), device=dev, dtype=torch.float32),
            )

        w_post = _project_world(w_post, uw)

        if w_prev is not None:
            wprev_f32 = w_prev.to(device=dev, dtype=torch.float32)
            finite_prev = torch.isfinite(wprev_f32).all(dim=-1, keepdim=True)
            if prev_valid_mask is not None:
                finite_prev = finite_prev & prev_valid_mask.to(device=dev, dtype=torch.bool).reshape(bsz, 1)
            wprev_safe = torch.where(
                finite_prev,
                torch.nan_to_num(wprev_f32, nan=0.0, posinf=0.0, neginf=0.0),
                w_post,
            )
            w_prev_proj = _project_world(wprev_safe, uw)
            dw = _project_world(w_post - w_prev_proj, uw)
            dw = torch.where(finite_prev, dw, torch.zeros_like(dw))
            if vel_prev is not None and self.velocity_ema_beta > 0.0:
                vp_f32 = vel_prev.to(device=dev, dtype=torch.float32)
                vp_safe = torch.where(
                    finite_prev & torch.isfinite(vp_f32).all(dim=-1, keepdim=True),
                    torch.nan_to_num(vp_f32, nan=0.0, posinf=0.0, neginf=0.0),
                    torch.zeros_like(vp_f32),
                )
                vp = _project_world(vp_safe, uw)
                vel_post = torch.where(
                    finite_prev,
                    (1.0 - self.velocity_ema_beta) * dw + self.velocity_ema_beta * vp,
                    torch.zeros_like(dw),
                )
            else:
                vel_post = dw
        else:
            vel_post = torch.zeros_like(w_post)

        return w_post.to(dtype=orig_dtype), vel_post.to(dtype=orig_dtype), tau_cams.to(dtype=orig_dtype)

    def filter_sequence(
        self,
        cam_latents: Tensor,
        cam_gates: Tensor,
        actions_prev: Tensor,
        predictor_fn: Callable[[Tensor, Tensor], Tensor],
        *,
        world_basis: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, BeliefFilterDiagnostics]:
        """Filter a `[B, T, C, D]` multi-camera sequence with `[B, T-1, A]` causal transitions.

        Returns `(belief_seq [B, T, D], velocity_seq [B, T, D], diagnostics)`.
        """
        if cam_latents.ndim != 4 or cam_latents.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Expected cam_latents [B, T, C, {self.latent_dim}], got {tuple(cam_latents.shape)}."
            )
        bsz, t_len, n_cams, _ = cam_latents.shape
        if t_len < 1:
            raise ValueError(f"Expected sequence length t_len >= 1 in filter_sequence, got {t_len}.")
        if cam_gates.shape != (bsz, t_len, n_cams):
            raise ValueError(
                f"Expected cam_gates [{bsz}, {t_len}, {n_cams}], got {tuple(cam_gates.shape)}."
            )
        if t_len > 1 and (actions_prev.ndim != 3 or actions_prev.shape[:2] != (bsz, t_len - 1)):
            raise ValueError(
                f"Expected actions_prev [{bsz}, {t_len - 1}, A], got {tuple(actions_prev.shape)}."
            )

        uw = _orthonormalize_world_basis(world_basis, self.latent_dim, cam_latents.device)
        beliefs: list[Tensor] = []
        velocities: list[Tensor] = []
        taus: list[Tensor] = []

        w_prev: Tensor | None = None
        v_prev: Tensor | None = None
        for t_i in range(t_len):
            if t_i == 0 or w_prev is None:
                w_prior = None
            else:
                a_tm1 = actions_prev[:, t_i - 1, :]
                w_prior = _project_world(predictor_fn(w_prev, a_tm1), uw)
            w_t, v_t, tau_t = self.fuse_single_step(
                cam_latents[:, t_i],
                cam_gates[:, t_i],
                w_prior=w_prior,
                w_prev=w_prev,
                vel_prev=v_prev,
                world_basis=uw,
            )
            beliefs.append(w_t)
            velocities.append(v_t)
            taus.append(tau_t)
            w_prev = w_t
            v_prev = v_t

        b_seq = torch.stack(beliefs, dim=1)
        v_seq = torch.stack(velocities, dim=1)
        tau_seq = torch.stack(taus, dim=1).to(dtype=torch.float32)  # [B, T, C]

        active_cam = float((tau_seq > 1.0e-7).to(dtype=torch.float32).mean().item())
        blackout = float((tau_seq.sum(dim=-1) <= 1.0e-7).to(dtype=torch.float32).mean().item())
        mean_cam_p = tuple(float(x) for x in tau_seq.mean(dim=(0, 1)).detach().cpu().tolist())
        vel_norm = float(v_seq.detach().to(dtype=torch.float32).norm(dim=-1).mean().item())
        diag = BeliefFilterDiagnostics(
            prior_precision=float(self.prior_precision.detach().item()),
            mean_camera_precisions=mean_cam_p,
            active_camera_fraction=active_cam,
            total_blackout_fraction=blackout,
            mean_belief_velocity_norm=vel_norm,
        )
        return b_seq, v_seq, diag

    def step(
        self,
        cam_latents: Tensor,
        cam_gates: Tensor,
        *,
        predictor_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        prev_action: Tensor | None = None,
        world_basis: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Advance online belief by one frame during closed-loop control (`select_action`)."""
        bsz = cam_latents.shape[0]
        if self._belief_state is not None and (
            self._belief_state.shape[0] != bsz or self._belief_state.device != cam_latents.device
        ):
            self.reset()

        act_use = prev_action if prev_action is not None else self._last_action
        has_prev_env = (
            self._has_state.to(device=cam_latents.device, dtype=torch.bool)
            if (self._has_state is not None and self._has_state.shape[0] == bsz)
            else (
                torch.ones((bsz,), device=cam_latents.device, dtype=torch.bool)
                if self._belief_state is not None
                else torch.zeros((bsz,), device=cam_latents.device, dtype=torch.bool)
            )
        )
        has_act_env = (
            torch.isfinite(prev_action).all(dim=-1).to(device=cam_latents.device)
            if (prev_action is not None and prev_action.shape[0] == bsz)
            else (
                self._has_action.to(device=cam_latents.device, dtype=torch.bool)
                if (self._has_action is not None and self._has_action.shape[0] == bsz)
                else torch.ones((bsz,), device=cam_latents.device, dtype=torch.bool)
            )
        )
        prior_valid: Tensor | None = None
        w_prior: Tensor | None = None
        if (
            self._belief_state is not None
            and act_use is not None
            and predictor_fn is not None
            and act_use.shape[0] == bsz
            and bool((has_prev_env & has_act_env).any().item())
        ):
            prior_valid = has_prev_env & has_act_env
            bel_in = torch.nan_to_num(
                self._belief_state.to(device=cam_latents.device, dtype=cam_latents.dtype),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            act_in = torch.nan_to_num(
                act_use.to(device=cam_latents.device, dtype=cam_latents.dtype),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            w_prior = predictor_fn(bel_in, act_in)

        w_post, v_post, tau_cams = self.fuse_single_step(
            cam_latents,
            cam_gates,
            w_prior=w_prior,
            w_prev=self._belief_state,
            vel_prev=self._velocity_state,
            world_basis=world_basis,
            prior_valid_mask=prior_valid,
            prev_valid_mask=has_prev_env,
        )
        self._belief_state = w_post.detach().to(dtype=torch.float32)
        self._velocity_state = v_post.detach().to(dtype=torch.float32)
        self._has_state = torch.ones((bsz,), device=cam_latents.device, dtype=torch.bool)
        return w_post, v_post, tau_cams
