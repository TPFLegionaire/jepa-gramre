"""Multi-Camera Occlusion & Complementary 3D Stereo Belief Filtering in `U_world` (`v1.3.0`-`v1.4.0`, Theorems 15 & 16).

Resolves single-frame Markov breakdown, unweighted multi-camera concatenation corruption, and Camera-0
foreshortening / isotropic shrinkage bias in action-conditioned JEPA policies:
  1. Computes per-camera `SpatialSoftmax` peak-concentration & dead-frame image gates `g_{t,c} >= 0`
     that assign exact `0.0` precision to blacked-out, NaN-dropped, lens-occluded, or uniform-glare
     camera views while remaining invariant to linear exposure shifts on active views.
  2. Extracts orthogonal complementary 3D control modes `U_{cam1 \\ cam0}` (`infer_complementary_stereo_subspace`)
     from cross-view innovation residuals `(I - Pi_{h_0}) h_1` without whitening cross-camera lighting offsets
     (Theorem 16.2), paired with spatially local `7x7` center-surround + opponent-chromaticity filtering
     (`LocalRetinaContrastNorm`).
  3. Fuses the causal `U_world` 1-step JEPA transition prior `w_{t|t-1} = P_world(F(w_{t-1|t-1}, a_{t-1}))`
     with isotropic (`v1.3.0`, Theorem 15) or anisotropic per-axis directional (`v1.4.0`, Theorem 16)
     camera precisions `tau_{t,c,d} = g_{t,c} * M_{c,d} * tau_{c,d}`, guaranteeing exact zero shrinkage bias
     on camera-exclusive 3D axes, zero corruption from blacked-out views, and full 3D object permanence.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from jepa_gramreg.numerics import no_tf32_float64_context
from jepa_gramreg.subspace_flow import infer_controllable_subspace


@dataclass(frozen=True)
class ComplementaryStereoDiagnostics:
    """Telemetry for `infer_complementary_stereo_subspace` (`v1.4.0`, Theorem 16)."""

    complementary_rank: int
    aux_dim: int
    primary_dim: int
    cross_view_explained_r2: float
    mp_threshold: float
    complementary_snr_desc: tuple[float, ...]
    residual_var_ratios_desc: tuple[float, ...]
    controllable_complementary_rank: int = 0
    observable_complementary_rank: int = 0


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


class LocalRetinaContrastNorm(nn.Module):
    """Spatially local (`7x7`) center-surround contrast + per-pixel opponent-chromaticity pre-filter.

    Eliminates smooth room illumination / white-balance shifts, radial lens vignettes, and low-frequency
    specular desk glare domes without ANY global `GroupNorm`/`BatchNorm` spatial cross-talk across distant
    regions of the frame. Uses `replicate` border padding so constant blacked-out frames yield exact `0.0`
    high-pass channels with zero artificial border rings.

    When `affine_invariant=True` (`v1.8.0`, Theorem 20 Part 3), replaces raw RGB channel passthrough with
    multi-scale (`kernel_size` fine + `macro_kernel_size` object-scale) per-channel Weber center-surround
    Z-scores and macro-contrast opponent chromaticity, achieving algebraic invariance to channel-wise
    affine photometric shifts `x'_c = a_c * x_c + b_c` (simultaneous tint + additive dark-pixel glare)
    while keeping constant dead/blackout frames at exact `0.0`.
    """

    def __init__(
        self,
        in_channels: int = 3,
        *,
        kernel_size: int = 7,
        contrast_floor: float = 0.04,
        affine_invariant: bool = False,
        macro_kernel_size: int = 15,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}.")
        if kernel_size < 3 or (kernel_size % 2) == 0:
            raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size}.")
        if macro_kernel_size < 3 or (macro_kernel_size % 2) == 0:
            raise ValueError(f"macro_kernel_size must be an odd integer >= 3, got {macro_kernel_size}.")
        if not (math.isfinite(contrast_floor) and contrast_floor > 0.0):
            raise ValueError(f"contrast_floor must be finite and > 0, got {contrast_floor!r}.")
        self.in_channels = int(in_channels)
        self.out_channels = 3 * int(in_channels)
        self.kernel_size = int(kernel_size)
        self.pad = int(kernel_size) // 2
        self.contrast_floor = float(contrast_floor)
        self.affine_invariant = bool(affine_invariant)
        self.macro_kernel_size = int(macro_kernel_size)
        self.macro_pad = int(macro_kernel_size) // 2

    def _per_channel_weber_z(self, x: Tensor, k: int, p: int) -> Tensor:
        # Fused single-pad / single-pool local mean & variance: Var(X) = E[X^2] - E[X]^2
        xx2 = torch.cat([x, x.square()], dim=1)
        pooled = F.avg_pool2d(F.pad(xx2, (p, p, p, p), mode="replicate"), kernel_size=k, stride=1)
        mu_loc, ex2_loc = pooled.chunk(2, dim=1)
        hp_raw = x - mu_loc
        hp = torch.where(hp_raw.abs() > 1.0e-6, hp_raw, torch.zeros_like(hp_raw))
        hp_var = (ex2_loc - mu_loc.square()).clamp_min(0.0)
        rms_loc = torch.sqrt(hp_var + (self.contrast_floor * self.contrast_floor))
        return hp / rms_loc

    def forward(self, img: Tensor) -> Tensor:
        if img.ndim != 4 or img.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected [B, {self.in_channels}, H, W] image tensor, got {tuple(img.shape)}."
            )
        orig_dt = img.dtype if img.dtype.is_floating_point else torch.float32
        work_dt = torch.float64 if img.dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device_type=img.device.type, enabled=False):
            x = torch.nan_to_num(img.to(dtype=work_dt), nan=0.0, posinf=0.0, neginf=0.0)
            p = self.pad
            k = self.kernel_size

            if self.affine_invariant:
                z_fine = self._per_channel_weber_z(x, k, p)
                z_macro = self._per_channel_weber_z(x, self.macro_kernel_size, self.macro_pad)
                if self.in_channels >= 3:
                    z_mu = z_macro.mean(dim=1, keepdim=True)
                    cdiff = z_macro - z_mu
                    cdiff = torch.where(cdiff.abs() > 1.0e-6, cdiff, torch.zeros_like(cdiff))
                    c_rms = torch.sqrt(cdiff.square().mean(dim=1, keepdim=True) + 0.25)
                    chrom_aff = cdiff / c_rms
                else:
                    chrom_aff = z_fine
                return torch.cat([z_fine, z_macro, chrom_aff], dim=1).to(dtype=orig_dt)

            mu_loc = F.avg_pool2d(F.pad(x, (p, p, p, p), mode="replicate"), kernel_size=k, stride=1)
            hp_raw = x - mu_loc
            hp = torch.where(hp_raw.abs() > 1.0e-6, hp_raw, torch.zeros_like(hp_raw))
            hp_var = F.avg_pool2d(
                F.pad(hp.square(), (p, p, p, p), mode="replicate"),
                kernel_size=k,
                stride=1,
            ).mean(dim=1, keepdim=True)
            rms_loc = torch.sqrt(hp_var + (self.contrast_floor * self.contrast_floor))
            hp_norm = hp / rms_loc

            if self.in_channels >= 3:
                pix_mu = x.mean(dim=1, keepdim=True)
                cdiff = x - pix_mu
                cdiff = torch.where(cdiff.abs() > 1.0e-6, cdiff, torch.zeros_like(cdiff))
                pix_rms = torch.sqrt(
                    cdiff.square().mean(dim=1, keepdim=True) + (self.contrast_floor * self.contrast_floor)
                )
                chrom = cdiff / pix_rms
            else:
                chrom = hp
            return torch.cat([x, chrom, hp_norm], dim=1).to(dtype=orig_dt)


class TrimmedIQRChannelNorm(nn.Module):
    """Per-channel interquartile (`[Q25, Q75]`) white-balance and solid-interior normalization (`v1.9.0`, Theorem 21).

    Complements `LocalRetinaContrastNorm(affine_invariant=True)` by preserving solid colored object, cube, and
    safety-LED interiors (which `7x7` center-surround high-pass filters hollow out to zero) while maintaining:
      1. Exact algebraic invariance to channel-wise positive affine illumination & dark-pixel glare shifts
         `x'_c = a_c * x_c + b_c` (`a_c > 0`, whenever `a_c * (Q75_c - Q25_c) >= iqr_floor`),
      2. Breakdown-point immunity to localized Noisy-TV / Picture-in-Picture distractors occupying `< 25%` of pixels,
      3. Exact `0.0` output on constant blacked-out, whiteout, or dead camera frames.
    """

    def __init__(
        self,
        in_channels: int = 3,
        *,
        low_q: float = 0.25,
        high_q: float = 0.75,
        iqr_floor: float = 0.04,
        clamp_val: float = 3.5,
        subsample_stride: int = 1,
        center: str = "q25",
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}.")
        if not (0.0 < low_q < high_q < 1.0):
            raise ValueError(f"Expected 0 < low_q < high_q < 1, got low_q={low_q!r}, high_q={high_q!r}.")
        if not (math.isfinite(iqr_floor) and iqr_floor > 0.0):
            raise ValueError(f"iqr_floor must be finite and > 0, got {iqr_floor!r}.")
        if not (math.isfinite(clamp_val) and clamp_val > 0.0):
            raise ValueError(f"clamp_val must be finite and > 0, got {clamp_val!r}.")
        if subsample_stride < 1:
            raise ValueError(f"subsample_stride must be >= 1, got {subsample_stride}.")
        if center not in ("q25", "midpoint"):
            raise ValueError(f"center must be 'q25' or 'midpoint', got {center!r}.")
        self.in_channels = int(in_channels)
        self.out_channels = int(in_channels)
        self.low_q = float(low_q)
        self.high_q = float(high_q)
        self.iqr_floor = float(iqr_floor)
        self.clamp_val = float(clamp_val)
        self.subsample_stride = int(subsample_stride)
        self.center = center

    def forward(self, img: Tensor) -> Tensor:
        if img.ndim != 4 or img.shape[1] != self.in_channels or img.shape[2] < 1 or img.shape[3] < 1:
            raise ValueError(
                f"Expected [B, {self.in_channels}, H>=1, W>=1] image tensor, got {tuple(img.shape)}."
            )
        orig_dt = img.dtype if img.dtype.is_floating_point else torch.float32
        if img.shape[0] == 0:
            return torch.empty(
                (0, self.in_channels, img.shape[2], img.shape[3]),
                device=img.device,
                dtype=orig_dt,
            )
        work_dt = torch.float64 if img.dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device_type=img.device.type, enabled=False):
            if img.dtype == torch.uint8:
                x = img.to(dtype=work_dt).div(255.0)
            else:
                x = torch.nan_to_num(img.to(dtype=work_dt), nan=0.0, posinf=0.0, neginf=0.0)
            x_sub = (
                x[:, :, :: self.subsample_stride, :: self.subsample_stride]
                if self.subsample_stride > 1
                else x
            )
            flat = x_sub.reshape(x.shape[0], self.in_channels, -1)
            q_levels = torch.tensor([self.low_q, self.high_q], device=x.device, dtype=work_dt)
            qs = torch.quantile(flat, q_levels, dim=-1)
            q_lo = qs[0].unsqueeze(-1).unsqueeze(-1)
            q_hi = qs[1].unsqueeze(-1).unsqueeze(-1)
            loc = q_lo if self.center == "q25" else 0.5 * (q_lo + q_hi)
            diff_raw = x - loc
            diff = torch.where(diff_raw.abs() > 1.0e-6, diff_raw, torch.zeros_like(diff_raw))
            iqr = (q_hi - q_lo).clamp_min(self.iqr_floor)
            out = (diff / iqr).clamp(-self.clamp_val, self.clamp_val)
            return out.to(dtype=orig_dt)


@torch.no_grad()
def fit_unsupervised_causal_spatial_mask(
    r0_stream: Tensor,
    r1_stream: Tensor,
    prop0: Tensor,
    actions: Tensor,
    *,
    ridge: float = 1.0e-2,
    baseline_quantile: float = 0.70,
    flicker_scale_mult: float = 6.0,
    abs_flicker_floor: float = 0.018,
    max_tv_kinematic_r2: float = 0.10,
    erode_radius: int = 2,
    min_keep_fraction: float = 0.25,
) -> Tensor:
    """Estimate a zero-privilege pixel-level causal action-predictability mask `M in {0, 1}^{1, 1, H, W}`.

    Given ONLY an observed (potentially Noisy-TV-corrupted) transition stream `(r0_stream, prop0, actions, r1_stream)`
    with ZERO paired clean reference frames, ZERO privileged 3D state, and ZERO spatial coordinate priors:
      1. Computes per-pixel temporal change magnitude `d_t(y, x) = ||I_{t+k}(y, x) - I_t(y, x)||_2`.
      2. Regresses `d_t(y, x)` onto causal robot kinematics `X = [1, prop_norm, prop_norm^2, actions_flat]`.
      3. Flags exogenous unactuated high-flicker distractor pixels (e.g. random-static banners or periodic
         flashing corner displays) whose unexplained temporal flicker exceeds `max(abs_flicker_floor,
         flicker_scale_mult * Quantile(resid_ms, baseline_quantile))` AND whose kinematic `R^2 < max_tv_kinematic_r2`,
         preventing Winner-Take-All `SpatialSoftmax` argmax hijacking before linear `U_world` projection.
    """
    if r0_stream.ndim != 4 or r1_stream.ndim != 4 or r0_stream.shape != r1_stream.shape:
        raise ValueError(
            f"Expected matching 4D [N, C, H, W] r0_stream and r1_stream, got {tuple(r0_stream.shape)} vs {tuple(r1_stream.shape)}."
        )
    n, c, h, w = r0_stream.shape
    if c < 1 or h < 1 or w < 1:
        raise ValueError(f"Expected C>=1, H>=1, W>=1, got {tuple(r0_stream.shape)}.")
    if prop0.ndim < 2 or prop0.shape[0] != n:
        raise ValueError(f"Expected prop0 shape [N={n}, ...], got {tuple(prop0.shape)}.")
    if actions.ndim < 2 or actions.shape[0] != n:
        raise ValueError(f"Expected actions shape [N={n}, ...], got {tuple(actions.shape)}.")
    if not (math.isfinite(ridge) and ridge > 0.0):
        raise ValueError(f"ridge must be finite and > 0, got {ridge!r}.")
    if not (0.0 < baseline_quantile < 1.0):
        raise ValueError(f"baseline_quantile must lie in (0, 1), got {baseline_quantile!r}.")
    if erode_radius < 0:
        raise ValueError(f"erode_radius must be >= 0, got {erode_radius}.")
    if not (0.0 < min_keep_fraction <= 1.0):
        raise ValueError(f"min_keep_fraction must lie in (0, 1], got {min_keep_fraction!r}.")

    dev = r0_stream.device
    out_dt = r0_stream.dtype if r0_stream.dtype.is_floating_point else torch.float32
    if n < 16:
        return torch.ones((1, 1, h, w), device=dev, dtype=out_dt)

    work_dt = torch.float64 if r0_stream.dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        if r0_stream.dtype == torch.uint8:
            x0 = r0_stream.to(device=dev, dtype=work_dt).div(255.0)
            x1 = r1_stream.to(device=dev, dtype=work_dt).div(255.0)
        else:
            x0 = torch.nan_to_num(r0_stream.to(device=dev, dtype=work_dt), nan=0.0, posinf=0.0, neginf=0.0)
            x1 = torch.nan_to_num(r1_stream.to(device=dev, dtype=work_dt), nan=0.0, posinf=0.0, neginf=0.0)

        d_pix = (x1 - x0).norm(dim=1)  # [N, H, W]
        y_mat = d_pix.reshape(n, h * w)

        pf = torch.nan_to_num(prop0.reshape(n, -1).to(device=dev, dtype=work_dt), nan=0.0, posinf=0.0, neginf=0.0)
        af = torch.nan_to_num(actions.reshape(n, -1).to(device=dev, dtype=work_dt), nan=0.0, posinf=0.0, neginf=0.0)
        pf_n = (pf - pf.mean(dim=0, keepdim=True)) / pf.std(dim=0, keepdim=True, unbiased=False).clamp_min(1.0e-3)
        x_reg = torch.cat(
            [torch.ones((n, 1), device=dev, dtype=work_dt), pf_n, pf_n.square(), af],
            dim=1,
        )
        k_dim = x_reg.shape[1]
        gram = (x_reg.T @ x_reg) / float(n) + float(ridge) * torch.eye(k_dim, device=dev, dtype=work_dt)
        w_ls = torch.linalg.solve(gram, (x_reg.T @ y_mat) / float(n))
        y_hat = x_reg @ w_ls
        resid_ms = (y_mat - y_hat).square().mean(dim=0)
        tot_var = (y_mat - y_mat.mean(dim=0, keepdim=True)).square().mean(dim=0).clamp_min(1.0e-8)
        dof_scale = float(max(n - 1, 1)) / float(max(n - k_dim, 1))
        r2_raw = 1.0 - resid_ms / tot_var
        r2_kin = (1.0 - (1.0 - r2_raw) * dof_scale).clamp(0.0, 1.0)

        q_base = float(torch.quantile(resid_ms, float(baseline_quantile)).item())
        thresh = max(float(abs_flicker_floor), float(flicker_scale_mult) * q_base)
        is_tv = (resid_ms > thresh) & (r2_kin < float(max_tv_kinematic_r2))
        keep = (~is_tv).to(dtype=work_dt).view(1, 1, h, w)
        if erode_radius > 0 and min(h, w) > 2 * erode_radius:
            r_e = int(erode_radius)
            k_e = 2 * r_e + 1
            keep = -F.max_pool2d(-F.pad(keep, (r_e, r_e, r_e, r_e), mode="replicate"), kernel_size=k_e, stride=1)
        if float(keep.mean().item()) < float(min_keep_fraction):
            return torch.ones((1, 1, h, w), device=dev, dtype=out_dt)
        return keep.to(dtype=out_dt)


@torch.no_grad()
def infer_complementary_stereo_subspace(
    h_primary_t: Tensor,
    h_primary_next: Tensor,
    h_aux_t: Tensor,
    h_aux_next: Tensor,
    a_t: Tensor,
    *,
    max_complementary_dim: int = 4,
    horizon: int = 4,
    ridge: float = 1.0e-3,
    min_complementary_var_ratio: float = 0.06,
    snr_safety: float = 1.05,
    include_observability: bool = True,
    obs_mp_safety: float = 1.45,
    task_ids: Tensor | None = None,
) -> tuple[Tensor, Tensor, ComplementaryStereoDiagnostics]:
    """Infer an orthonormal basis `U_comp [F_aux, d_comp]` on Auxiliary Camera features for `U_{aux \\ primary}`.

    Regresses `h_aux` onto `h_primary` via SPD ridge to isolate the cross-view orthogonal innovation
    residual `r_aux = h_aux - Pi_{h_primary}(h_aux)`, then extracts:
      1. Complementary controllable axes (`W_H` above the `H`-scaled Marchenko-Pastur edge with 1-step
         conditional action partial-`R^2`, e.g. vertical end-effector height `z_ee`, `Theorem 16.2`), and
      2. Optional complementary Kalman-observable pre-contact target axes (`O_H` above the Wachter/MP
         canonical-correlation null edge after quadratic ego-holonomy unmixing, e.g. vertical target height
         `z_tgt` with `B_z = 0`, `Theorem 12 + Theorem 16`).
    At runtime, `(h_aux - mu_aux) @ U_comp / sigma_comp` evaluates purely on `h_aux` with zero read of `h_primary`.
    """
    if h_primary_t.ndim != 2 or h_aux_t.ndim != 2 or a_t.ndim != 2:
        raise ValueError("h_primary_t, h_aux_t, and a_t must be 2D [N, D] tensors.")
    n_rows = int(h_primary_t.shape[0])
    d_prim = int(h_primary_t.shape[1])
    d_aux = int(h_aux_t.shape[1])
    if (
        h_primary_next.shape != (n_rows, d_prim)
        or h_aux_next.shape != (n_rows, d_aux)
        or a_t.shape[0] != n_rows
    ):
        raise ValueError(
            "Mismatched transition shapes in infer_complementary_stereo_subspace: "
            f"primary={tuple(h_primary_t.shape)}->{tuple(h_primary_next.shape)}, "
            f"aux={tuple(h_aux_t.shape)}->{tuple(h_aux_next.shape)}, a={tuple(a_t.shape)}."
        )

    orig_dt = h_aux_t.dtype if h_aux_t.dtype.is_floating_point else torch.float32
    dev = h_aux_t.device
    if task_ids is not None:
        tid_check = task_ids.reshape(-1)
        if int(tid_check.shape[0]) != n_rows:
            raise ValueError(
                f"task_ids length {int(tid_check.shape[0])} must match transition rows {n_rows}."
            )
        if tid_check.numel() > 0 and bool((tid_check < 0).any().item()):
            raise ValueError("task_ids must be non-negative integers (>= 0).")
    cap = max(0, min(int(max_complementary_dim), d_aux))
    if cap == 0 or n_rows < max(16, int(a_t.shape[1]) + 4):
        empty_u = torch.zeros((d_aux, 0), device=dev, dtype=orig_dt)
        empty_s = torch.ones((0,), device=dev, dtype=orig_dt)
        return (
            empty_u,
            empty_s,
            ComplementaryStereoDiagnostics(
                complementary_rank=0,
                aux_dim=d_aux,
                primary_dim=d_prim,
                cross_view_explained_r2=0.0,
                mp_threshold=0.0,
                complementary_snr_desc=(),
                residual_var_ratios_desc=(),
            ),
        )

    with no_tf32_float64_context():
        h0 = torch.nan_to_num(h_primary_t.detach().to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
        h0_n = torch.nan_to_num(h_primary_next.detach().to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
        h1 = torch.nan_to_num(h_aux_t.detach().to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
        h1_n = torch.nan_to_num(h_aux_next.detach().to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
        act = torch.nan_to_num(a_t.detach().to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)

        mu0 = h0.mean(dim=0, keepdim=True)
        mu1 = h1.mean(dim=0, keepdim=True)
        x0 = h0 - mu0
        x0_n = h0_n - mu0
        y1 = h1 - mu1
        y1_n = h1_n - mu1

        scale_n = 1.0 / float(max(n_rows, 1))
        gram0 = (x0.T @ x0) * scale_n + max(float(ridge), 1.0e-5) * torch.eye(d_prim, device=dev, dtype=torch.float64)
        w_cross = torch.linalg.solve(gram0, (x0.T @ y1) * scale_n)

        r1 = y1 - x0 @ w_cross
        r1_n = y1_n - x0_n @ w_cross

        tot_energy = float(y1.square().sum().item())
        res_energy = float(r1.square().sum().item())
        cross_r2 = float(max(0.0, min(1.0, 1.0 - res_energy / max(tot_energy, 1.0e-12))))

        max_res_var = float(r1.square().mean(dim=0).amax().item())
        if max_res_var < 1.0e-6:
            empty_u = torch.zeros((d_aux, 0), device=dev, dtype=orig_dt)
            empty_s = torch.ones((0,), device=dev, dtype=orig_dt)
            return (
                empty_u,
                empty_s,
                ComplementaryStereoDiagnostics(
                    complementary_rank=0,
                    aux_dim=d_aux,
                    primary_dim=d_prim,
                    cross_view_explained_r2=cross_r2,
                    mp_threshold=0.0,
                    complementary_snr_desc=(),
                    residual_var_ratios_desc=(),
                ),
            )

        # Restrict to active non-zero auxiliary columns (e.g. after sparse keypoint projection aux_cam_proj)
        # so zeroed columns never inflate Marchenko-Pastur d_amb or pollute covariance whitening!
        active_col_mask = (y1.square().mean(dim=0) > 1.0e-7) & (r1.square().mean(dim=0) > 1.0e-7)
        active_idx = torch.nonzero(active_col_mask, as_tuple=False).reshape(-1)
        if int(active_idx.numel()) == 0:
            empty_u = torch.zeros((d_aux, 0), device=dev, dtype=orig_dt)
            empty_s = torch.ones((0,), device=dev, dtype=orig_dt)
            return (
                empty_u,
                empty_s,
                ComplementaryStereoDiagnostics(
                    complementary_rank=0,
                    aux_dim=d_aux,
                    primary_dim=d_prim,
                    cross_view_explained_r2=cross_r2,
                    mp_threshold=0.0,
                    complementary_snr_desc=(),
                    residual_var_ratios_desc=(),
                ),
            )
        y1_all = y1
        y1 = y1[:, active_idx]
        r1 = r1[:, active_idx]
        r1_n = r1_n[:, active_idx]
        d_act_aux = int(active_idx.numel())
        cap = min(cap, d_act_aux)

        u_cand_f, c_diag = infer_controllable_subspace(
            r1,
            act,
            r1_n,
            horizon=horizon,
            ridge=ridge,
            fixed_subspace_dim=d_act_aux,
            max_subspace_dim=d_act_aux,
            quenched_var_floor=1.0e-5,
            resid_var_floor=1.0e-5,
        )
        u_cand = u_cand_f.to(dtype=torch.float64)
        # Unlike single-view Gramian rank inference (where all m_act motor actions act on the view),
        # complementary residual r1 has already projected out Camera 0's controllable actions, so
        # persistent slow clutter (A ~ 1, B = 0) accumulating ~H * mp_threshold OLS Wishart noise
        # must be rejected at EVERY index j >= 0 via both H-scaled SNR and 1-step partial action R^2!
        m_act = int(act.shape[1])
        act_c = act - act.mean(dim=0, keepdim=True)
        snr_thresh = max(
            float(c_diag.mp_threshold) * float(snr_safety),
            2.2 * float(max(1, horizon)) * float(c_diag.mp_threshold),
        )
        wachter_act_edge = ((math.sqrt(float(d_act_aux)) + math.sqrt(float(m_act))) ** 2) / float(
            max(n_rows - d_prim, 24)
        )
        partial_act_r2_floor = max(
            0.025,
            3.5 * float(m_act) / float(max(n_rows - d_prim, 16)),
            1.45 * wachter_act_edge,
        )

        kept_cols: list[Tensor] = []
        kept_snrs: list[float] = []
        kept_ratios: list[float] = []
        for j in range(u_cand.shape[1]):
            snr_j = float(c_diag.snr_eigenvalues_desc[j]) if j < len(c_diag.snr_eigenvalues_desc) else 0.0
            if snr_j <= snr_thresh:
                continue
            if kept_cols and snr_j < 0.015 * max(kept_snrs[0], 1.0e-8):
                continue
            uj = u_cand[:, j]
            q0 = (r1 @ uj).unsqueeze(-1)  # [N, 1]
            q1 = (r1_n @ uj).unsqueeze(-1)  # [N, 1]
            var_res_j = float(q0.square().mean().item())
            var_tot_j = float((y1 @ uj).square().mean().item())
            ratio_j = var_res_j / max(var_tot_j, 1.0e-12)
            if var_res_j < 1.0e-5 or ratio_j < float(min_complementary_var_ratio):
                continue

            # Theorem 13 + Theorem 16: Reject memoryless nonlinear holonomic shadows/glare of Camera 0 + accepted axes!
            holo_parts: list[Tensor] = []
            if n_rows >= 8 * d_prim:
                x0_sq = x0.square()
                holo_parts.append(x0_sq - x0_sq.mean(dim=0, keepdim=True))
            if kept_cols:
                s_prev = r1 @ torch.stack(kept_cols, dim=1)
                sp_sq = s_prev.square()
                holo_parts.extend([s_prev, sp_sq - sp_sq.mean(dim=0, keepdim=True)])
            if holo_parts:
                h_basis = torch.cat(holo_parts, dim=1)
                k_hb = int(h_basis.shape[1])
                if n_rows >= 4 * k_hb:
                    g_hb = (h_basis.T @ h_basis) * scale_n + 1.0e-4 * torch.eye(k_hb, device=dev, dtype=torch.float64)
                    q0_c_h = q0 - q0.mean(dim=0, keepdim=True)
                    q0_hat_h = h_basis @ torch.linalg.solve(g_hb, (h_basis.T @ q0_c_h) * scale_n)
                    holo_r2 = 1.0 - float((q0_c_h - q0_hat_h).square().sum().item()) / max(
                        float(q0_c_h.square().sum().item()), 1.0e-12
                    )
                    if holo_r2 > 0.35:
                        continue

            # 1-step conditional action partial R^2 given [x0, accepted_comp_ctrl, q0] (never conditioning on
            # unaccepted target columns of r1, which would mask deterministic expert policies a_t = pi(ee, tgt)!)
            cond_parts = [x0, q0] if not kept_cols else [x0, r1 @ torch.stack(kept_cols, dim=1), q0]
            xc0 = torch.cat(cond_parts, dim=1)
            xca = torch.cat([xc0, act_c], dim=1)
            kc0 = int(xc0.shape[1])
            g_c0 = (xc0.T @ xc0) * scale_n + 1.0e-4 * torch.eye(kc0, device=dev, dtype=torch.float64)
            g_ca = (xca.T @ xca) * scale_n + 1.0e-4 * torch.eye(kc0 + m_act, device=dev, dtype=torch.float64)
            err_s = q1 - xc0 @ torch.linalg.solve(g_c0, (xc0.T @ q1) * scale_n)
            err_sa = q1 - xca @ torch.linalg.solve(g_ca, (xca.T @ q1) * scale_n)
            partial_r2 = 1.0 - float(err_sa.square().sum().item()) / max(float(err_s.square().sum().item()), 1.0e-12)
            if partial_r2 >= partial_act_r2_floor:
                kept_cols.append(uj)
                kept_snrs.append(snr_j)
                kept_ratios.append(ratio_j)
                if len(kept_cols) >= cap:
                    break

        n_ctrl_kept = len(kept_cols)
        # Theorem 12 + Theorem 16: Rescue pre-contact Kalman-observable 3D target axes (B_z = 0, O_H > tau_Wachter)
        # in the orthogonal complement of complementary controllable axes while rejecting quadratic ego-glare & clutter.
        if include_observability and len(kept_cols) < cap and n_rows >= 48:
            d_c_comp = len(kept_cols)
            if d_c_comp > 0:
                u_cc_q, r_cc_q = torch.linalg.qr(torch.stack(kept_cols, dim=1))
                d_cc = torch.diagonal(r_cc_q)
                u_cc = u_cc_q * torch.where(d_cc >= 0.0, torch.ones_like(d_cc), -torch.ones_like(d_cc)).unsqueeze(0)
                uf_c, _, _ = torch.linalg.svd(u_cc, full_matrices=True)
                u_perp = uf_c[:, d_c_comp:]
                s_comp = r1 @ u_cc
            else:
                u_perp = torch.eye(d_act_aux, device=dev, dtype=torch.float64)
                s_comp = torch.zeros((n_rows, 0), device=dev, dtype=torch.float64)

            d_rem = int(u_perp.shape[1])
            if d_rem > 0:
                known_parts = [x0]
                if d_c_comp > 0:
                    known_parts.append(s_comp)
                    sc2 = s_comp.square()
                    known_parts.append(sc2 - sc2.mean(dim=0, keepdim=True))
                if n_rows >= 8 * (d_prim * 2 + 2 * d_c_comp):
                    x02 = x0.square()
                    known_parts.append(x02 - x02.mean(dim=0, keepdim=True))
                s_known = torch.cat(known_parts, dim=1)
                k_kn = int(s_known.shape[1])

                tids_norm: Tensor | None = None
                uniq_t: list[int] = [0]
                if task_ids is not None and int(task_ids.numel()) == n_rows:
                    tids_norm = task_ids.reshape(-1).to(device=dev, dtype=torch.long)
                    u_list = [int(v) for v in torch.unique(tids_norm, sorted=True).tolist()]
                    valid_u = [v for v in u_list if int((tids_norm == v).sum().item()) >= 32]
                    if len(valid_u) >= 2:
                        uniq_t = valid_u
                    else:
                        tids_norm = None

                m_union = len(uniq_t)
                union_pad = 0.30 * math.sqrt(max(0.0, math.log(float(m_union)))) if m_union >= 2 else 0.0
                cand_obs_vecs: list[tuple[float, Tensor]] = []

                for t_val in uniq_t:
                    if tids_norm is None:
                        s_kn_m = s_known
                        r1_m = r1
                        act_m = act_c
                    else:
                        m_mask = tids_norm == t_val
                        s_kn_m = s_known[m_mask]
                        r1_m = r1[m_mask]
                        act_m = act_c[m_mask]
                    n_m = int(r1_m.shape[0])
                    sc_m = 1.0 / float(max(n_m, 1))
                    s_kn_mc = s_kn_m - s_kn_m.mean(dim=0, keepdim=True)
                    gram_kn = (s_kn_mc.T @ s_kn_mc) * sc_m + 1.0e-3 * torch.eye(k_kn, device=dev, dtype=torch.float64)

                    q_perp0 = r1_m @ u_perp
                    q_perp0 = q_perp0 - q_perp0.mean(dim=0, keepdim=True)
                    q_res0 = q_perp0 - s_kn_mc @ torch.linalg.solve(gram_kn, (s_kn_mc.T @ q_perp0) * sc_m)
                    q_res0 = q_res0 - q_res0.mean(dim=0, keepdim=True)
                    act_mc = act_m - act_m.mean(dim=0, keepdim=True)
                    a_res = act_mc - s_kn_mc @ torch.linalg.solve(gram_kn, (s_kn_mc.T @ act_mc) * sc_m)
                    a_res = a_res - a_res.mean(dim=0, keepdim=True)

                    cov_a = (a_res.T @ a_res) * sc_m
                    ev_a, vc_a = torch.linalg.eigh(0.5 * (cov_a + cov_a.T))
                    ev_a_max = float(ev_a.max().item()) if ev_a.numel() > 0 else 0.0
                    act_a = ev_a > max(1.0e-6, 0.03 * ev_a_max)
                    p_eff = int(act_a.sum().item())

                    cov_q = (q_res0.T @ q_res0) * sc_m
                    ev_q, vc_q = torch.linalg.eigh(0.5 * (cov_q + cov_q.T))
                    ev_q_max = float(ev_q.max().item()) if ev_q.numel() > 0 else 0.0

                    if p_eff > 0 and ev_q_max > 1.0e-5:
                        a_white = (a_res @ vc_a[:, act_a]) / torch.sqrt(torch.clamp(ev_a[act_a], min=1.0e-8)).unsqueeze(0)
                        floor_q = max(1.0e-3, 0.02 * ev_q_max)
                        gate_q = torch.clamp(ev_q / max(floor_q, 1.0e-12), min=0.0, max=1.0)
                        inv_sq_q = gate_q / torch.sqrt(torch.clamp(ev_q, min=floor_q))
                        mq_inv_sqrt = (vc_q * inv_sq_q.unsqueeze(0)) @ vc_q.T
                        q_white = q_res0 @ mq_inv_sqrt

                        g_qa = (q_white.T @ a_white) * sc_m
                        o_mat = g_qa @ g_qa.T
                        r2_asc, vo_asc = torch.linalg.eigh(0.5 * (o_mat + o_mat.T))
                        r2_desc = torch.clamp(torch.flip(r2_asc, dims=[0]), min=0.0, max=1.0)
                        vo_desc = torch.flip(vo_asc, dims=[1])

                        n_eff = max(float(n_m - min(k_kn, n_m // 2)), 24.0)
                        mp_obs_base = ((math.sqrt(float(d_rem)) + math.sqrt(float(p_eff)) + union_pad) ** 2) / n_eff
                        mp_obs_thresh = min(0.85, max(0.055, float(obs_mp_safety) * mp_obs_base))

                        for j_o in range(min(d_rem, int(r2_desc.shape[0]))):
                            r2_oj = float(r2_desc[j_o].item())
                            if r2_oj <= mp_obs_thresh:
                                break
                            uj_raw = u_perp @ (mq_inv_sqrt @ vo_desc[:, j_o])
                            uj_norm = float(uj_raw.norm().item())
                            if uj_norm > 1.0e-8:
                                cand_obs_vecs.append((r2_oj, uj_raw / uj_norm))

                if m_union >= 2:
                    cand_obs_vecs.sort(key=lambda item: item[0], reverse=True)

                for r2_oj, uj_cand in cand_obs_vecs:
                    if len(kept_cols) >= cap:
                        break
                    uj_o = uj_cand
                    if kept_cols:
                        u_existing, _ = torch.linalg.qr(torch.stack(kept_cols, dim=1))
                        uj_orth = uj_o - u_existing @ (u_existing.T @ uj_o)
                        orth_norm = float(uj_orth.norm().item())
                        if orth_norm < (0.35 if m_union >= 2 else 1.0e-6):
                            continue
                        uj_o = uj_orth / orth_norm
                    qo0 = r1 @ uj_o
                    qo1 = r1_n @ uj_o
                    var_res_o = float(qo0.square().mean().item())
                    var_tot_o = float((y1 @ uj_o).square().mean().item())
                    ratio_o = var_res_o / max(var_tot_o, 1.0e-12)
                    qo0_c = qo0 - qo0.mean()
                    qo1_c = qo1 - qo1.mean()
                    den_po = float((qo0_c.square().sum() * qo1_c.square().sum()).item()) + 1.0e-12
                    persist_r2 = float((qo0_c * qo1_c).sum().item() ** 2) / den_po
                    if var_res_o >= 1.0e-5 and ratio_o >= float(min_complementary_var_ratio) and persist_r2 >= 0.35:
                        kept_cols.append(uj_o)
                        kept_snrs.append(r2_oj)
                        kept_ratios.append(ratio_o)
                        if len(kept_cols) >= cap:
                            break

        if not kept_cols:
            empty_u = torch.zeros((d_aux, 0), device=dev, dtype=orig_dt)
            empty_s = torch.ones((0,), device=dev, dtype=orig_dt)
            return (
                empty_u,
                empty_s,
                ComplementaryStereoDiagnostics(
                    complementary_rank=0,
                    aux_dim=d_aux,
                    primary_dim=d_prim,
                    cross_view_explained_r2=cross_r2,
                    mp_threshold=float(c_diag.mp_threshold),
                    complementary_snr_desc=tuple(float(v) for v in c_diag.snr_eigenvalues_desc[:cap]),
                    residual_var_ratios_desc=(),
                ),
            )

        u_raw = torch.stack(kept_cols, dim=1)
        q_comp, r_comp = torch.linalg.qr(u_raw)
        d_diag = torch.diagonal(r_comp)
        sgn = torch.where(d_diag >= 0.0, torch.ones_like(d_diag), -torch.ones_like(d_diag))
        u_comp_sub = q_comp * sgn.unsqueeze(0)
        u_comp = torch.zeros((d_aux, u_comp_sub.shape[1]), device=dev, dtype=torch.float64)
        u_comp[active_idx, :] = u_comp_sub
        sigma_comp = torch.sqrt((y1_all @ u_comp).square().mean(dim=0) + 1.0e-6).clamp_min(1.0e-2)

    n_tot_kept = int(u_comp.shape[1])
    n_c_kept = min(n_ctrl_kept, n_tot_kept)
    diag = ComplementaryStereoDiagnostics(
        complementary_rank=n_tot_kept,
        aux_dim=d_aux,
        primary_dim=d_prim,
        cross_view_explained_r2=cross_r2,
        mp_threshold=float(c_diag.mp_threshold),
        complementary_snr_desc=tuple(kept_snrs),
        residual_var_ratios_desc=tuple(kept_ratios),
        controllable_complementary_rank=n_c_kept,
        observable_complementary_rank=max(0, n_tot_kept - n_c_kept),
    )
    return u_comp.to(dtype=orig_dt), sigma_comp.to(dtype=orig_dt), diag


class KalmanWorldBeliefFilter(nn.Module):
    """Precision-weighted causal `U_world` belief & velocity filter (`Theorems 15 & 16`).

    Supports both:
      - Stateless multi-step sequence filtering (`filter_sequence`) for training on video chunks, and
      - Stateful online episode filtering (`reset`, `step`, `record_action`) for closed-loop control.

    Note on `camera_obs_mask`: `[C, D]` masks per-camera ambient/slot coordinates prior to `world_basis`
    projection (expecting per-camera unobservable slots to align with coordinate axes or block-diagonal
    `world_basis` blocks as constructed by `JEPAGramRegPolicy._compose_primary_and_stereo_bases`).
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
        anisotropic_precision: bool = False,
        camera_obs_mask: Tensor | None = None,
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
        self.anisotropic_precision = bool(anisotropic_precision)

        def _inv_softplus(y: float) -> float:
            y_c = max(1.0e-4, y)
            return math.log(math.expm1(y_c)) if y_c < 20.0 else y_c

        p_raw = torch.tensor(
            _inv_softplus(max(1.0e-4, init_prior_precision - min_prior_precision)),
            dtype=torch.float32,
        )
        c_shape = (self.num_cameras, self.latent_dim) if self.anisotropic_precision else (self.num_cameras,)
        c_raw = torch.full(
            c_shape,
            _inv_softplus(init_camera_precision),
            dtype=torch.float32,
        )
        if learnable_precisions:
            self.raw_prior_precision = nn.Parameter(p_raw)
            self.raw_camera_precisions = nn.Parameter(c_raw)
        else:
            self.register_buffer("raw_prior_precision", p_raw)
            self.register_buffer("raw_camera_precisions", c_raw)

        if camera_obs_mask is not None:
            if camera_obs_mask.shape != (self.num_cameras, self.latent_dim):
                raise ValueError(
                    f"camera_obs_mask must have shape ({self.num_cameras}, {self.latent_dim}), "
                    f"got {tuple(camera_obs_mask.shape)}."
                )
            m_init = torch.clamp(
                torch.nan_to_num(camera_obs_mask.to(dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0),
                min=0.0,
                max=1.0,
            )
            self.register_buffer("camera_obs_mask", m_init)
        elif self.anisotropic_precision:
            self.register_buffer(
                "camera_obs_mask",
                torch.ones((self.num_cameras, self.latent_dim), dtype=torch.float32),
            )
        else:
            self.camera_obs_mask: Tensor | None = None

        # Transient online rollout buffers (non-persistent so checkpoints never serialize stale episode states)
        self._belief_state: Tensor | None = None
        self._velocity_state: Tensor | None = None
        self._last_action: Tensor | None = None
        self._has_state: Tensor | None = None
        self._has_action: Tensor | None = None

    def set_camera_obs_mask(self, mask: Tensor) -> None:
        """Update structural per-(camera, axis) observability mask `[C, D]` in `[0, 1]` (`0.0` = blind/foreshortened)."""
        if mask.shape != (self.num_cameras, self.latent_dim):
            raise ValueError(
                f"Expected mask shape ({self.num_cameras}, {self.latent_dim}), got {tuple(mask.shape)}."
            )
        clean_m = torch.clamp(
            torch.nan_to_num(mask.detach().to(dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0),
            min=0.0,
            max=1.0,
        )
        if self.camera_obs_mask is None:
            self.register_buffer("camera_obs_mask", clean_m.to(device=self.raw_camera_precisions.device))
        else:
            self.camera_obs_mask.copy_(clean_m.to(device=self.camera_obs_mask.device))

    @property
    def prior_precision(self) -> Tensor:
        return F.softplus(self.raw_prior_precision) + self.min_prior_precision

    @property
    def camera_dim_precisions(self) -> Tensor:
        """Return `[C, D]` directional precisions (`0.0` identically where `camera_obs_mask == 0`)."""
        base = F.softplus(self.raw_camera_precisions) + 1.0e-3
        if base.ndim == 1:
            base = base.unsqueeze(-1).expand(self.num_cameras, self.latent_dim)
        if self.camera_obs_mask is not None:
            m = self.camera_obs_mask.to(device=base.device, dtype=base.dtype)
            return torch.where(m > 0.0, base * m, torch.zeros_like(base))
        return base

    @property
    def camera_base_precisions(self) -> Tensor:
        """Return `[C]` mean active camera precisions (exact 1D vector when `anisotropic_precision=False`)."""
        if self.raw_camera_precisions.ndim == 1 and self.camera_obs_mask is None:
            return F.softplus(self.raw_camera_precisions) + 1.0e-3
        dim_p = self.camera_dim_precisions
        if self.camera_obs_mask is not None:
            m_pos = (self.camera_obs_mask.to(device=dim_p.device) > 0.0).to(dtype=dim_p.dtype)
            denom = m_pos.sum(dim=-1).clamp_min(1.0)
            return (dim_p * m_pos).sum(dim=-1) / denom
        return dim_p.mean(dim=-1)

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

        if not self.anisotropic_precision and self.camera_obs_mask is None:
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
        else:
            dim_prec = self.camera_dim_precisions.to(device=dev, dtype=torch.float32)  # [C_cfg, D]
            if n_cams <= dim_prec.shape[0]:
                cam_dim_scale = dim_prec[:n_cams]
            else:
                pad_cd = dim_prec[-1:].expand(n_cams - dim_prec.shape[0], self.latent_dim)
                cam_dim_scale = torch.cat([dim_prec, pad_cd], dim=0)

            gate_pos = (gates_clean > 0.0).unsqueeze(-1)  # [B, C, 1]
            scale_pos = cam_dim_scale.unsqueeze(0) > 0.0  # [1, C, D]
            tau_cam_dim = torch.where(
                gate_pos & scale_pos,
                gates_clean.unsqueeze(-1) * cam_dim_scale.unsqueeze(0),
                torch.zeros((bsz, n_cams, self.latent_dim), device=dev, dtype=torch.float32),
            )  # [B, C, D]

            # Sanitize corrupted/NaN or structurally blind (scale_pos == False) camera slots BEFORE _project_world
            # so 0.0 * NaN or garbage on a blind ambient slot never leaks into active axes through world_basis.
            z_safe = torch.where(
                gate_pos & scale_pos,
                torch.nan_to_num(z_f32, nan=0.0, posinf=0.0, neginf=0.0),
                torch.zeros_like(z_f32),
            )
            y_world = _project_world(z_safe, uw)  # [B, C, D]
            obs_num = (tau_cam_dim * y_world).sum(dim=1)  # [B, D]
            obs_tau = tau_cam_dim.sum(dim=1)  # [B, D]

            active_dims = scale_pos.to(dtype=torch.float32).sum(dim=-1).clamp_min(1.0)  # [1, C]
            tau_cams = torch.where(
                gates_clean > 0.0,
                tau_cam_dim.sum(dim=-1) / active_dims,
                torch.zeros_like(gates_clean),
            )  # [B, C]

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
            tau_dyn_vec = torch.where(
                finite_wp,
                tau_dyn_scalar.expand(bsz, 1),
                torch.zeros((bsz, 1), device=dev, dtype=torch.float32),
            )
            tot_tau = tau_dyn_vec + obs_tau
            has_any = tot_tau > 1.0e-8
            w_post = torch.where(
                has_any,
                (tau_dyn_vec * wp + obs_num) / tot_tau.clamp_min(1.0e-8),
                torch.zeros((bsz, self.latent_dim), device=dev, dtype=torch.float32),
            )
        else:
            # Initial frame t=0 (no dynamics prior yet): normalize over active cameras per axis, or 0 on total blackout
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
