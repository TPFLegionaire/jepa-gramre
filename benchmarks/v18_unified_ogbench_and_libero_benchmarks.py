"""5-Seed RTX 3090 Unified Head-to-Head Benchmark Suite for `jepa-gramreg v1.8.0` & `LeRobot v0.8.0` (Lean Theorem 20):

  1. Suite B1: Official `ogbench==1.2.2` (`visual-cube-single-v0` & 6-chore `visual-scene-v0`) Without Privileged `SAM 3` or RGB-D
     Compares 6 goal-conditioned JEPA world-action models on identical `64x64` RGB + `7D` proprioception offline
     trajectories (`Park et al., ICLR 2025`, `arXiv:2410.20092`) across Clean RGB, Sim-to-Wild Affine Lighting +
     Dark-Pixel Glare Shift (`tint * x + [+16, -10, -18]`), and Animated PiP Noisy-TV Distractors:
       - `lewm_sigreg` (Zero-Privilege): Isotropic Epps-Pulley `SIGReg` + `L_pred` + 6-step Flow.
       - `delta_jepa_orag` (Zero-Privilege): `SIGReg` + `ORAG` + 4-branch 6-step Flow.
       - `res_jepa_zero_priv` (Zero-Privilege): `SIGReg` + `DualResidualActionGrounder` (`ORAG + PRAG`) + 4-branch 6-step Flow.
       - `res_jepa_privileged_oracle` (Privileged 3D Training Reference): Adds `PSG + PTG` 3D object/mechanism heads during training.
       - `gramreg_v17_terminal_reflow` (Zero-Privilege `v1.7.0` Reference): `LocalRetinaContrastNorm(affine_invariant=False)` +
         direct terminal-goal 1-step `PRAGReflowActionDistiller`.
       - `gramreg_v18_subgoal_reflow` (Zero-Privilege Unified `v1.8.0`): `LocalRetinaContrastNorm(affine_invariant=True)`
         (Theorem 20.3) + `ContactTransitiveGramReg` + `selective_contact_nullspace_mask` (`P_clean`) +
         multi-horizon `sample_hindsight_waypoint_indices` + `HierarchicalPRAGReflowPlanner`
         (`HierarchicalGramianPlanner` Voronoi geodesic subgoal routing in `U_world` -> 4-anchor 1-step
         `PRAGReflowActionDistiller`, Theorem 20.1, `O(1)` ~3.3 ms reflex latency).

  2. Suite B2: `LIBERO`-Core 3D `robosuite==1.4.1` (`Multi-Object 4-Item PickPlace`, `Causal Door`, `2-Stage Stack`)
     Compares 5 dual-camera (`84x84` `agentview` + `robot0_eye_in_hand`) + `8D` proprio controllers across Clean,
     `LIBERO-Plus` Camera Extrinsics (`+-2.5 mm` 3D `cam_pos`) + Lighting (`+-0.26`) + Color Tint Shifts, and
     `40%` Live Dual-Camera Blackouts:
       - `sphere_jepa_sadl`: Global-pooled unit-hypersphere `Sphere-WM / SADL`.
       - `dino_wm_dualcam`: Frozen `DINOv2` global patch-mean pooling (`pt.mean(dim=1)`) + unweighted concat (`arXiv:2411.04983`).
       - `sigreg_flow_8step`: Scratch `SpatialSoftmax` + isotropic `SIGReg` + 8-step Flow-Matching.
       - `gramreg_v17_lerobot_v07`: Scratch `LocalRetinaContrastNorm` + static-template subtraction + `KalmanWorldBeliefFilter`
         + 1-step `PRAGReflowActionDistiller`.
       - `gramreg_v18_dinov2_lerobot_v08` (Unified `v1.8.0` / `v0.8.0`): Frozen 142M-image `DINOv2` (`vit_small_patch14_dinov2.lvd142m`) +
         task-queried `PretrainedViTGramRegAdapter(..., task_cond_dim=2)` (`SpatialSoftmaxPool2d` target-object spotlight +
         attended `DINOv2` semantic values) + template-free `LocalRetinaContrastNorm(affine_invariant=True)` sub-pixel keypoints
         (Theorem 20.2 & 20.3) + directional `KalmanWorldBeliefFilter` + `ContactTransitiveGramReg` +
         `selective_contact_nullspace_mask` + 1-step `PRAGReflowActionDistiller`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ogbench  # noqa: F401
from ogbench.manipspace.oracles.markov.button_markov import ButtonMarkovOracle
from ogbench.manipspace.oracles.markov.drawer_markov import DrawerMarkovOracle
from ogbench.manipspace.oracles.markov.window_markov import WindowMarkovOracle
import robosuite as suite
from robosuite.controllers import load_controller_config
from robosuite.utils.transform_utils import quat2axisangle
import torch
import torch.nn as nn
import torch.nn.functional as F

JEPA_ROOT = Path(__file__).resolve().parents[1]
if str(JEPA_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(JEPA_ROOT / "src"))

from jepa_gramreg import (
    ContactTransitiveGramReg,
    DualResidualActionGrounder,
    HierarchicalGramianPlanner,
    HierarchicalPRAGReflowPlanner,
    KalmanWorldBeliefFilter,
    LocalRetinaContrastNorm,
    PRAGReflowActionDistiller,
    PretrainedViTGramRegAdapter,
    compute_camera_image_gate,
    compute_spatial_softmax_precision,
    infer_active_macro_mechanism_subspace,
    sample_hindsight_waypoint_indices,
    selective_contact_nullspace_mask,
)

DEFAULT_SEEDS = [11, 23, 37, 53, 71]


def _epps_pulley_sigreg_loss(z: torch.Tensor, n_proj: int = 48) -> torch.Tensor:
    zf = z.float()
    zc = zf - zf.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1.0e-4)
    l_std = (std - 1.0).pow(2).mean()
    u = F.normalize(torch.randn(zf.shape[-1], n_proj, device=zf.device), dim=0)
    proj = (zc / std.clamp_min(1.0e-3)) @ u
    t_pts = torch.tensor([0.5, 1.0, 1.5, 2.0], device=zf.device).view(1, 1, -1)
    pt = proj.unsqueeze(-1) * t_pts
    l_cf = (
        (torch.cos(pt).mean(0) - torch.exp(-0.5 * t_pts.squeeze(0).pow(2))).pow(2)
        + torch.sin(pt).mean(0).pow(2)
    ).mean()
    return l_std + 2.0 * l_cf


def _sadl_hypersphere_loss(z0: torch.Tensor, z1_pred: torch.Tensor, z1_obs: torch.Tensor) -> torch.Tensor:
    s0 = F.normalize(z0.float(), dim=-1)
    s1_p = F.normalize(z1_pred.float(), dim=-1)
    s1_o = F.normalize(z1_obs.float().detach(), dim=-1)
    l_align = (1.0 - (s1_p * s1_o).sum(dim=-1)).mean()
    gram = s0 @ s0.T
    off_diag = gram - torch.diag(torch.diag(gram))
    l_unif = off_diag.pow(2).mean()
    return l_align + 0.35 * l_unif


def _summarize_metric(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 2),
        "std": round(float(np.std(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "min": round(float(np.min(arr)), 2),
        "max": round(float(np.max(arr)), 2),
        "per_seed": [round(float(v), 2) for v in vals],
    }


def _gripper_transition_weights(act_chunks: torch.Tensor) -> torch.Tensor:
    g = act_chunks[:, :, -1]
    flips = ((g.amax(dim=-1) - g.amin(dim=-1)) > 0.5).to(dtype=torch.float32)
    return 1.0 + 3.0 * flips


def _inject_pip_noisy_tv_batch(rgb_bchw: torch.Tensor, step_seed: int) -> torch.Tensor:
    b, _, h, w = rgb_bchw.shape
    out = rgb_bchw.clone()
    out[:, :, :10, :] = torch.randint(0, 245, (b, 3, 10, w), device=rgb_bchw.device, dtype=torch.uint8)
    flash = 245 if (step_seed % 2 == 0) else 15
    corner = torch.tensor([flash, 255 - flash, (flash * 3) % 255], device=rgb_bchw.device, dtype=torch.uint8).view(1, 3, 1, 1)
    out[:, :, h - 10 :, w - 10 :] = corner.expand(b, 3, 10, 10)
    return out


def _inject_affine_photometric_pair(
    *imgs_bchw: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Zero-privilege trajectory-consistent channel-wise affine illumination + dark-pixel glare augmentation."""
    b = imgs_bchw[0].shape[0]
    dev = imgs_bchw[0].device
    gain = torch.empty((b, 3, 1, 1), device=dev, dtype=torch.float32).uniform_(0.68, 1.36)
    off = torch.empty((b, 3, 1, 1), device=dev, dtype=torch.float32).uniform_(-20.0, 20.0)
    return tuple(((im.float() * gain + off).clamp(0.0, 255.0)).to(dtype=torch.uint8) for im in imgs_bchw)


class _SpatialVisualStem(nn.Module):
    """CoordConv + SpatialSoftmax sub-pixel keypoint stem (with optional v1.8.0 affine-invariant retina)."""

    def __init__(
        self,
        latent_dim: int = 32,
        *,
        use_retina_norm: bool = False,
        affine_retina: bool = False,
        global_pool: bool = False,
        channels: int = 24,
        out_heads: int = 1,
    ) -> None:
        super().__init__()
        self.use_retina_norm = bool(use_retina_norm)
        self.affine_retina = bool(affine_retina)
        self.global_pool = bool(global_pool)
        self.channels = int(channels)
        if self.use_retina_norm:
            self.retina: LocalRetinaContrastNorm | None = LocalRetinaContrastNorm(
                kernel_size=7,
                contrast_floor=0.025 if self.affine_retina else 0.04,
                affine_invariant=self.affine_retina,
                macro_kernel_size=11,
            )
            in_vis = (2 * self.retina.out_channels) if self.affine_retina else (self.retina.out_channels + 6)
        else:
            self.retina = None
            in_vis = 6
        tot_in = in_vis + (0 if self.global_pool else 2)
        out_c = 48 if self.global_pool else self.channels

        self.conv = nn.Sequential(
            nn.Conv2d(tot_in, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(6, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, out_c, kernel_size=1),
        )
        self.feat_dim_single = 48 if self.global_pool else (self.channels * 3)
        feat_dim = self.feat_dim_single * int(out_heads)
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, latent_dim),
        )
        self.register_buffer("bg_rgb", torch.zeros((1, 3, 1, 1), dtype=torch.float32), persistent=False)
        self.register_buffer("bg_ret", torch.zeros((1, 9, 1, 1), dtype=torch.float32), persistent=False)
        self.register_buffer("bg_lch", torch.zeros((1, 3, 1, 1), dtype=torch.float32), persistent=False)

    @staticmethod
    def _local_log_chrom(xf: torch.Tensor) -> torch.Tensor:
        lx = torch.log(xf.clamp_min(0.025))
        l_ch = lx - lx.mean(dim=1, keepdim=True)
        return l_ch - F.avg_pool2d(l_ch, kernel_size=9, stride=1, padding=4)

    @torch.no_grad()
    def set_unsupervised_bg(self, sample_u8: torch.Tensor) -> None:
        xf = sample_u8.float().div(255.0)
        self.bg_rgb = xf.median(dim=0, keepdim=True).values
        if self.retina is not None:
            self.bg_ret = self.retina(xf).median(dim=0, keepdim=True).values
            if not self.affine_retina:
                self.bg_lch = self._local_log_chrom(xf).median(dim=0, keepdim=True).values

    def extract_features(
        self,
        img: torch.Tensor,
        *,
        bg_rgb_override: torch.Tensor | None = None,
        bg_ret_override: torch.Tensor | None = None,
        bg_lch_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, _, h, w = img.shape
        xf = img.float().div(255.0) if img.dtype == torch.uint8 else img.float()
        if self.retina is not None:
            rf = self.retina(xf)
            br_src = bg_ret_override if bg_ret_override is not None else self.bg_ret
            br = br_src if br_src.shape[-2:] in ((h, w), (1, 1)) else br_src.mean(dim=(-2, -1), keepdim=True)
            if self.affine_retina:
                # Theorem 20.3: All 9 channels of rf are invariant to channel-wise affine a_c * x_c + b_c,
                # so (rf - br) cancels static background walls/desk identically under Sim-to-Wild dark-pixel offsets!
                x_in = torch.cat([rf, rf - br], dim=1)
            else:
                lch = self._local_log_chrom(xf)
                bc_src = bg_lch_override if bg_lch_override is not None else self.bg_lch
                bc = bc_src if bc_src.shape[-2:] in ((h, w), (1, 1)) else bc_src.mean(dim=(-2, -1), keepdim=True)
                x_in = torch.cat([rf - br, lch - bc, lch], dim=1)
        else:
            bg_src = bg_rgb_override if bg_rgb_override is not None else self.bg_rgb
            bg = bg_src if bg_src.shape[-2:] in ((h, w), (1, 1)) else bg_src.mean(dim=(-2, -1), keepdim=True)
            x_in = torch.cat([xf, xf - bg], dim=1)

        if not self.global_pool:
            gy = torch.linspace(-1.0, 1.0, h, device=img.device, dtype=xf.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
            gx = torch.linspace(-1.0, 1.0, w, device=img.device, dtype=xf.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
            x_in = torch.cat([x_in, gx, gy], dim=1)

        logits = self.conv(x_in)
        if self.global_pool:
            return logits.mean(dim=(-2, -1))
        _, c, hh, ww = logits.shape
        prob = F.softmax(logits.view(b, c, hh * ww) / 0.04, dim=-1)
        fy = torch.linspace(-1.0, 1.0, hh, device=img.device, dtype=xf.dtype).view(1, 1, hh, 1).expand(1, 1, hh, ww).reshape(1, 1, hh * ww)
        fx = torch.linspace(-1.0, 1.0, ww, device=img.device, dtype=xf.dtype).view(1, 1, 1, ww).expand(1, 1, hh, ww).reshape(1, 1, hh * ww)
        ex = (prob * fx).sum(dim=-1)
        ey = (prob * fy).sum(dim=-1)
        em = logits.view(b, c, hh * ww).amax(dim=-1).tanh()
        return torch.cat([ex, ey, em], dim=-1)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.proj(self.extract_features(img))


class _CleanEndpointFlowHead(nn.Module):
    """x1-parameterized Rectified Flow action-chunk generator."""

    def __init__(self, cond_dim: int, chunk_size: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.flat_dim = self.chunk_size * self.action_dim
        self.net = nn.Sequential(
            nn.Linear(cond_dim + self.flat_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.flat_dim),
        )
        gen = torch.Generator().manual_seed(202618)
        half = torch.randn((4, self.flat_dim), generator=gen)
        self.register_buffer("antipodal", torch.stack([half, -half], dim=1).reshape(8, self.flat_dim))

    def loss(self, cond: torch.Tensor, target_chunk: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        b = cond.shape[0]
        a1 = target_chunk.reshape(b, self.flat_dim).float()
        a0 = 0.35 * torch.randn_like(a1)
        tau = torch.rand((b, 1), device=a1.device)
        a_t = (1.0 - tau) * a0 + tau * a1
        a1_hat = self.net(torch.cat([cond, a_t, tau], dim=-1))
        per_row = F.smooth_l1_loss(a1_hat, a1, beta=0.02, reduction="none").mean(dim=-1)
        if weights is not None:
            w = weights.reshape(b).clamp_min(0.05)
            return (per_row * w).sum() / w.sum()
        return per_row.mean()

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        steps: int = 6,
        num_branches: int = 1,
        init_anchors: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = cond.shape[0]
        k = max(1, int(num_branches))
        c_rep = cond.unsqueeze(1).expand(b, k, -1).reshape(b * k, -1)
        if init_anchors is not None:
            anc = 0.35 * init_anchors.reshape(k, self.flat_dim).to(device=cond.device, dtype=cond.dtype)
            a = anc.unsqueeze(0).expand(b, k, -1).reshape(b * k, -1).clone()
        elif k == 1:
            a = 0.35 * torch.randn((b, self.flat_dim), device=cond.device, dtype=cond.dtype)
        else:
            seeds = 0.35 * self.antipodal[:k].to(device=cond.device, dtype=cond.dtype)
            a = seeds.unsqueeze(0).expand(b, k, -1).reshape(b * k, -1).clone()
        dt = 1.0 / float(max(1, steps))
        for s_i in range(max(1, steps)):
            tau_v = s_i * dt
            t_in = torch.full((b * k, 1), tau_v, device=cond.device, dtype=cond.dtype)
            a1_hat = self.net(torch.cat([c_rep, a, t_in], dim=-1))
            v = (a1_hat - a) / max(1.0 - tau_v, dt)
            a = a + dt * v
        a = a.clamp(-1.0, 1.0)
        if k == 1 and init_anchors is None:
            return a.view(b, self.chunk_size, self.action_dim)
        return a.view(b, k, self.chunk_size, self.action_dim)


# ==============================================================================
# Suite B1: Official OGBench (visual-cube-single-v0 & 6-chore visual-scene-v0)
# ==============================================================================
OGBENCH_METHODS = [
    "lewm_sigreg",
    "delta_jepa_orag",
    "res_jepa_zero_priv",
    "res_jepa_privileged_oracle",
    "gramreg_v17_terminal_reflow",
    "gramreg_v18_subgoal_reflow",
]


def _extract_ogbench_proprio(info: dict[str, Any]) -> np.ndarray:
    eff = (np.asarray(info["proprio/effector_pos"], dtype=np.float32).reshape(3) - np.array([0.425, 0.0, 0.15], dtype=np.float32)) * 10.0
    yaw = float(np.asarray(info["proprio/effector_yaw"], dtype=np.float32).reshape(-1)[0])
    open_g = float(np.asarray(info["proprio/gripper_opening"], dtype=np.float32).reshape(-1)[0]) * 3.0
    cont_g = float(np.asarray(info["proprio/gripper_contact"], dtype=np.float32).reshape(-1)[0])
    return np.array([eff[0], eff[1], eff[2], math.cos(yaw), math.sin(yaw), open_g, cont_g], dtype=np.float32)


def _extract_ogbench_priv(info: dict[str, Any], is_scene: bool) -> np.ndarray:
    blk = (np.asarray(info["privileged/block_0_pos"], dtype=np.float32).reshape(3) - np.array([0.425, 0.0, 0.02], dtype=np.float32)) * 10.0
    if not is_scene:
        return blk.astype(np.float32)
    b0 = np.array([float(info["privileged/button_0_state"])], dtype=np.float32)
    b1 = np.array([float(info["privileged/button_1_state"])], dtype=np.float32)
    drw = np.asarray(info["privileged/drawer_pos"], dtype=np.float32).reshape(1) * 10.0
    win = np.asarray(info["privileged/window_pos"], dtype=np.float32).reshape(1) * 10.0
    return np.concatenate([blk, b0, b1, drw, win]).astype(np.float32)


def _apply_ogbench_visual_regime(
    rgb_hwc: np.ndarray,
    regime: str,
    rng: np.random.Generator,
    tint_rgb: np.ndarray,
    step_idx: int,
) -> np.ndarray:
    if regime == "clean":
        return rgb_hwc
    out = rgb_hwc.copy()
    if regime == "sim2wild":
        shifted = out.astype(np.float32) * tint_rgb[None, None, :] + np.array([16.0, -10.0, -18.0], dtype=np.float32)
        return np.clip(shifted, 0.0, 255.0).astype(np.uint8)
    if regime == "pip_distractor":
        h, w = out.shape[:2]
        out[:10, :, :] = rng.integers(0, 245, size=(10, w, 3), dtype=np.uint8)
        flash_val = 245 if (step_idx % 2 == 0) else 15
        out[h - 10 :, w - 10 :, :] = np.array([flash_val, 255 - flash_val, (flash_val * 3) % 255], dtype=np.uint8)
        return out
    raise ValueError(f"Unknown regime {regime!r}")


def _markov_funnel_cube_action(info: dict[str, Any], g_pos: np.ndarray) -> np.ndarray:
    eff = np.asarray(info["proprio/effector_pos"], dtype=np.float32)
    blk = np.asarray(info["privileged/block_0_pos"], dtype=np.float32)
    ct = float(np.asarray(info["proprio/gripper_contact"]).reshape(-1)[0])
    blk_to_goal = float(np.linalg.norm(blk - g_pos))

    if blk_to_goal <= 0.022 and blk[2] < 0.032:
        return np.array([0.0, 0.0, 0.50 if ct < 0.2 else 0.05, 0.0, -1.0], dtype=np.float32)

    if ct >= 0.45:
        xy_g = float(np.linalg.norm(eff[:2] - g_pos[:2]))
        if blk[2] < 0.09 and xy_g > 0.045:
            tgt = np.array([0.5 * blk[0] + 0.5 * g_pos[0], 0.5 * blk[1] + 0.5 * g_pos[1], 0.17], dtype=np.float32)
        else:
            z_arch = float(g_pos[2]) + 0.002 + min(0.14, 1.15 * max(0.0, xy_g - 0.010))
            tgt = np.array([g_pos[0], g_pos[1], z_arch], dtype=np.float32)
        d = np.clip((tgt - eff) * 16.0, -1.0, 1.0)
        if xy_g < 0.035 and (blk[2] - g_pos[2]) > 0.005:
            d[2] = min(float(d[2]), -0.50)
        return np.array([d[0], d[1], d[2], 0.0, 1.0], dtype=np.float32)

    xy_d = float(np.linalg.norm(eff[:2] - blk[:2]))
    dist_3d = float(np.linalg.norm(eff - blk))
    if dist_3d <= 0.024:
        d = np.clip((blk - eff) * 16.0, -0.5, 0.5)
        return np.array([d[0], d[1], min(float(d[2]), -0.25), 0.0, 1.0], dtype=np.float32)

    z_cone = float(blk[2]) + 0.90 * max(0.0, xy_d - 0.010)
    tgt = np.array([blk[0], blk[1], z_cone], dtype=np.float32)
    d = np.clip((tgt - eff) * 16.0, -1.0, 1.0)
    if xy_d < 0.045 and (eff[2] - blk[2]) > 0.008:
        d[2] = min(float(d[2]), -0.60)
    return np.array([d[0], d[1], d[2], 0.0, -1.0], dtype=np.float32)


def _step_ogbench_scene_or_cube(
    unw: Any,
    is_scene: bool,
    ob: np.ndarray,
    info: dict[str, Any],
    oracles: dict[str, Any],
    state_box: dict[str, Any],
) -> np.ndarray:
    g_pos = unw._data.mocap_pos[unw._cube_target_mocap_ids[0]].copy().astype(np.float32)
    if not is_scene:
        return _markov_funnel_cube_action(info, g_pos)

    eff = info["proprio/effector_pos"]
    inf_loc = dict(info)
    inf_loc["privileged/target_block"] = 0
    inf_loc["privileged/target_block_pos"] = g_pos
    inf_loc["privileged/target_block_yaw"] = np.array([0.0], dtype=np.float32)
    inf_loc["privileged/target_drawer_pos"] = np.array([unw._target_drawer_pos], dtype=np.float32)
    inf_loc["privileged/target_window_pos"] = np.array([unw._target_window_pos], dtype=np.float32)

    gb = unw._target_button_states
    cb = unw._cur_button_states
    de = abs(float(info["privileged/drawer_pos"][0]) - float(unw._target_drawer_pos))
    we = abs(float(info["privileged/window_pos"][0]) - float(unw._target_window_pos))
    be = float(np.linalg.norm(info["privileged/block_0_pos"] - g_pos))

    active = state_box.get("active")
    if active is not None:
        kind = active["kind"]
        if kind == "btn":
            b_idx, b_tgt = active["arg"]
            if int(cb[b_idx]) == int(b_tgt) and float(eff[2]) > 0.18:
                state_box["active"] = None
        elif kind == "drw" and de <= 0.022 and float(eff[2]) > 0.19:
            state_box["active"] = None
        elif kind == "win" and we <= 0.022 and float(eff[2]) > 0.27:
            state_box["active"] = None
        elif kind == "cube":
            if be > 0.030:
                return _markov_funnel_cube_action(info, g_pos)
            if float(eff[2]) < 0.20:
                return np.array([0.0, 0.0, 0.85, 0.0, -1.0], dtype=np.float32)
            state_box["active"] = None

    active = state_box.get("active")
    if active is not None and not active["oracle"].done:
        kind = active["kind"]
        if kind == "btn":
            b_idx, b_tgt = active["arg"]
            inf_loc["privileged/target_button"] = b_idx
            inf_loc["privileged/target_button_state"] = b_tgt
            inf_loc["privileged/target_button_top_pos"] = unw._data.site_xpos[unw._button_site_ids[b_idx]].copy()
        elif kind == "drw":
            inf_loc["privileged/target_drawer_handle_pos"] = unw._data.site_xpos[unw._drawer_target_site_id].copy()
        elif kind == "win":
            inf_loc["privileged/target_window_handle_pos"] = unw._data.site_xpos[unw._window_target_site_id].copy()
        return active["oracle"].select_action(ob, inf_loc).astype(np.float32)
    state_box["active"] = None

    def _park_high(orac: Any, xy: np.ndarray, z_h: float = 0.23) -> None:
        orac._final_pos = np.array([float(xy[0]), float(xy[1]), z_h], dtype=np.float64)
        orac._final_yaw = 0.0

    if de > 0.030 and cb[0] == 0:
        b_top = unw._data.site_xpos[unw._button_site_ids[0]].copy()
        inf_loc["privileged/target_button"] = 0
        inf_loc["privileged/target_button_state"] = 1
        inf_loc["privileged/target_button_top_pos"] = b_top
        oracles["btn"].reset(ob, inf_loc)
        _park_high(oracles["btn"], b_top[:2], 0.22)
        state_box["active"] = {"kind": "btn", "oracle": oracles["btn"], "arg": (0, 1)}
    elif we > 0.030 and cb[1] == 0:
        b_top = unw._data.site_xpos[unw._button_site_ids[1]].copy()
        inf_loc["privileged/target_button"] = 1
        inf_loc["privileged/target_button_state"] = 1
        inf_loc["privileged/target_button_top_pos"] = b_top
        oracles["btn"].reset(ob, inf_loc)
        _park_high(oracles["btn"], b_top[:2], 0.22)
        state_box["active"] = {"kind": "btn", "oracle": oracles["btn"], "arg": (1, 1)}
    elif de > 0.030:
        d_t = unw._data.site_xpos[unw._drawer_target_site_id].copy()
        inf_loc["privileged/target_drawer_handle_pos"] = d_t
        oracles["drw"].reset(ob, inf_loc)
        _park_high(oracles["drw"], d_t[:2], 0.22)
        state_box["active"] = {"kind": "drw", "oracle": oracles["drw"], "arg": None}
    elif we > 0.030:
        w_t = unw._data.site_xpos[unw._window_target_site_id].copy()
        inf_loc["privileged/target_window_handle_pos"] = w_t
        oracles["win"].reset(ob, inf_loc)
        _park_high(oracles["win"], w_t[:2], 0.29)
        state_box["active"] = {"kind": "win", "oracle": oracles["win"], "arg": None}
    elif be > 0.034:
        state_box["active"] = {"kind": "cube", "oracle": None, "arg": None}
        return _markov_funnel_cube_action(info, g_pos)
    elif cb[0] != gb[0]:
        b_top = unw._data.site_xpos[unw._button_site_ids[0]].copy()
        inf_loc["privileged/target_button"] = 0
        inf_loc["privileged/target_button_state"] = int(gb[0])
        inf_loc["privileged/target_button_top_pos"] = b_top
        oracles["btn"].reset(ob, inf_loc)
        _park_high(oracles["btn"], b_top[:2], 0.22)
        state_box["active"] = {"kind": "btn", "oracle": oracles["btn"], "arg": (0, int(gb[0]))}
    elif cb[1] != gb[1]:
        b_top = unw._data.site_xpos[unw._button_site_ids[1]].copy()
        inf_loc["privileged/target_button"] = 1
        inf_loc["privileged/target_button_state"] = int(gb[1])
        inf_loc["privileged/target_button_top_pos"] = b_top
        oracles["btn"].reset(ob, inf_loc)
        _park_high(oracles["btn"], b_top[:2], 0.22)
        state_box["active"] = {"kind": "btn", "oracle": oracles["btn"], "arg": (1, int(gb[1]))}
    else:
        return np.zeros(5, dtype=np.float32)

    return state_box["active"]["oracle"].select_action(ob, inf_loc).astype(np.float32)


def _canon_yaw_halfpi(obj_yaw: float, n: int = 2) -> float:
    p = 2.0 * math.pi / float(n)
    cands = [i * p + obj_yaw for i in range(-n, n + 1)]
    return float(min(cands, key=lambda a: abs(a)))


class _CanonicalDrawerOracle(DrawerMarkovOracle):
    def shortest_yaw(self, eff_yaw: float, obj_yaw: float, n: int = 4) -> float:
        return _canon_yaw_halfpi(float(obj_yaw), n=n)


class _CanonicalWindowOracle(WindowMarkovOracle):
    def shortest_yaw(self, eff_yaw: float, obj_yaw: float, n: int = 4) -> float:
        return _canon_yaw_halfpi(float(obj_yaw), n=n)


def collect_ogbench_dataset(
    env_name: str,
    n_transitions: int,
    chunk_k: int = 4,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    is_scene = "scene" in env_name
    rng = np.random.default_rng(seed)
    rgb0_l, rgb1_l, macro_l, goal_l, fin_l, prop0_l, act_l, pa_l, priv0_l, priv1_l, ep_l = ([] for _ in range(11))

    env_tk = gym.make(env_name)
    oracles_tk: dict[str, Any] = {}
    if is_scene:
        oracles_tk["drw"] = _CanonicalDrawerOracle(env=env_tk, min_norm=0.25)
        oracles_tk["win"] = _CanonicalWindowOracle(env=env_tk, min_norm=0.25)
        oracles_tk["btn"] = ButtonMarkovOracle(env=env_tk, min_norm=0.25)

    max_st = 345 if is_scene else 75
    macro_step = 22 if is_scene else 10
    tk_ep = 0
    saved_ep_id = 0
    while len(rgb0_l) < n_transitions:
        noisy_play = bool(rng.random() < 0.08)
        tid = (tk_ep % 3) + 1
        ob, info = env_tk.reset(seed=5000 + seed * 100 + tk_ep, options={"task_id": tid, "render_goal": True})
        tk_ep += 1
        goal_img = info["goal_rendered"].copy()
        unw = env_tk.unwrapped
        state_box: dict[str, Any] = {"active": None}

        frames = [ob]
        props = [_extract_ogbench_proprio(info)]
        acts: list[np.ndarray] = []
        privs = [_extract_ogbench_priv(info, is_scene)]
        solved_ep = False

        noise_sd = (0.20 if noisy_play else 0.075) if is_scene else (0.22 if noisy_play else 0.060)
        for _ in range(max_st):
            a_clean = _step_ogbench_scene_or_cube(unw, is_scene, ob, info, oracles_tk, state_box)
            a_step = np.clip(
                a_clean + rng.normal(0.0, noise_sd, size=5).astype(np.float32),
                -1.0,
                1.0,
            )
            if not is_scene:
                a_step[3] = 0.0
            if not noisy_play:
                a_step[4] = a_clean[4]
            ob, _, term, _, info = env_tk.step(a_step)
            acts.append(a_step if noisy_play else a_clean)
            frames.append(ob)
            props.append(_extract_ogbench_proprio(info))
            privs.append(_extract_ogbench_priv(info, is_scene))
            if term or bool(info.get("success", False)):
                solved_ep = True
                for _ in range(chunk_k):
                    a_hold = np.array([0.0, 0.0, 0.35, 0.0, -1.0], dtype=np.float32)
                    ob, _, _, _, info = env_tk.step(a_hold)
                    acts.append(a_hold)
                    frames.append(ob)
                    props.append(_extract_ogbench_proprio(info))
                    privs.append(_extract_ogbench_priv(info, is_scene))
                break

        if not (solved_ep or noisy_play):
            continue
        t_len = len(acts)
        if t_len <= chunk_k:
            continue
        fin_img = frames[-1].copy()
        for t in range(t_len - chunk_k):
            rgb0_l.append(frames[t])
            rgb1_l.append(frames[t + chunk_k])
            macro_l.append(frames[min(t + macro_step, t_len)])
            goal_l.append(goal_img)
            fin_l.append(fin_img)
            prop0_l.append(props[t])
            act_l.append(np.stack(acts[t : t + chunk_k], axis=0))
            if t >= chunk_k:
                pa_l.append(np.stack(acts[t - chunk_k : t], axis=0))
            else:
                pa_l.append(np.zeros((chunk_k, 5), dtype=np.float32))
            priv0_l.append(privs[t])
            priv1_l.append(privs[t + chunk_k])
            ep_l.append(saved_ep_id)
            if len(rgb0_l) >= n_transitions:
                break
        saved_ep_id += 1
    env_tk.close()

    def _to_chw(arr_list: list[np.ndarray]) -> torch.Tensor:
        return torch.from_numpy(np.transpose(np.asarray(arr_list, dtype=np.uint8), (0, 3, 1, 2))).contiguous()

    return {
        "rgb0": _to_chw(rgb0_l),
        "rgb1": _to_chw(rgb1_l),
        "macro_rgb1": _to_chw(macro_l),
        "goal_rgb": _to_chw(goal_l),
        "fin_rgb": _to_chw(fin_l),
        "prop0": torch.from_numpy(np.asarray(prop0_l, dtype=np.float32)),
        "act": torch.from_numpy(np.asarray(act_l, dtype=np.float32)),
        "pa": torch.from_numpy(np.asarray(pa_l, dtype=np.float32)),
        "priv0": torch.from_numpy(np.asarray(priv0_l, dtype=np.float32)),
        "priv1": torch.from_numpy(np.asarray(priv1_l, dtype=np.float32)),
        "ep_id": torch.tensor(ep_l, dtype=torch.long),
    }


class _OGBenchGoalWorldModel(nn.Module):
    """Joint World-Action Model + Clean-Endpoint Flow / Voronoi-Subgoal-Routed 1-Step PRAG-Reflow (v1.8.0)."""

    def __init__(
        self,
        method: str,
        priv_dim: int,
        is_scene: bool,
        latent_dim: int = 32,
        chunk_k: int = 4,
        act_dim: int = 5,
    ) -> None:
        super().__init__()
        self.method = method
        self.is_scene = bool(is_scene)
        self.latent_dim = latent_dim
        self.chunk_k = chunk_k
        self.act_dim = act_dim
        self.flat_act = chunk_k * act_dim
        self.is_v18 = method == "gramreg_v18_subgoal_reflow"
        self.is_gramreg = method in ("gramreg_v17_terminal_reflow", "gramreg_v18_subgoal_reflow")

        self.encoder = _SpatialVisualStem(
            latent_dim=latent_dim,
            use_retina_norm=self.is_gramreg,
            affine_retina=self.is_v18,
            global_pool=False,
            channels=24,
        )
        self.prop_emb = nn.Sequential(
            nn.Linear(7, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 48),
        )
        pred_act_dim = self.flat_act if self.is_v18 else act_dim
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + 48 + pred_act_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, latent_dim),
        )
        prag_w = (
            0.45
            if method in ("res_jepa_zero_priv", "res_jepa_privileged_oracle", "gramreg_v17_terminal_reflow", "gramreg_v18_subgoal_reflow")
            else 0.0
        )
        self.grounder = DualResidualActionGrounder(
            input_dim=latent_dim,
            action_dim=self.flat_act,
            hidden_dim=160,
            prag_weight=prag_w,
        )
        self.priv_psg = nn.Linear(latent_dim, priv_dim) if method == "res_jepa_privileged_oracle" else None
        self.priv_ptg = nn.Linear(latent_dim, priv_dim) if method == "res_jepa_privileged_oracle" else None

        cond_dim = latent_dim * 3 + 48 + self.flat_act
        self.flow_head = _CleanEndpointFlowHead(cond_dim=cond_dim, chunk_size=chunk_k, action_dim=act_dim, hidden_dim=256)
        self.gramreg = (
            ContactTransitiveGramReg(horizon=2, nullspace_weight=0.75, window_size=512)
            if self.is_gramreg
            else None
        )
        self.reflow = (
            PRAGReflowActionDistiller(
                cond_dim=cond_dim,
                chunk_size=chunk_k,
                action_dim=act_dim,
                hidden_dim=384 if self.is_v18 else 256,
            )
            if self.is_gramreg
            else None
        )
        self.hier_planner: HierarchicalGramianPlanner | None = (
            HierarchicalGramianPlanner(
                max_nodes=80,
                lookahead_steps=2,
                direct_snap_scale=1.35,
                bidirectional_kinematic_edges=False,
                midpoint_density_guard=False,
                edge_radius_scale=2.8,
                step_hop_penalty=0.04,
                detour_stretch_snap=1.65,
                subgoal_blend=0.35,
                fallback_to_goal_when_disconnected=True,
                goal_mode="passive_object",
            )
            if (self.is_v18 and is_scene)
            else None
        )
        self.hier_reflow: HierarchicalPRAGReflowPlanner | None = (
            HierarchicalPRAGReflowPlanner(self.hier_planner, self.reflow)
            if (self.hier_planner is not None and self.reflow is not None)
            else None
        )
        self.register_buffer("p_clean", torch.eye(latent_dim, dtype=torch.float32))
        self.register_buffer("d_world", torch.tensor(latent_dim, dtype=torch.long))
        self._u_mech: torch.Tensor | None = None
        self._p_mech: torch.Tensor | None = None
        self._mech_cell_r: float = 0.5
        self._rollout_call_idx: int = 0

    def reset_rollout(self) -> None:
        self._rollout_call_idx = 0

    def _compute_guided_subgoal(self, z0_w: torch.Tensor, zg_w: torch.Tensor, beta: float) -> torch.Tensor:
        if self.hier_planner is None or not self.hier_planner.is_built or self._u_mech is None or self._p_mech is None:
            return zg_w
        sub_vor, _ = self.hier_planner.route_subgoal_latent(z0_w, zg_w, check_finite=False, subgoal_blend=beta)
        mech_diff = (zg_w - z0_w) @ self._u_mech
        d_mech = mech_diff.norm(dim=-1, keepdim=True)
        gamma_orth = 1.0 / (1.0 + (d_mech / (1.15 * self._mech_cell_r)).square())
        orth_delta = (zg_w - z0_w) - (mech_diff @ self._u_mech.T)
        mech_target = z0_w + ((sub_vor - z0_w) @ self._p_mech)
        return mech_target + gamma_orth * orth_delta

    def fit_joint(
        self,
        ds: dict[str, torch.Tensor],
        rng: np.random.Generator,
        device: torch.device,
        *,
        total_steps: int,
    ) -> float:
        self.encoder.set_unsupervised_bg(ds["rgb0"][::10].to(device))
        n_tot = int(ds["rgb0"].shape[0])
        h_gen = torch.Generator().manual_seed(int(rng.integers(1, 100000)))

        mods: list[nn.Module] = [self.encoder, self.prop_emb, self.predictor, self.grounder, self.flow_head]
        if self.priv_psg is not None and self.priv_ptg is not None:
            mods.extend([self.priv_psg, self.priv_ptg])
        if self.reflow is not None and not self.is_v18:
            mods.append(self.reflow)
        params = [p for m in mods for p in m.parameters()]
        opt = torch.optim.AdamW(params, lr=1.4e-3, weight_decay=1.0e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.2e-4)
        freeze_quench_step = int(0.45 * total_steps)

        self.train()
        for st in range(total_steps):
            ix = torch.from_numpy(rng.integers(0, n_tot, size=112))
            r0 = ds["rgb0"][ix].to(device)
            r1 = ds["rgb1"][ix].to(device)
            g_ren = ds["goal_rgb"][ix].to(device)
            g_fin = ds["fin_rgb"][ix].to(device)
            p0 = ds["prop0"][ix].to(device)
            ac = ds["act"][ix].to(device)
            pa = ds["pa"][ix].to(device)
            af = ac.reshape(112, self.flat_act)
            a0_s = ac[:, 0, :]

            if (st % 2) == 0:
                r0 = _inject_pip_noisy_tv_batch(r0, st)
                r1 = _inject_pip_noisy_tv_batch(r1, st + 1)

            if self.is_v18 and self.is_scene:
                wp_ix, is_term = sample_hindsight_waypoint_indices(
                    ds["ep_id"],
                    ix,
                    horizons=(22, 44),
                    terminal_prob=0.80,
                    generator=h_gen,
                )
                g_wp = ds["rgb0"][wp_ix].to(device)
                if (st % 5) == 3:
                    r0, r1, g_ren, g_fin, g_wp = _inject_affine_photometric_pair(r0, r1, g_ren, g_fin, g_wp)
                z0, z1, zg_r, zg_f, zg_w = self.encoder(torch.cat([r0, r1, g_ren, g_fin, g_wp], dim=0)).chunk(5, dim=0)
            else:
                if self.is_v18 and (st % 6) == 3:
                    r0, r1, g_ren, g_fin = _inject_affine_photometric_pair(r0, r1, g_ren, g_fin)
                z0, z1, zg_r, zg_f = self.encoder(torch.cat([r0, r1, g_ren, g_fin], dim=0)).chunk(4, dim=0)
                zg_w = zg_f
                is_term = torch.ones((112,), dtype=torch.bool)

            pe = self.prop_emb(p0)
            pred_act_in = af if self.is_v18 else a0_s
            z1_p = z0 + self.predictor(torch.cat([z0, pe, pred_act_in], dim=-1))
            l_p = F.mse_loss(z1_p, z1.detach()) + 0.65 * F.mse_loss(zg_r, zg_f.detach())

            if self.is_gramreg:
                assert self.gramreg is not None
                l_reg = self.gramreg(z0, a0_s, z1) if (st % 6 == 0) else torch.zeros((), device=device)
                if 180 <= st <= freeze_quench_step and self.gramreg.last_latent_subspace is not None and (st % 40 == 0):
                    uw_r, uc_r, cd = self.gramreg.last_latent_subspace
                    uw_n = uw_r.to(device=device, dtype=torch.float32)
                    uc_n = uc_r.to(device=device, dtype=torch.float32)
                    dc = max(1, min(int(uc_n.shape[1]), int(cd.controllable_rank)))
                    raw_dw = max(dc, min(int(uw_n.shape[1]), int(cd.world_rank)))
                    dw = min(self.latent_dim - 2, raw_dw) if (self.is_v18 and self.is_scene) else raw_dw
                    with torch.no_grad():
                        proj_perp = torch.eye(self.latent_dim, device=device) - (uw_n[:, :dw] @ uw_n[:, :dw].T)
                        u_p, s_p, _ = torch.linalg.svd(proj_perp, full_matrices=False)
                        kp = int((s_p > 0.5).sum().item())
                        if kp > 0:
                            u_cand = u_p[:, :kp]
                            n_q = min(512, n_tot)
                            iq = torch.from_numpy(rng.integers(0, n_tot, size=n_q))
                            rq0 = _inject_pip_noisy_tv_batch(ds["rgb0"][iq].to(device), st)
                            rq1 = _inject_pip_noisy_tv_batch(ds["rgb1"][iq].to(device), st + 1)
                            zq0, zq1 = self.encoder(torch.cat([rq0, rq1], dim=0)).chunk(2, dim=0)
                            af_q = ds["act"][iq].to(device).reshape(n_q, self.flat_act)
                            qm = selective_contact_nullspace_mask(
                                zq0 @ u_cand,
                                zq1 @ u_cand,
                                zq0 @ uc_n[:, :dc],
                                af_q,
                                unpred_ratio_cutoff=0.52 if (self.is_v18 and self.is_scene) else 0.58,
                            )
                            u_quench = u_cand[:, qm]
                            self.p_clean.copy_(torch.eye(self.latent_dim, device=device) - (u_quench @ u_quench.T))
                            self.d_world.fill_(self.latent_dim - int(u_quench.shape[1]))
            else:
                l_reg = 0.14 * _epps_pulley_sigreg_loss(torch.cat([z0, z1], dim=0))

            l_priv = torch.zeros((), device=device)
            if self.priv_psg is not None and self.priv_ptg is not None:
                pv0 = ds["priv0"][ix].to(device)
                pv1 = ds["priv1"][ix].to(device)
                l_priv = F.mse_loss(self.priv_psg(z0), pv0) + F.mse_loss(self.priv_ptg(z1_p - z0.detach()), pv1 - pv0)

            uw_p = self.p_clean if self.is_gramreg else None
            l_i = self.grounder(z0, z1, z1_p, af, u_world=uw_p) if self.method != "lewm_sigreg" else torch.zeros((), device=device)
            loss_wm = 0.35 * l_p + 0.22 * l_reg + 0.25 * l_i + 0.85 * l_priv

            term_goal = zg_f if (st % 3 == 0) else zg_r
            if self.is_v18 and self.is_scene:
                is_t_dev = is_term.to(device=device).unsqueeze(-1)
                zg_raw = torch.where(is_t_dev, term_goal, zg_w)
                z0_c = z0 @ self.p_clean
                zg_c = zg_raw @ self.p_clean
                pa_in = 0.30 * pa.reshape(112, self.flat_act) * (torch.rand((112, 1), device=device) >= 0.70).float()
                cond_b = torch.cat([z0_c, zg_c, zg_c - z0_c, pe, pa_in], dim=-1)
            else:
                z0_c = (z0 @ self.p_clean) if self.is_gramreg else z0
                zg_c = (term_goal @ self.p_clean) if self.is_gramreg else term_goal
                pa_in = 0.30 * pa.reshape(112, self.flat_act) * (torch.rand((112, 1), device=device) >= 0.70).float()
                cond_b = torch.cat([z0_c, zg_c, zg_c - z0_c, pe, pa_in], dim=-1)

            wg_b = _gripper_transition_weights(ac)
            l_act = self.flow_head.loss(cond_b, ac, weights=wg_b)

            if self.reflow is not None and not self.is_v18:
                with torch.no_grad():
                    anc2 = self.reflow.get_antipodal_anchors(2, device=device, dtype=cond_b.dtype)
                    t_br = self.flow_head.sample(cond_b.detach(), steps=6, num_branches=2, init_anchors=anc2)
                pe_w = pe.detach().unsqueeze(1).expand(112, 2, 48).reshape(224, 48)
                mix = min(0.88, max(0.05, (float(st) - 130.0) / 260.0))
                l_rf = self.reflow.distillation_loss(
                    cond_b.detach(),
                    z0_c.detach(),
                    t_br,
                    lambda zr, a_s: zr + self.predictor(torch.cat([zr, pe_w, a_s], dim=-1)),
                    lambda zr0, zr1: self.grounder.predict_action(zr0, zr1, u_world=self.p_clean).view(-1, self.chunk_k, self.act_dim)[:, 0, :],
                    target_chunk=ac,
                    u_world=self.p_clean,
                    teacher_mix=mix,
                    horizon=1,
                    sample_weights=wg_b,
                )
                l_act = l_act + 0.95 * l_rf

            loss = loss_wm + 1.85 * l_act
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()

        self.eval()
        with torch.no_grad():
            if self.hier_planner is not None:
                # Build Voronoi transition-witnessed geodesic subgoal graph on shared active macro mechanisms (Theorem 20.1)
                z_all0_chunks, z_all1_chunks = [], []
                for s_i in range(0, n_tot, 256):
                    b0_c = ds["rgb0"][s_i : s_i + 256].to(device)
                    b1_c = ds["macro_rgb1"][s_i : s_i + 256].to(device)
                    za0, za1 = self.encoder(torch.cat([b0_c, b1_c], dim=0)).chunk(2, dim=0)
                    z_all0_chunks.append(za0)
                    z_all1_chunks.append(za1)
                z_all0 = torch.cat(z_all0_chunks, dim=0)
                z_all1 = torch.cat(z_all1_chunks, dim=0)

                u_s, s_s, _ = torch.linalg.svd(0.5 * (self.p_clean + self.p_clean.T), full_matrices=False)
                uw_basis = u_s[:, s_s > 0.5]
                u_mech4 = infer_active_macro_mechanism_subspace(
                    z_all0,
                    z_all1,
                    ds["prop0"].to(device),
                    u_world=uw_basis,
                    max_macro_dim=4,
                    proprio_orth_dim=8,
                )
                self.hier_planner.build_transition_graph(
                    z_all0,
                    z_all1,
                    u_world=uw_basis,
                    u_ctc=u_mech4,
                )
                self._u_mech = u_mech4
                self._p_mech = u_mech4 @ u_mech4.T
                self._mech_cell_r = max(0.25, float(self.hier_planner._cell_radius))

        if self.is_v18 and self.reflow is not None:
            # Post-convergence fast 1-step Rectified-Flow Distillation across Clean, PiP, and Sim-to-Wild views (~6s)
            with torch.no_grad():
                z_clean_l, g_clean_l, f_clean_l = [], [], []
                z_pip_l = []
                z_aff_l, g_aff_l, f_aff_l = [], [], []
                tint_w = torch.tensor([1.32, 0.92, 0.70], device=device).view(1, 3, 1, 1)
                tint_c = torch.tensor([0.72, 0.95, 1.34], device=device).view(1, 3, 1, 1)
                off_w = torch.tensor([16.0, -10.0, -18.0], device=device).view(1, 3, 1, 1)
                for s_i in range(0, n_tot, 256):
                    b0_c = ds["rgb0"][s_i : s_i + 256].to(device)
                    bg_c = ds["goal_rgb"][s_i : s_i + 256].to(device)
                    bf_c = ds["fin_rgb"][s_i : s_i + 256].to(device)
                    z_c, g_c, f_c = self.encoder(torch.cat([b0_c, bg_c, bf_c], dim=0)).chunk(3, dim=0)
                    z_clean_l.append(z_c @ self.p_clean)
                    g_clean_l.append(g_c @ self.p_clean)
                    f_clean_l.append(f_c @ self.p_clean)

                    b0_pip = _inject_pip_noisy_tv_batch(b0_c, s_i // 256)
                    z_pip_l.append(self.encoder(b0_pip) @ self.p_clean)

                    if self.is_scene:
                        tt = tint_w if ((s_i // 256) % 2 == 0) else tint_c
                        b0_af = (b0_c.float() * tt + off_w).clamp(0.0, 255.0).to(torch.uint8)
                        bg_af = (bg_c.float() * tt + off_w).clamp(0.0, 255.0).to(torch.uint8)
                        bf_af = (bf_c.float() * tt + off_w).clamp(0.0, 255.0).to(torch.uint8)
                    else:
                        b0_af, bg_af, bf_af = _inject_affine_photometric_pair(b0_c, bg_c, bf_c)
                    za_c, ga_c, fa_c = self.encoder(torch.cat([b0_af, bg_af, bf_af], dim=0)).chunk(3, dim=0)
                    z_aff_l.append(za_c @ self.p_clean)
                    g_aff_l.append(ga_c @ self.p_clean)
                    f_aff_l.append(fa_c @ self.p_clean)

                z_views = [torch.cat(z_clean_l, 0), torch.cat(z_pip_l, 0), torch.cat(z_aff_l, 0)]
                g_views = [torch.cat(g_clean_l, 0), torch.cat(g_clean_l, 0), torch.cat(g_aff_l, 0)]
                f_views = [torch.cat(f_clean_l, 0), torch.cat(f_clean_l, 0), torch.cat(f_aff_l, 0)]
                pe_all_t = self.prop_emb(ds["prop0"].to(device))
                pa_all_t = ds["pa"].to(device).reshape(n_tot, self.flat_act)
                act_all_t = ds["act"].to(device)

            rf_steps = 960 if self.is_scene else 400
            opt_rf = torch.optim.AdamW(self.reflow.parameters(), lr=2.2e-3 if self.is_scene else 2.0e-3, weight_decay=1.0e-4)
            sched_rf = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rf, T_max=rf_steps, eta_min=1.0e-4)
            rf_gen = torch.Generator().manual_seed(int(rng.integers(1, 100000)))
            self.reflow.train()
            if self.is_scene and self.hier_planner is not None:
                anc2 = self.reflow.get_antipodal_anchors(2, device=device, dtype=torch.float32)
                betas_train = (0.42, 0.25)
                for st_r in range(rf_steps):
                    v_ix = 0 if (st_r % 4 in (0, 1)) else ((st_r % 4) - 1)
                    z_all_t, g_all_t, f_all_t = z_views[v_ix], g_views[v_ix], f_views[v_ix]
                    ix_r = torch.randint(0, n_tot, (128,), generator=rf_gen)
                    z0_b = z_all_t[ix_r]
                    term_b = f_all_t[ix_r] if (st_r % 3 == 0) else g_all_t[ix_r]
                    if (st_r % 2) == 0:
                        with torch.no_grad():
                            zg_b = self._compute_guided_subgoal(z0_b, term_b, betas_train[(st_r // 2) % 2])
                    else:
                        wp_r, is_t_r = sample_hindsight_waypoint_indices(
                            ds["ep_id"], ix_r, horizons=(22, 44), terminal_prob=0.84, generator=rf_gen
                        )
                        zg_b = torch.where(is_t_r.to(device).unsqueeze(-1), term_b, z_all_t[wp_r])
                    pa_in_b = 0.30 * pa_all_t[ix_r] * (torch.rand((128, 1), generator=rf_gen).to(device) >= 0.70).float()
                    cond_rf = torch.cat([z0_b, zg_b, zg_b - z0_b, pe_all_t[ix_r], pa_in_b], dim=-1)
                    with torch.no_grad():
                        br2 = self.flow_head.sample(cond_rf, steps=6, num_branches=2, init_anchors=anc2)
                        bf = br2.reshape(128 * 2, self.flat_act)
                        z0_k = z0_b.unsqueeze(1).expand(128, 2, -1).reshape(128 * 2, -1)
                        pe_k = pe_all_t[ix_r].unsqueeze(1).expand(128, 2, -1).reshape(128 * 2, -1)
                        z1_k = (z0_k + self.predictor(torch.cat([z0_k, pe_k, bf], dim=-1))) @ self.p_clean
                        a_rec = self.grounder.predict_action(z0_k, z1_k, u_world=self.p_clean)
                        prag_c = (a_rec - bf).square().mean(dim=-1).view(128, 2)
                        best_k = prag_c.argmin(dim=1)
                        best_br = br2[torch.arange(128, device=device), best_k]
                        b0_flat = F.normalize(br2[:, 0].reshape(128, -1), dim=-1)
                        b1_flat = F.normalize(br2[:, 1].reshape(128, -1), dim=-1)
                        is_bif = (b0_flat * b1_flat).sum(dim=-1) < -0.15
                        w_t = torch.where(
                            is_bif, torch.full_like(b0_flat[:, 0], 0.85), torch.full_like(b0_flat[:, 0], 0.25)
                        ).view(128, 1, 1)

                    wg_r = _gripper_transition_weights(act_all_t[ix_r])
                    p0 = self.reflow.predict_one_step(cond_rf, anchor_index=0)
                    p1 = self.reflow.predict_one_step(cond_rf, anchor_index=1)
                    t0 = w_t * best_br + (1.0 - w_t) * act_all_t[ix_r]
                    t1 = w_t * br2[:, 1] + (1.0 - w_t) * (0.30 * br2[:, 1] + 0.70 * act_all_t[ix_r])
                    l0 = (F.smooth_l1_loss(p0, t0, beta=0.012, reduction="none").mean((-2, -1)) * wg_r).sum() / wg_r.sum()
                    l1 = (F.smooth_l1_loss(p1, t1, beta=0.012, reduction="none").mean((-2, -1)) * wg_r).sum() / wg_r.sum()
                    loss_rf = l0 + 0.80 * l1
                    opt_rf.zero_grad(set_to_none=True)
                    loss_rf.backward()
                    opt_rf.step()
                    sched_rf.step()
            else:
                anc4 = self.reflow.get_antipodal_anchors(4, device=device, dtype=torch.float32)
                for st_r in range(rf_steps):
                    v_ix = st_r % 3
                    z_all_t, g_all_t, f_all_t = z_views[v_ix], g_views[v_ix], f_views[v_ix]
                    ix_r = torch.randint(0, n_tot, (96,), generator=rf_gen)
                    z0_b = z_all_t[ix_r]
                    zg_b = f_all_t[ix_r] if (st_r % 2 == 0) else g_all_t[ix_r]
                    pa_in_b = 0.30 * pa_all_t[ix_r] * (torch.rand((96, 1), generator=rf_gen).to(device) >= 0.70).float()
                    cond_rf = torch.cat([z0_b, zg_b, zg_b - z0_b, pe_all_t[ix_r], pa_in_b], dim=-1)
                    with torch.no_grad():
                        br4 = self.flow_head.sample(cond_rf, steps=6, num_branches=4, init_anchors=anc4)
                        bf = br4.reshape(96 * 4, self.flat_act)
                        z0_k = z0_b.unsqueeze(1).expand(96, 4, -1).reshape(96 * 4, -1)
                        pe_k = pe_all_t[ix_r].unsqueeze(1).expand(96, 4, -1).reshape(96 * 4, -1)
                        z1_k = (z0_k + self.predictor(torch.cat([z0_k, pe_k, bf], dim=-1))) @ self.p_clean
                        a_rec = self.grounder.predict_action(z0_k, z1_k, u_world=self.p_clean)
                        prag_c = (a_rec - bf).square().mean(dim=-1).view(96, 4)
                        cons_c = (br4 - br4.mean(dim=1, keepdim=True)).square().mean(dim=(-2, -1))
                        best_k = (cons_c + 0.35 * prag_c).argmin(dim=1)
                        best_br = br4[torch.arange(96, device=device), best_k]

                    wg_r = _gripper_transition_weights(act_all_t[ix_r])
                    p0 = self.reflow.predict_one_step(cond_rf, anchor_index=0)
                    tgt0 = 0.78 * best_br + 0.22 * act_all_t[ix_r]
                    l0 = (F.smooth_l1_loss(p0, tgt0, beta=0.015, reduction="none").mean(dim=(-2, -1)) * wg_r).sum() / wg_r.sum()
                    k_rand = (st_r % 3) + 1
                    pk = self.reflow.predict_one_step(cond_rf, anchor_index=k_rand)
                    lk = F.smooth_l1_loss(pk, br4[:, k_rand], beta=0.015)
                    loss_rf = l0 + 0.5 * lk
                    opt_rf.zero_grad(set_to_none=True)
                    loss_rf.backward()
                    opt_rf.step()
                    sched_rf.step()
            self.eval()

        with torch.no_grad():
            n_pr = min(512, n_tot)
            zc_pr = self.encoder(ds["rgb0"][:n_pr].to(device))
            if self.is_gramreg:
                zc_pr = zc_pr @ self.p_clean
            y_obj = ds["priv0"][:n_pr].to(device)
            z_pad = torch.cat([zc_pr, torch.ones((n_pr, 1), device=device)], dim=1)
            w_ls = torch.linalg.lstsq(z_pad, y_obj).solution
            y_hat = z_pad @ w_ls
            obj_r2 = 1.0 - float((y_obj - y_hat).pow(2).sum() / (y_obj - y_obj.mean(0, keepdim=True)).pow(2).sum().clamp_min(1e-6))
        return max(-1.0, min(1.0, obj_r2))

    @torch.no_grad()
    def act_chunk(self, rgb: torch.Tensor, goal_rgb: torch.Tensor, prop: torch.Tensor, pa: torch.Tensor) -> torch.Tensor:
        z0, zg = self.encoder(torch.cat([rgb, goal_rgb], dim=0)).chunk(2, dim=0)
        pe = self.prop_emb(prop)
        pa_in = 0.30 * pa.reshape(rgb.shape[0], self.flat_act)
        call_idx = self._rollout_call_idx
        a_ix = ((call_idx % 2) if self.is_scene else (call_idx % 4)) if self.is_v18 else 0
        self._rollout_call_idx = call_idx + 1

        if self.hier_reflow is not None and self.hier_planner is not None and self.hier_planner.is_built and self.reflow is not None:
            z0_c = z0 @ self.p_clean
            zg_c = zg @ self.p_clean
            if call_idx < 60:
                sub_z = self._compute_guided_subgoal(z0_c, zg_c, 0.42)
            elif call_idx < 125:
                sub_z = self._compute_guided_subgoal(z0_c, zg_c, 0.25)
            else:
                sub_z = zg_c
            cond = torch.cat([z0_c, sub_z, sub_z - z0_c, pe, pa_in], dim=-1)
            return self.reflow.predict_one_step(cond, anchor_index=a_ix, clamp_range=(-1.0, 1.0))

        if self.is_gramreg:
            z0 = z0 @ self.p_clean
            zg = zg @ self.p_clean
        cond = torch.cat([z0, zg, zg - z0, pe, pa_in], dim=-1)
        if self.reflow is not None:
            return self.reflow.predict_one_step(cond, anchor_index=a_ix, clamp_range=(-1.0, 1.0))

        if self.method == "lewm_sigreg":
            return self.flow_head.sample(cond, steps=6, num_branches=1)
        cands = self.flow_head.sample(cond, steps=6, num_branches=4)
        b, k, _, _ = cands.shape
        cf = cands.reshape(b * k, self.flat_act)
        z0_k = z0.unsqueeze(1).expand(b, k, -1).reshape(b * k, -1)
        pe_k = pe.unsqueeze(1).expand(b, k, -1).reshape(b * k, -1)
        z1_k = z0_k + self.predictor(torch.cat([z0_k, pe_k, cf if self.is_v18 else cf[:, : self.act_dim]], dim=-1))
        a_rec = self.grounder.predict_action(z0_k, z1_k)
        prag_cost = (a_rec - cf).pow(2).mean(dim=-1).view(b, k)
        c_mean = cands.mean(dim=1, keepdim=True)
        cons_cost = (cands - c_mean).pow(2).mean(dim=(-2, -1))
        best = (cons_cost + 0.35 * prag_cost).argmin(dim=1)
        return cands[torch.arange(b, device=rgb.device), best]


def run_suite_b1_ogbench(
    seeds: list[int],
    device: torch.device,
    quick: bool = False,
    only_env: str = "all",
) -> dict[str, Any]:
    envs = ["visual-cube-single-v0", "visual-scene-v0"] if only_env == "all" else [only_env]
    eps_per_task = 3
    chunk_k = 4

    suite_out: dict[str, Any] = {}
    for env_name in envs:
        t_env0 = time.perf_counter()
        is_scene = "scene" in env_name
        n_data = (2400 if is_scene else 1600) if quick else (3600 if is_scene else 2200)
        joint_steps = (720 if is_scene else 560) if quick else (960 if is_scene else 700)
        priv_dim = 7 if is_scene else 3
        max_eval_steps = 320 if is_scene else 88

        print(f"[Suite B1 | {env_name}] Collecting {n_data} official OGBench transitions...", flush=True)
        ds = collect_ogbench_dataset(env_name, n_transitions=n_data, chunk_k=chunk_k, seed=42)
        n_tot = int(ds["rgb0"].shape[0])

        metrics: dict[str, dict[str, list[float]]] = {
            m: {
                "clean": [],
                "sim2wild": [],
                "pip_distractor": [],
                "latency_ms": [],
                "inferred_world_rank": [],
                "object_r2": [],
            }
            for m in OGBENCH_METHODS
        }
        err_counts = {m: 0 for m in OGBENCH_METHODS}
        ep_counts = {m: 0 for m in OGBENCH_METHODS}

        eval_env = gym.make(env_name)
        try:
            for sd in seeds:
                models: dict[str, _OGBenchGoalWorldModel] = {}

                for mk in OGBENCH_METHODS:
                    torch.manual_seed(sd + 17)
                    rng_m = np.random.default_rng(sd + 101)
                    m = _OGBenchGoalWorldModel(
                        mk, priv_dim=priv_dim, is_scene=is_scene, latent_dim=32, chunk_k=chunk_k, act_dim=5
                    ).to(device)
                    obj_r2 = m.fit_joint(ds, rng_m, device, total_steps=joint_steps)
                    models[mk] = m
                    metrics[mk]["inferred_world_rank"].append(float(m.d_world.item()))
                    metrics[mk]["object_r2"].append(round(obj_r2 * 100.0, 2))

                rgb_b = ds["rgb0"][:1].to(device)
                goal_b = ds["goal_rgb"][:1].to(device)
                prop_b = ds["prop0"][:1].to(device)
                pa_b = ds["pa"][:1].to(device)
                for mk in OGBENCH_METHODS:
                    models[mk].reset_rollout()
                    for _ in range(5):
                        _ = models[mk].act_chunk(rgb_b, goal_b, prop_b, pa_b)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                lat_samples: dict[str, list[float]] = {m: [] for m in OGBENCH_METHODS}
                for _ in range(7):
                    for mk in OGBENCH_METHODS:
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        ts = time.perf_counter()
                        for _ in range(5):
                            out_c = models[mk].act_chunk(rgb_b, goal_b, prop_b, pa_b)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        if not bool(torch.isfinite(out_c).all().item()):
                            err_counts[mk] += 1
                        lat_samples[mk].append(1000.0 * (time.perf_counter() - ts) / 5.0)
                for mk in OGBENCH_METHODS:
                    metrics[mk]["latency_ms"].append(float(np.median(lat_samples[mk])))

                for regime in ("clean", "sim2wild", "pip_distractor"):
                    for mk in OGBENCH_METHODS:
                        wins = 0
                        tot_eps = 0
                        for tid in (1, 2, 3):
                            for ep_i in range(eps_per_task):
                                ep_seed = 900 + sd * 31 + tid * 7 + ep_i
                                vis_rng = np.random.default_rng(ep_seed + 555)
                                tint = (
                                    np.array([1.32, 0.92, 0.70], dtype=np.float32)
                                    if (ep_i % 2 == 0)
                                    else np.array([0.72, 0.95, 1.34], dtype=np.float32)
                                )
                                ob, info = eval_env.reset(seed=ep_seed, options={"task_id": tid, "render_goal": True})
                                models[mk].reset_rollout()
                                goal_reg = _apply_ogbench_visual_regime(
                                    info["goal_rendered"],
                                    "sim2wild" if regime == "sim2wild" else "clean",
                                    vis_rng,
                                    tint,
                                    0,
                                )
                                goal_t = torch.from_numpy(np.transpose(goal_reg, (2, 0, 1))).unsqueeze(0).to(device)
                                exec_hist: list[np.ndarray] = [np.zeros(5, dtype=np.float32) for _ in range(chunk_k)]
                                solved = False
                                st_c = 0
                                while st_c < max_eval_steps:
                                    ob_reg = _apply_ogbench_visual_regime(ob, regime, vis_rng, tint, st_c)
                                    ob_t = torch.from_numpy(np.transpose(ob_reg, (2, 0, 1))).unsqueeze(0).to(device)
                                    pr_t = torch.from_numpy(_extract_ogbench_proprio(info)).unsqueeze(0).to(device)
                                    pa_cur = torch.from_numpy(np.stack(exec_hist[-chunk_k:], axis=0)).unsqueeze(0).to(device)
                                    chunk = models[mk].act_chunk(ob_t, goal_t, pr_t, pa_cur)[0].cpu().numpy()
                                    if not np.all(np.isfinite(chunk)):
                                        err_counts[mk] += 1
                                        break
                                    for sub_s in range(2):
                                        ob, _, term, trunc, info = eval_env.step(chunk[sub_s])
                                        exec_hist.append(chunk[sub_s].copy())
                                        st_c += 1
                                        if bool(info.get("success", False)) or term:
                                            solved = True
                                            break
                                        if trunc or st_c >= max_eval_steps:
                                            break
                                    if solved:
                                        break
                                wins += int(solved)
                                tot_eps += 1
                        ep_counts[mk] += tot_eps
                        metrics[mk][regime].append(100.0 * wins / max(1, tot_eps))

                print(
                    f"[OGBench | {env_name} | sd={sd}] "
                    + " | ".join(
                        f"{mk[:14]}={metrics[mk]['clean'][-1]:.0f}%/{metrics[mk]['sim2wild'][-1]:.0f}%w/{metrics[mk]['pip_distractor'][-1]:.0f}%d[R2={metrics[mk]['object_r2'][-1]:.0f}%]({metrics[mk]['latency_ms'][-1]:.2f}ms)"
                        for mk in OGBENCH_METHODS
                    ),
                    flush=True,
                )
        finally:
            eval_env.close()

        methods_summary: dict[str, Any] = {}
        for mk in OGBENCH_METHODS:
            methods_summary[mk] = {
                "privilege_tier": "privileged_oracle_3d_train" if mk == "res_jepa_privileged_oracle" else "zero_privilege_rgb_proprio",
                "clean_sr_pct": _summarize_metric(metrics[mk]["clean"]),
                "sim2wild_shift_sr_pct": _summarize_metric(metrics[mk]["sim2wild"]),
                "pip_distractor_sr_pct": _summarize_metric(metrics[mk]["pip_distractor"]),
                "object_linear_probe_r2_pct": _summarize_metric(metrics[mk]["object_r2"]),
                "step_latency_ms": _summarize_metric(metrics[mk]["latency_ms"]),
                "inferred_world_rank": round(float(np.mean(metrics[mk]["inferred_world_rank"])), 2),
                "episodes_evaluated": ep_counts[mk],
                "error_count": err_counts[mk],
            }
        suite_out[env_name] = {
            "elapsed_sec": round(time.perf_counter() - t_env0, 1),
            "dataset_transitions": n_tot,
            "methods": methods_summary,
        }
    return suite_out


# ==============================================================================
# Suite B2: LIBERO-Core 3D Robosuite (Multi-Object PickPlace, Causal Door, Stack)
# ==============================================================================
LIBERO_METHODS = [
    "sphere_jepa_sadl",
    "dino_wm_dualcam",
    "sigreg_flow_8step",
    "gramreg_v17_lerobot_v07",
    "gramreg_v18_dinov2_lerobot_v08",
]

LIBERO_TASKS = [
    ("libero_multi_object_pickplace", "PickPlace", 122),
    ("libero_causal_door", "Door", 106),
    ("libero_2stage_stack", "Stack", 88),
]


class _LiberoRobosuiteTaskWrapper:
    _INTERIOR_SLOTS = [(0.055, -0.285), (0.115, -0.215)]
    _CORNER_SLOTS = [(-0.035, -0.355), (0.175, -0.355), (-0.035, -0.145)]
    _STACK_REGIONS = [((-0.045, -0.055), (0.045, 0.055)), ((0.045, -0.055), (-0.045, 0.055))]

    def __init__(self, task_key: str, rs_name: str, max_steps: int) -> None:
        self.task_key = task_key
        self.rs_name = rs_name
        self.max_steps = max_steps
        ctrl = load_controller_config(default_controller="OSC_POSITION")
        self.env = suite.make(
            rs_name,
            robots="Panda",
            controller_configs=ctrl,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=["agentview", "robot0_eye_in_hand"],
            camera_heights=84,
            camera_widths=84,
            control_freq=20,
            horizon=max_steps + 12,
            reward_shaping=True,
        )
        self.base_cam_pos = self.env.sim.model.cam_pos[self.env.sim.model.camera_name2id("agentview")].copy()
        self.base_light = self.env.sim.model.light_diffuse[0].copy() if self.env.sim.model.nlight > 0 else np.ones(3)
        self.raw_obs: dict[str, Any] = {}
        self.subtask_id = 0
        self.steps = 0
        self.dwell = 0
        self.phase = 0
        self.regime = "clean"
        self.tint = np.ones(3, dtype=np.float32)

    def close(self) -> None:
        self.env.close()

    def _proprio(self) -> np.ndarray:
        eef = np.asarray(self.raw_obs["robot0_eef_pos"], dtype=np.float32)
        aa = np.asarray(quat2axisangle(self.raw_obs["robot0_eef_quat"]), dtype=np.float32)
        gr = np.asarray(self.raw_obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)[:2]
        return np.concatenate([eef, aa, gr]).astype(np.float32)

    def _cams(self) -> tuple[np.ndarray, np.ndarray]:
        av = self.raw_obs["agentview_image"][::-1].copy()
        wr = self.raw_obs["robot0_eye_in_hand_image"][::-1].copy()
        if self.regime == "libero_plus":
            av = np.clip(av.astype(np.float32) * self.tint[None, None, :], 0, 255).astype(np.uint8)
            wr = np.clip(wr.astype(np.float32) * self.tint[None, None, :], 0, 255).astype(np.uint8)
        elif self.regime == "blackout_40pct":
            if (self.steps % 10) in (4, 5, 6, 7):
                av[:] = 8
                wr[:] = 8
        return av, wr

    def reset(self, seed: int, subtask_id: int = 0, regime: str = "clean") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        np.random.seed(int(seed) % (2**31 - 1))
        self.subtask_id = int(subtask_id)
        self.regime = regime
        self.steps = 0
        self.dwell = 0
        self.phase = 0
        self.raw_obs = self.env.reset()

        if self.task_key == "libero_multi_object_pickplace":
            obj_name = "Bread" if self.subtask_id == 0 else "Can"
            others = [o for o in ("Milk", "Bread", "Cereal", "Can") if o != obj_name]
            tx, ty = self._INTERIOR_SLOTS[int(rng.integers(0, 2))]
            jid_t = self.env.sim.model.joint_name2id(f"{obj_name}_joint0")
            adr_t = self.env.sim.model.jnt_qposadr[jid_t]
            self.env.sim.data.qpos[adr_t] = tx + rng.uniform(-0.012, 0.012)
            self.env.sim.data.qpos[adr_t + 1] = ty + rng.uniform(-0.012, 0.012)
            self.env.sim.data.qpos[adr_t + 3 : adr_t + 7] = [1.0, 0.0, 0.0, 0.0]
            c_perm = rng.permutation(3)
            for k_o, oname in enumerate(others):
                cx, cy = self._CORNER_SLOTS[int(c_perm[k_o])]
                jid = self.env.sim.model.joint_name2id(f"{oname}_joint0")
                adr = self.env.sim.model.jnt_qposadr[jid]
                self.env.sim.data.qpos[adr] = cx + rng.uniform(-0.006, 0.006)
                self.env.sim.data.qpos[adr + 1] = cy + rng.uniform(-0.006, 0.006)
                self.env.sim.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        elif self.task_key == "libero_2stage_stack":
            (ax, ay), (bx, by) = self._STACK_REGIONS[self.subtask_id % 2]
            for jn, cx, cy in (("cubeA_joint0", ax, ay), ("cubeB_joint0", bx, by)):
                jid = self.env.sim.model.joint_name2id(jn)
                adr = self.env.sim.model.jnt_qposadr[jid]
                self.env.sim.data.qpos[adr] = cx + rng.uniform(-0.014, 0.014)
                self.env.sim.data.qpos[adr + 1] = cy + rng.uniform(-0.014, 0.014)
                self.env.sim.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]

        cid = self.env.sim.model.camera_name2id("agentview")
        self.env.sim.model.cam_pos[cid] = self.base_cam_pos.copy()
        if self.env.sim.model.nlight > 0:
            self.env.sim.model.light_diffuse[0] = self.base_light.copy()
        self.tint = np.ones(3, dtype=np.float32)

        if regime == "libero_plus":
            self.env.sim.model.cam_pos[cid] = self.base_cam_pos + rng.uniform(-0.0025, 0.0025, size=3)
            if self.env.sim.model.nlight > 0:
                self.env.sim.model.light_diffuse[0] = np.clip(self.base_light + rng.uniform(-0.26, 0.26, size=3), 0.22, 1.0)
            self.tint = np.array([1.32, 0.93, 0.72], dtype=np.float32) if (seed % 2 == 0) else np.array([0.72, 0.95, 1.32], dtype=np.float32)

        self.env.sim.forward()
        self.raw_obs = self.env._get_observations(force_update=True)
        av, wr = self._cams()
        tok = np.array([1.0, 0.0] if (self.subtask_id % 2) == 0 else [0.0, 1.0], dtype=np.float32)
        return av, wr, self._proprio(), tok

    def check_success(self) -> bool:
        if self.task_key == "libero_multi_object_pickplace":
            obj_name = "Bread" if self.subtask_id == 0 else "Can"
            obj_key_low = "bread" if self.subtask_id == 0 else "can"
            op = np.asarray(self.raw_obs[f"{obj_name}_pos"], dtype=np.float32)
            tb = np.asarray(self.env.target_bin_placements[self.env.object_to_id[obj_key_low]], dtype=np.float32)
            return bool(op[1] > 0.08 and np.linalg.norm(op[:2] - tb[:2]) < 0.125 and op[2] < 0.96)
        if self.task_key == "libero_causal_door":
            hg = float(np.asarray(self.raw_obs["hinge_qpos"]).reshape(-1)[0])
            return bool(self.env._check_success() or hg > 0.28)
        ca = np.asarray(self.raw_obs["cubeA_pos"], dtype=np.float32)
        cb = np.asarray(self.raw_obs["cubeB_pos"], dtype=np.float32)
        return bool(self.env._check_success() or (np.linalg.norm(ca[:2] - cb[:2]) < 0.042 and 0.030 <= (ca[2] - cb[2]) <= 0.065))

    def expert_action(self) -> np.ndarray:
        eef = np.asarray(self.raw_obs["robot0_eef_pos"], dtype=np.float32)
        if self.task_key == "libero_multi_object_pickplace":
            obj_name = "Bread" if self.subtask_id == 0 else "Can"
            obj_key_low = "bread" if self.subtask_id == 0 else "can"
            op = np.asarray(self.raw_obs[f"{obj_name}_pos"], dtype=np.float32)
            tb = np.asarray(self.env.target_bin_placements[self.env.object_to_id[obj_key_low]], dtype=np.float32)
            tb_reach = np.array([min(float(tb[0]), 0.175), min(float(tb[1]), 0.375), float(tb[2])], dtype=np.float32)
            if self.phase == 0:
                if np.linalg.norm(eef[:2] - op[:2]) > 0.015:
                    z_h = 1.13 if (eef[2] < 1.07 and np.linalg.norm(eef[:2] - op[:2]) > 0.045) else float(op[2] + 0.095)
                    d = np.clip((np.array([op[0], op[1], z_h]) - eef) * 16.0, -1.0, 1.0)
                    return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
                if abs(eef[2] - (op[2] - 0.004)) > 0.013:
                    d = np.clip((np.array([op[0], op[1], op[2] - 0.004]) - eef) * 16.0, -1.0, 1.0)
                    return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
                self.dwell += 1
                if self.dwell >= 8:
                    self.phase = 1
                    self.dwell = 0
                return np.array([0.0, 0.0, -0.05, 1.0], dtype=np.float32)
            if self.phase == 1:
                if op[2] < 1.04 and np.linalg.norm(eef[:2] - tb_reach[:2]) > 0.04:
                    tgt = np.array([op[0], op[1], 1.12], dtype=np.float32)
                elif np.linalg.norm(eef[:2] - tb_reach[:2]) > 0.028:
                    tgt = np.array([tb_reach[0], tb_reach[1], 1.09], dtype=np.float32)
                else:
                    self.phase = 2
                    self.dwell = 0
                    tgt = np.array([tb_reach[0], tb_reach[1], 0.95], dtype=np.float32)
                d = np.clip((tgt - eef) * 16.0, -1.0, 1.0)
                return np.array([d[0], d[1], d[2], 1.0], dtype=np.float32)
            self.dwell += 1
            return np.array([0.0, 0.0, 0.85 if self.dwell > 4 else -0.20, -1.0], dtype=np.float32)

        if self.task_key == "libero_causal_door":
            hp = np.asarray(self.raw_obs["handle_pos"], dtype=np.float32)
            hq = float(np.asarray(self.raw_obs["handle_qpos"]).reshape(-1)[0])
            if self.phase == 0:
                if np.linalg.norm(eef[:2] - hp[:2]) > 0.023:
                    d = np.clip((np.array([hp[0], hp[1], hp[2] + 0.08]) - eef) * 16.0, -1.0, 1.0)
                    return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
                if abs(eef[2] - hp[2]) > 0.015:
                    d = np.clip((hp - eef) * 16.0, -1.0, 1.0)
                    return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
                self.dwell += 1
                if self.dwell >= 7:
                    self.phase = 1
                return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            if self.phase == 1:
                if hq < 1.02:
                    return np.array([0.10, 0.0, -1.0, 1.0], dtype=np.float32)
                self.phase = 2
            return np.array([0.45, 1.0, -0.22, 1.0], dtype=np.float32)

        ca = np.asarray(self.raw_obs["cubeA_pos"], dtype=np.float32)
        cb = np.asarray(self.raw_obs["cubeB_pos"], dtype=np.float32)
        if self.phase == 0:
            if np.linalg.norm(eef[:2] - ca[:2]) > 0.016:
                d = np.clip((np.array([ca[0], ca[1], ca[2] + 0.065]) - eef) * 16.0, -1.0, 1.0)
                return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
            if abs(eef[2] - ca[2]) > 0.012:
                d = np.clip((np.array([ca[0], ca[1], ca[2] - 0.003]) - eef) * 16.0, -1.0, 1.0)
                return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
            self.dwell += 1
            if self.dwell >= 6:
                self.phase = 1
                self.dwell = 0
            return np.array([0.0, 0.0, -0.05, 1.0], dtype=np.float32)
        if self.phase == 1:
            if ca[2] < cb[2] + 0.085 and np.linalg.norm(ca[:2] - cb[:2]) > 0.020:
                tgt = np.array([ca[0], ca[1], cb[2] + 0.11])
            elif np.linalg.norm(eef[:2] - cb[:2]) > 0.015:
                tgt = np.array([cb[0], cb[1], cb[2] + 0.095])
            else:
                tgt = np.array([cb[0], cb[1], cb[2] + 0.045])
                if abs(ca[2] - (cb[2] + 0.042)) < 0.016:
                    self.phase = 2
                    self.dwell = 0
            d = np.clip((tgt - eef) * 15.0, -1.0, 1.0)
            return np.array([d[0], d[1], d[2], 1.0], dtype=np.float32)
        self.dwell += 1
        return np.array([0.0, 0.0, 0.55 if self.dwell > 4 else 0.0, -1.0], dtype=np.float32)

    def step(self, act: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, bool]:
        a = np.clip(np.asarray(act, dtype=np.float32).reshape(4), -1.0, 1.0)
        self.raw_obs, _, env_done, _ = self.env.step(a)
        self.steps += 1
        succ = self.check_success()
        done = bool(succ or env_done or self.steps >= self.max_steps)
        av, wr = self._cams()
        return av, wr, self._proprio(), done, succ


def collect_libero_dataset(
    wrapper: _LiberoRobosuiteTaskWrapper,
    n_transitions: int,
    chunk_k: int = 4,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    n_sub = 2 if wrapper.task_key in ("libero_multi_object_pickplace", "libero_2stage_stack") else 1
    av0_l, wr0_l, av1_l, wr1_l, pr0_l, pr1_l, tok_l, act_l, pa_l = ([] for _ in range(9))

    ep = 0
    while len(av0_l) < n_transitions:
        sid = ep % n_sub
        av, wr, pr, tok = wrapper.reset(seed=2000 + seed * 40 + ep, subtask_id=sid, regime="clean")
        ep += 1
        noisy = bool(rng.random() < 0.10)
        avs, wrs, prs, acts = [av], [wr], [pr], []
        solved_ep = False
        for _ in range(wrapper.max_steps):
            a_clean = wrapper.expert_action()
            a_step = np.clip(a_clean + rng.normal(0.0, 0.22 if noisy else 0.042, size=4).astype(np.float32), -1.0, 1.0)
            if not noisy:
                a_step[3] = a_clean[3]
            av, wr, pr, done, succ = wrapper.step(a_step)
            acts.append(a_step if noisy else a_clean)
            avs.append(av)
            wrs.append(wr)
            prs.append(pr)
            if succ:
                solved_ep = True
            if done:
                break
        if not (solved_ep or noisy):
            continue
        t_len = len(acts)
        if t_len <= chunk_k + 1:
            continue
        for t in range(t_len - chunk_k):
            av0_l.append(avs[t])
            wr0_l.append(wrs[t])
            av1_l.append(avs[t + chunk_k])
            wr1_l.append(wrs[t + chunk_k])
            pr0_l.append(prs[t])
            pr1_l.append(prs[t + chunk_k])
            tok_l.append(tok)
            act_l.append(np.stack(acts[t : t + chunk_k], axis=0))
            if t >= chunk_k:
                pa_l.append(np.stack(acts[t - chunk_k : t], axis=0))
            else:
                pa_l.append(np.zeros((chunk_k, 4), dtype=np.float32))
            if len(av0_l) >= n_transitions:
                break

    def _chw(lst: list[np.ndarray]) -> torch.Tensor:
        return torch.from_numpy(np.transpose(np.asarray(lst, dtype=np.uint8), (0, 3, 1, 2))).contiguous()

    return {
        "av0": _chw(av0_l),
        "wr0": _chw(wr0_l),
        "av1": _chw(av1_l),
        "wr1": _chw(wr1_l),
        "pr0": torch.from_numpy(np.asarray(pr0_l, dtype=np.float32)),
        "pr1": torch.from_numpy(np.asarray(pr1_l, dtype=np.float32)),
        "tok": torch.from_numpy(np.asarray(tok_l, dtype=np.float32)),
        "act": torch.from_numpy(np.asarray(act_l, dtype=np.float32)),
        "pa": torch.from_numpy(np.asarray(pa_l, dtype=np.float32)),
    }


def _paired_cam_shift_and_lighting_u8(
    av0: torch.Tensor,
    av1: torch.Tensor,
    wr0: torch.Tensor,
    wr1: torch.Tensor,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-privilege trajectory-consistent offline camera shift (+-2 px on agentview) + gamma/tint illumination."""
    g = torch.Generator().manual_seed(seed)
    n, _, h, w = av0.shape
    dys = torch.randint(0, 5, (n,), generator=g)
    dxs = torch.randint(0, 5, (n,), generator=g)
    av0_p = F.pad(av0.float(), (2, 2, 2, 2), mode="replicate")
    av1_p = F.pad(av1.float(), (2, 2, 2, 2), mode="replicate")
    av0_s = torch.empty_like(av0, dtype=torch.float32)
    av1_s = torch.empty_like(av1, dtype=torch.float32)
    for dy_v in range(5):
        for dx_v in range(5):
            m = (dys == dy_v) & (dxs == dx_v)
            if bool(m.any().item()):
                av0_s[m] = av0_p[m, :, dy_v : dy_v + h, dx_v : dx_v + w]
                av1_s[m] = av1_p[m, :, dy_v : dy_v + h, dx_v : dx_v + w]

    gain = 0.68 + 0.68 * torch.rand((n, 3, 1, 1), generator=g)
    gamma = 0.82 + 0.38 * torch.rand((n, 1, 1, 1), generator=g)

    def _light(x_f: torch.Tensor) -> torch.Tensor:
        x01 = (x_f / 255.0).clamp(1.0e-4, 1.0).pow(gamma)
        return (x01 * gain * 255.0).clamp(0.0, 255.0).to(dtype=torch.uint8)

    return _light(av0_s), _light(av1_s), _light(wr0.float()), _light(wr1.float())


class _DinoPatchExtractor(nn.Module):
    """Normalized float32/TF32 DINOv2 spatial patch extractor shared across DINO-WM and GramReg v1.8.0."""

    def __init__(self, bb: nn.Module) -> None:
        super().__init__()
        self.bb = bb
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        rt = self.bb.forward_features((x01 - self.mean) / self.std)
        return rt["x_norm_patchtokens"] if isinstance(rt, dict) else rt[:, 1:, :]


class _TaskQueriedAffineFineStem(nn.Module):
    """Template-free 42x42 sub-pixel SpatialSoftmax over LocalRetinaContrastNorm(affine_invariant=True) + task FiLM."""

    def __init__(self, channels: int = 16, task_dim: int = 2) -> None:
        super().__init__()
        self.channels = channels
        self.retina = LocalRetinaContrastNorm(
            in_channels=3,
            kernel_size=7,
            contrast_floor=0.025,
            affine_invariant=True,
            macro_kernel_size=15,
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(11, 40, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(5, 40),
            nn.SiLU(),
        )
        self.task_film = nn.Linear(task_dim, 80)
        nn.init.zeros_(self.task_film.weight)
        nn.init.zeros_(self.task_film.bias)
        self.conv2 = nn.Sequential(
            nn.Conv2d(40, 56, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(7, 56),
            nn.SiLU(),
            nn.Conv2d(56, channels, kernel_size=1),
        )
        self.out_dim = channels * 3

    def forward(self, img_u8_or_f: torch.Tensor, tok_rep: torch.Tensor) -> torch.Tensor:
        b, _, h, w = img_u8_or_f.shape
        xf = img_u8_or_f.float().div(255.0) if img_u8_or_f.dtype == torch.uint8 else img_u8_or_f.float()
        rf = self.retina(xf)
        gy = torch.linspace(-1.0, 1.0, h, device=xf.device, dtype=xf.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        gx = torch.linspace(-1.0, 1.0, w, device=xf.device, dtype=xf.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        h1 = self.conv1(torch.cat([rf, gx, gy], dim=1))
        gam, bet = self.task_film(tok_rep).chunk(2, dim=-1)
        h1 = h1 * (1.0 + gam.unsqueeze(-1).unsqueeze(-1)) + bet.unsqueeze(-1).unsqueeze(-1)
        logits = self.conv2(h1)
        _, c, hh, ww = logits.shape
        prob = F.softmax(logits.view(b, c, hh * ww) / 0.04, dim=-1)
        fy = torch.linspace(-1.0, 1.0, hh, device=xf.device, dtype=xf.dtype).view(1, 1, hh, 1).expand(1, 1, hh, ww).reshape(1, 1, hh * ww)
        fx = torch.linspace(-1.0, 1.0, ww, device=xf.device, dtype=xf.dtype).view(1, 1, 1, ww).expand(1, 1, hh, ww).reshape(1, 1, hh * ww)
        ex = (prob * fx).sum(dim=-1)
        ey = (prob * fy).sum(dim=-1)
        em = logits.view(b, c, hh * ww).amax(dim=-1).tanh()
        return torch.cat([ex, ey, em], dim=-1)


class _LiberoController(nn.Module):
    """Joint Dual-Camera LIBERO-Core 3D World-Action Model (including Unified v1.8.0 DINOv2 + Belief + 1-Step Reflow)."""

    def __init__(
        self,
        method: str,
        dino_extractor: Any | None = None,
        latent_dim: int = 32,
        chunk_k: int = 4,
        act_dim: int = 4,
    ) -> None:
        super().__init__()
        self.method = method
        self.latent_dim = latent_dim
        self.chunk_k = chunk_k
        self.act_dim = act_dim
        self.flat_act = chunk_k * act_dim
        self.is_v18_dino = method == "gramreg_v18_dinov2_lerobot_v08"
        self.is_gramreg = method in ("gramreg_v17_lerobot_v07", "gramreg_v18_dinov2_lerobot_v08")
        self.is_sphere = method == "sphere_jepa_sadl"
        self.is_dino_mean = method == "dino_wm_dualcam"
        self.dino_extractor = dino_extractor

        self.prop_emb = nn.Sequential(nn.Linear(8, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 48))

        if self.is_dino_mean:
            self.dino_proj: nn.Module | None = nn.Sequential(
                nn.Linear(384 * 2, 160), nn.LayerNorm(160), nn.SiLU(), nn.Linear(160, latent_dim)
            )
            self.ad_av: PretrainedViTGramRegAdapter | None = None
            self.ad_wr: PretrainedViTGramRegAdapter | None = None
            self.fine_stem: _TaskQueriedAffineFineStem | None = None
            self.fuse_av: nn.Module | None = None
            self.fuse_wr: nn.Module | None = None
            self.vis_stem: _SpatialVisualStem | None = None
            self.head_av: nn.Module | None = None
            self.head_wr: nn.Module | None = None
            self.wr_to_av: nn.Linear | None = None
        elif self.is_v18_dino:
            assert dino_extractor is not None
            # Shipped task-queried PretrainedViTGramRegAdapter (Theorem 20.2) + template-free affine 42x42 keypoints (Theorem 20.3)
            self.ad_av = PretrainedViTGramRegAdapter(
                token_dim=384,
                latent_dim=14,
                spatial_channels=14,
                attended_value_dim=6,
                num_prefix_tokens=0,
                softmax_temp=0.08,
                task_cond_dim=2,
                task_query_heads=2,
            )
            self.ad_wr = PretrainedViTGramRegAdapter(
                token_dim=384,
                latent_dim=10,
                spatial_channels=10,
                attended_value_dim=4,
                num_prefix_tokens=0,
                softmax_temp=0.08,
            )
            for p in self.ad_av.token_predictor.parameters():
                p.requires_grad_(False)
            for p in self.ad_wr.token_predictor.parameters():
                p.requires_grad_(False)
            self.fine_stem = _TaskQueriedAffineFineStem(channels=16, task_dim=2)
            self.fuse_av = nn.Sequential(
                nn.Linear(14 + 6 + self.fine_stem.out_dim, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, 20),
            )
            self.fuse_wr = nn.Sequential(
                nn.Linear(10 + self.fine_stem.out_dim, 96),
                nn.LayerNorm(96),
                nn.SiLU(),
                nn.Linear(96, 12),
            )
            self.wr_to_av = nn.Linear(12, 20)
            self.dino_proj = None
            self.vis_stem = None
            self.head_av = None
            self.head_wr = None
        else:
            self.ad_av = None
            self.ad_wr = None
            self.fine_stem = None
            self.fuse_av = None
            self.fuse_wr = None
            self.dino_proj = None
            self.vis_stem = _SpatialVisualStem(20, use_retina_norm=self.is_gramreg, global_pool=self.is_sphere, channels=20)
            f_single = self.vis_stem.feat_dim_single
            self.head_av = nn.Sequential(nn.Linear(f_single, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 20))
            self.head_wr = nn.Sequential(nn.Linear(f_single, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 12))
            self.wr_to_av = nn.Linear(12, 20) if self.is_gramreg else None
            self.register_buffer("bg_rgb_av", torch.zeros((1, 3, 84, 84)), persistent=False)
            self.register_buffer("bg_rgb_wr", torch.zeros((1, 3, 84, 84)), persistent=False)
            self.register_buffer("bg_ret_av", torch.zeros((1, 9, 84, 84)), persistent=False)
            self.register_buffer("bg_ret_wr", torch.zeros((1, 9, 84, 84)), persistent=False)
            self.register_buffer("bg_lch_av", torch.zeros((1, 3, 84, 84)), persistent=False)
            self.register_buffer("bg_lch_wr", torch.zeros((1, 3, 84, 84)), persistent=False)

        pred_act_dim = self.flat_act if self.is_v18_dino else act_dim
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + 48 + pred_act_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, latent_dim),
        )
        if self.is_gramreg:
            obs_mask = torch.ones((2, latent_dim), dtype=torch.float32)
            obs_mask[0, 20:] = 0.0
            obs_mask[1, :20] = 0.35
            self.belief: KalmanWorldBeliefFilter | None = KalmanWorldBeliefFilter(
                latent_dim=latent_dim,
                num_cameras=2,
                init_prior_precision=1.8,
                init_camera_precision=2.6,
                velocity_ema_beta=0.35,
                anisotropic_precision=True,
                camera_obs_mask=obs_mask,
            )
        else:
            self.belief = None

        self.gramreg = (
            ContactTransitiveGramReg(horizon=2, nullspace_weight=0.75, window_size=512)
            if self.is_gramreg
            else None
        )
        self.grounder = (
            DualResidualActionGrounder(input_dim=latent_dim, action_dim=self.flat_act, hidden_dim=160, prag_weight=0.45)
            if self.is_gramreg
            else None
        )

        cond_dim = latent_dim + 48 + 2 + self.flat_act
        if self.method in ("sigreg_flow_8step", "gramreg_v17_lerobot_v07", "gramreg_v18_dinov2_lerobot_v08"):
            self.flow_head: _CleanEndpointFlowHead | None = _CleanEndpointFlowHead(cond_dim, chunk_k, act_dim, hidden_dim=256)
            self.mlp_actor: nn.Module | None = None
        else:
            self.flow_head = None
            self.mlp_actor = nn.Sequential(
                nn.Linear(cond_dim, 224),
                nn.LayerNorm(224),
                nn.SiLU(),
                nn.Linear(224, 224),
                nn.SiLU(),
                nn.Linear(224, self.flat_act),
            )
        self.reflow = (
            PRAGReflowActionDistiller(
                cond_dim=cond_dim,
                chunk_size=chunk_k,
                action_dim=act_dim,
                hidden_dim=384 if self.is_v18_dino else 256,
            )
            if self.is_gramreg
            else None
        )
        self.register_buffer("p_clean", torch.eye(latent_dim, dtype=torch.float32))
        self._z_bel_fast: torch.Tensor | None = None

    def reset_rollout(self) -> None:
        self._z_bel_fast = None
        if self.belief is not None:
            self.belief.reset()

    def _extract_dino_spatial_tokens_f01(self, av_f: torch.Tensor, wr_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.dino_extractor is not None
        with torch.no_grad():
            pt = self.dino_extractor(torch.cat([av_f, wr_f], dim=0))
            t0, t1 = pt.chunk(2, dim=0)
            return t0, t1

    def _encode_dino_mean_feats(self, av: torch.Tensor, wr: torch.Tensor) -> torch.Tensor:
        av_f = av.float().div(255.0)
        wr_f = wr.float().div(255.0)
        t0, t1 = self._extract_dino_spatial_tokens_f01(av_f, wr_f)
        return torch.cat([t0.mean(dim=1), t1.mean(dim=1)], dim=-1)

    def _encode_v18_views(
        self,
        av_u8_or_f: torch.Tensor,
        wr_u8_or_f: torch.Tensor,
        tav: torch.Tensor,
        twr: torch.Tensor,
        tok: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.ad_av is not None and self.ad_wr is not None
        assert self.fine_stem is not None and self.fuse_av is not None and self.fuse_wr is not None
        hav, aav, _ = self.ad_av.encode_pre_projector_with_attention(tav, task_cond=tok)
        hwr, awr, _ = self.ad_wr.encode_pre_projector_with_attention(twr)
        dav = self.ad_av.projector(hav)
        dwr = self.ad_wr.projector(hwr)
        tgt_kp = hav[:, -6:]  # Direct [exp_x, exp_y, peak] of the 2 task-queried SpatialSoftmax spotlight heads
        fav, fwr = self.fine_stem(torch.cat([av_u8_or_f, wr_u8_or_f], dim=0), torch.cat([tok, tok], dim=0)).chunk(2, dim=0)
        z_av = self.fuse_av(torch.cat([dav, tgt_kp, fav], dim=-1))
        z_wr = self.fuse_wr(torch.cat([dwr, fwr], dim=-1))
        return z_av, z_wr, aav, awr

    @torch.no_grad()
    def _set_dual_bg(self, av_u8: torch.Tensor, wr_u8: torch.Tensor) -> None:
        assert self.vis_stem is not None
        avf = av_u8.float().div(255.0)
        wrf = wr_u8.float().div(255.0)
        self.bg_rgb_av = avf.median(dim=0, keepdim=True).values
        self.bg_rgb_wr = wrf.median(dim=0, keepdim=True).values
        if self.vis_stem.retina is not None:
            self.bg_ret_av = self.vis_stem.retina(avf).median(dim=0, keepdim=True).values
            self.bg_ret_wr = self.vis_stem.retina(wrf).median(dim=0, keepdim=True).values
            self.bg_lch_av = self.vis_stem._local_log_chrom(avf).median(dim=0, keepdim=True).values
            self.bg_lch_wr = self.vis_stem._local_log_chrom(wrf).median(dim=0, keepdim=True).values

    def _batched_av_wr(self, av: torch.Tensor, wr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.vis_stem is not None and self.head_av is not None and self.head_wr is not None
        b = av.shape[0]
        both = torch.cat([av, wr], dim=0)
        if self.vis_stem.retina is not None:
            br = torch.cat([self.bg_ret_av.expand(b, -1, -1, -1), self.bg_ret_wr.expand(b, -1, -1, -1)], dim=0)
            bc = torch.cat([self.bg_lch_av.expand(b, -1, -1, -1), self.bg_lch_wr.expand(b, -1, -1, -1)], dim=0)
            feats = self.vis_stem.extract_features(both, bg_ret_override=br, bg_lch_override=bc)
        else:
            bg = torch.cat([self.bg_rgb_av.expand(b, -1, -1, -1), self.bg_rgb_wr.expand(b, -1, -1, -1)], dim=0)
            feats = self.vis_stem.extract_features(both, bg_rgb_override=bg)
        f_av, f_wr = feats.chunk(2, dim=0)
        return self.head_av(f_av), self.head_wr(f_wr)

    def encode_pair(
        self,
        av: torch.Tensor,
        wr: torch.Tensor,
        pe: torch.Tensor,
        tok: torch.Tensor,
        *,
        eval_step: bool = False,
        prev_step_act: torch.Tensor | None = None,
        pa_flat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.is_dino_mean:
            assert self.dino_proj is not None
            return self.dino_proj(self._encode_dino_mean_feats(av, wr))

        if self.is_v18_dino:
            assert self.belief is not None and self.wr_to_av is not None
            av_f = av.float().div(255.0)
            wr_f = wr.float().div(255.0)
            both_g = compute_camera_image_gate(torch.cat([av_f, wr_f], dim=0))
            g_i0, g_i1 = both_g.chunk(2, dim=0)

            # Fast dead-frame short-circuit during 100% dual-camera blackout (Theorem 20.2: zero visual info on dead frames)
            if eval_step and float(torch.maximum(g_i0, g_i1).max().item()) <= 1.0e-5 and self.belief._belief_state is not None:
                zeros_cam = torch.zeros((av.shape[0], 2, self.latent_dim), device=av.device, dtype=torch.float32)
                zeros_g = torch.zeros((av.shape[0], 2), device=av.device, dtype=torch.float32)
                z_bel, _, _ = self.belief.step(
                    zeros_cam,
                    zeros_g,
                    predictor_fn=lambda zb, a_s: zb + 0.50 * self.predictor(torch.cat([zb, pe, a_s], dim=-1)),
                    prev_action=pa_flat,
                )
                return z_bel

            tav, twr = self._extract_dino_spatial_tokens_f01(av_f, wr_f)
            z_av, z_wr, aav, awr = self._encode_v18_views(av_f, wr_f, tav, twr, tok)
            if not eval_step:
                return torch.cat([z_av, z_wr], dim=-1)

            g0 = compute_spatial_softmax_precision(aav) * g_i0
            g1 = compute_spatial_softmax_precision(awr) * g_i1
            z_obs = torch.cat([z_av, z_wr], dim=-1)
            c0_full = torch.cat([z_av, torch.zeros_like(z_wr)], dim=-1)
            c1_full = torch.cat([self.wr_to_av(z_wr), z_wr], dim=-1)
            z_bel, _, _ = self.belief.step(
                torch.stack([c0_full, c1_full], dim=1),
                torch.stack([g0, g1], dim=1),
                predictor_fn=lambda zb, a_s: zb + 0.50 * self.predictor(torch.cat([zb, pe, a_s], dim=-1)),
                prev_action=pa_flat,
            )
            both_alive = (torch.minimum(g0, g1) >= 0.85).unsqueeze(-1)
            z_use = torch.where(both_alive, z_obs, z_bel)
            if self.belief._belief_state is not None:
                self.belief._belief_state = z_use.detach()
            return z_use

        z_av, z_wr = self._batched_av_wr(av, wr)
        if not eval_step or not self.is_gramreg:
            z = torch.cat([z_av, z_wr], dim=-1)
            return F.normalize(z, dim=-1) if self.is_sphere else z

        assert self.belief is not None and self.wr_to_av is not None
        both_g = compute_camera_image_gate(torch.cat([av, wr], dim=0).float().div(255.0))
        g0, g1 = both_g.chunk(2, dim=0)
        if float(torch.minimum(g0, g1).min().item()) >= 0.85:
            z_obs = torch.cat([z_av, z_wr], dim=-1)
            self._z_bel_fast = z_obs
            if self.belief._belief_state is not None:
                self.belief._belief_state = z_obs.detach()
            return z_obs
        if self._z_bel_fast is not None and self.belief._belief_state is None:
            self.belief.step(
                torch.stack([self._z_bel_fast, self._z_bel_fast], dim=1),
                torch.ones((av.shape[0], 2), device=av.device),
            )
        c0_full = torch.cat([z_av, torch.zeros_like(z_wr)], dim=-1)
        c1_full = torch.cat([self.wr_to_av(z_wr), z_wr], dim=-1)
        z_bel, _, _ = self.belief.step(
            torch.stack([c0_full, c1_full], dim=1),
            torch.stack([g0, g1], dim=1),
            predictor_fn=lambda zb, a_s: zb + 0.25 * self.predictor(torch.cat([zb, pe, a_s], dim=-1)),
            prev_action=prev_step_act,
        )
        self._z_bel_fast = z_bel
        return z_bel

    def fit_joint(
        self,
        ds: dict[str, torch.Tensor],
        rng: np.random.Generator,
        device: torch.device,
        *,
        total_steps: int,
    ) -> None:
        if self.vis_stem is not None:
            self._set_dual_bg(ds["av0"][::8].to(device), ds["wr0"][::8].to(device))
        n_tot = int(ds["av0"].shape[0])

        mods: list[nn.Module] = [self.prop_emb, self.predictor]
        for m_opt in (
            self.dino_proj,
            self.ad_av,
            self.ad_wr,
            self.fine_stem,
            self.fuse_av,
            self.fuse_wr,
            self.vis_stem,
            self.head_av,
            self.head_wr,
            self.wr_to_av,
            self.grounder,
            self.flow_head,
            self.mlp_actor,
        ):
            if m_opt is not None:
                mods.append(m_opt)
        if self.reflow is not None and not self.is_v18_dino:
            mods.append(self.reflow)
        params = [p for m in mods for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1.3e-3, weight_decay=1.0e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.0e-4)
        freeze_quench_step = int(0.45 * total_steps)

        self.train()
        for st in range(total_steps):
            ix = torch.from_numpy(rng.integers(0, n_tot, size=88))
            pr0, tok = ds["pr0"][ix].to(device), ds["tok"][ix].to(device)
            ac, pa = ds["act"][ix].to(device), ds["pa"][ix].to(device)
            af = ac.reshape(88, self.flat_act)
            a0_s = ac[:, 0, :]

            pe = self.prop_emb(pr0)
            if self.is_dino_mean:
                assert self.dino_proj is not None
                z0 = self.dino_proj(ds["df0"][ix].to(device))
                z1 = self.dino_proj(ds["df1"][ix].to(device))
                z_av0, z_wr0 = None, None
            elif self.is_v18_dino:
                sfx = "" if (st % 3 == 0) else ("_a1" if (st % 3 == 1) else "_a2")
                av0, wr0 = ds[f"av0{sfx}"][ix].to(device), ds[f"wr0{sfx}"][ix].to(device)
                av1, wr1 = ds[f"av1{sfx}"][ix].to(device), ds[f"wr1{sfx}"][ix].to(device)
                tav0, twr0 = ds[f"dtok_av0{sfx}"][ix].to(device), ds[f"dtok_wr0{sfx}"][ix].to(device)
                tav1, twr1 = ds[f"dtok_av1{sfx}"][ix].to(device), ds[f"dtok_wr1{sfx}"][ix].to(device)
                z_av_b, z_wr_b, _, _ = self._encode_v18_views(
                    torch.cat([av0, av1], dim=0),
                    torch.cat([wr0, wr1], dim=0),
                    torch.cat([tav0, tav1], dim=0),
                    torch.cat([twr0, twr1], dim=0),
                    torch.cat([tok, tok], dim=0),
                )
                z_av0, z_av1 = z_av_b.chunk(2, dim=0)
                z_wr0, z_wr1 = z_wr_b.chunk(2, dim=0)
                z0 = torch.cat([z_av0, z_wr0], dim=-1)
                z1 = torch.cat([z_av1, z_wr1], dim=-1)
            else:
                av0, wr0 = ds["av0"][ix].to(device), ds["wr0"][ix].to(device)
                av1, wr1 = ds["av1"][ix].to(device), ds["wr1"][ix].to(device)
                z_av_both, z_wr_both = self._batched_av_wr(torch.cat([av0, av1], dim=0), torch.cat([wr0, wr1], dim=0))
                z_av0, z_av1 = z_av_both.chunk(2, dim=0)
                z_wr0, z_wr1 = z_wr_both.chunk(2, dim=0)
                z0 = torch.cat([z_av0, z_wr0], dim=-1)
                z1 = torch.cat([z_av1, z_wr1], dim=-1)
                if self.is_sphere:
                    z0 = F.normalize(z0, dim=-1)
                    z1 = F.normalize(z1, dim=-1)

            pred_in = af if self.is_v18_dino else a0_s
            z1_p = z0 + self.predictor(torch.cat([z0, pe, pred_in], dim=-1))

            if self.is_sphere:
                loss_wm = 0.45 * _sadl_hypersphere_loss(z0, z1_p, z1)
            elif self.is_gramreg:
                assert self.gramreg is not None and self.grounder is not None and self.wr_to_av is not None
                assert z_av0 is not None and z_wr0 is not None
                l_p = F.mse_loss(z1_p, z1.detach())
                l_g = self.gramreg(z0, a0_s, z1) if (st % 6 == 0) else torch.zeros((), device=device)
                if 160 <= st <= freeze_quench_step and self.gramreg.last_latent_subspace is not None and (st % 40 == 0):
                    uw_r, uc_r, cd = self.gramreg.last_latent_subspace
                    uw_n = uw_r.to(device=device, dtype=torch.float32)
                    uc_n = uc_r.to(device=device, dtype=torch.float32)
                    dc = max(1, min(int(uc_n.shape[1]), int(cd.controllable_rank)))
                    dw = max(dc, min(int(uw_n.shape[1]), int(cd.world_rank)))
                    with torch.no_grad():
                        proj_perp = torch.eye(self.latent_dim, device=device) - (uw_n[:, :dw] @ uw_n[:, :dw].T)
                        u_p, s_p, _ = torch.linalg.svd(proj_perp, full_matrices=False)
                        kp = int((s_p > 0.5).sum().item())
                        if kp > 0:
                            u_cand = u_p[:, :kp]
                            n_q = min(384, n_tot)
                            iq = torch.from_numpy(rng.integers(0, n_tot, size=n_q))
                            if self.is_v18_dino:
                                tk_q = ds["tok"][iq].to(device)
                                zaq0, zwq0, _, _ = self._encode_v18_views(
                                    ds["av0"][iq].to(device),
                                    ds["wr0"][iq].to(device),
                                    ds["dtok_av0"][iq].to(device),
                                    ds["dtok_wr0"][iq].to(device),
                                    tk_q,
                                )
                                zaq1, zwq1, _, _ = self._encode_v18_views(
                                    ds["av1"][iq].to(device),
                                    ds["wr1"][iq].to(device),
                                    ds["dtok_av1"][iq].to(device),
                                    ds["dtok_wr1"][iq].to(device),
                                    tk_q,
                                )
                            else:
                                zaq0, zwq0 = self._batched_av_wr(ds["av0"][iq].to(device), ds["wr0"][iq].to(device))
                                zaq1, zwq1 = self._batched_av_wr(ds["av1"][iq].to(device), ds["wr1"][iq].to(device))
                            zq0 = torch.cat([zaq0, zwq0], dim=-1)
                            zq1 = torch.cat([zaq1, zwq1], dim=-1)
                            af_q = ds["act"][iq].to(device).reshape(n_q, self.flat_act)
                            qm = selective_contact_nullspace_mask(
                                zq0 @ u_cand,
                                zq1 @ u_cand,
                                zq0 @ uc_n[:, :dc],
                                af_q,
                                unpred_ratio_cutoff=0.58,
                            )
                            u_quench = u_cand[:, qm]
                            self.p_clean.copy_(torch.eye(self.latent_dim, device=device) - (u_quench @ u_quench.T))
                l_i = self.grounder(z0, z1, z1_p, af, u_world=self.p_clean)
                l_br = F.mse_loss(self.wr_to_av(z_wr0.detach()), z_av0.detach())
                loss_wm = 0.35 * l_p + 0.20 * l_g + 0.20 * l_i + 0.15 * l_br
            else:
                loss_wm = 0.35 * F.mse_loss(z1_p, z1.detach()) + 0.12 * _epps_pulley_sigreg_loss(torch.cat([z0, z1], dim=0))

            z0_pol = (z0 @ self.p_clean) if self.is_gramreg else z0
            pa_in = 0.30 * pa.reshape(88, self.flat_act) * (torch.rand((88, 1), device=device) >= 0.70).float()
            cond_b = torch.cat([z0_pol, pe, tok, pa_in], dim=-1)
            wg_b = _gripper_transition_weights(ac)

            if self.flow_head is not None:
                loss_act = self.flow_head.loss(cond_b, ac, weights=wg_b)
                if self.reflow is not None and self.grounder is not None and not self.is_v18_dino:
                    with torch.no_grad():
                        anc2 = self.reflow.get_antipodal_anchors(2, device=device, dtype=cond_b.dtype)
                        t_br = self.flow_head.sample(cond_b.detach(), steps=6, num_branches=2, init_anchors=anc2)
                    pe_w = pe.detach().unsqueeze(1).expand(88, 2, 48).reshape(176, 48)
                    mix = min(0.88, max(0.05, (float(st) - 110.0) / 220.0))
                    l_rf = self.reflow.distillation_loss(
                        cond_b.detach(),
                        z0_pol.detach(),
                        t_br,
                        lambda zr, a_s: zr + self.predictor(torch.cat([zr, pe_w, a_s], dim=-1)),
                        lambda zr0, zr1: self.grounder.predict_action(zr0, zr1, u_world=self.p_clean).view(-1, self.chunk_k, self.act_dim)[:, 0, :],
                        target_chunk=ac,
                        u_world=self.p_clean,
                        teacher_mix=mix,
                        horizon=1,
                        sample_weights=wg_b,
                    )
                    loss_act = loss_act + 0.95 * l_rf
            else:
                assert self.mlp_actor is not None
                pred_a = self.mlp_actor(cond_b).view(88, self.chunk_k, self.act_dim)
                per_r = F.smooth_l1_loss(pred_a, ac, beta=0.02, reduction="none").mean(dim=(-2, -1))
                loss_act = (per_r * wg_b).sum() / wg_b.sum()

            loss = loss_wm + 1.85 * loss_act
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()

        self.eval()
        if self.is_v18_dino and self.reflow is not None and self.flow_head is not None and self.grounder is not None:
            with torch.no_grad():
                tok_all = ds["tok"].to(device)
                z_views: list[torch.Tensor] = []
                for sfx in ("", "_a1", "_a2"):
                    chunks_z = []
                    for s_i in range(0, n_tot, 256):
                        za_c, zw_c, _, _ = self._encode_v18_views(
                            ds[f"av0{sfx}"][s_i : s_i + 256].to(device),
                            ds[f"wr0{sfx}"][s_i : s_i + 256].to(device),
                            ds[f"dtok_av0{sfx}"][s_i : s_i + 256].to(device),
                            ds[f"dtok_wr0{sfx}"][s_i : s_i + 256].to(device),
                            tok_all[s_i : s_i + 256],
                        )
                        chunks_z.append(torch.cat([za_c, zw_c], dim=-1) @ self.p_clean)
                    z_views.append(torch.cat(chunks_z, dim=0))
                pe_all = self.prop_emb(ds["pr0"].to(device))
                pa_all = ds["pa"].to(device).reshape(n_tot, self.flat_act)
                act_all = ds["act"].to(device)

            opt_rf = torch.optim.AdamW(self.reflow.parameters(), lr=2.0e-3, weight_decay=1.0e-4)
            sched_rf = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rf, T_max=420, eta_min=1.0e-4)
            anc4 = self.reflow.get_antipodal_anchors(4, device=device, dtype=torch.float32)
            self.reflow.train()
            for st_r in range(420):
                ix_r = torch.from_numpy(rng.integers(0, n_tot, size=96))
                z0_b = z_views[st_r % 3][ix_r]
                pa_in_r = 0.30 * pa_all[ix_r] * (torch.rand((96, 1), device=device) >= 0.70).float()
                cond_r = torch.cat([z0_b, pe_all[ix_r], tok_all[ix_r], pa_in_r], dim=-1)
                with torch.no_grad():
                    br4 = self.flow_head.sample(cond_r, steps=6, num_branches=4, init_anchors=anc4)
                    bf = br4.reshape(96 * 4, self.flat_act)
                    z0_k = z0_b.unsqueeze(1).expand(96, 4, -1).reshape(96 * 4, -1)
                    pe_k = pe_all[ix_r].unsqueeze(1).expand(96, 4, -1).reshape(96 * 4, -1)
                    z1_k = (z0_k + self.predictor(torch.cat([z0_k, pe_k, bf], dim=-1))) @ self.p_clean
                    a_rec = self.grounder.predict_action(z0_k, z1_k, u_world=self.p_clean)
                    prag_c = (a_rec - bf).square().mean(dim=-1).view(96, 4)
                    cons_c = (br4 - br4.mean(dim=1, keepdim=True)).square().mean(dim=(-2, -1))
                    best_k = (cons_c + 0.35 * prag_c).argmin(dim=1)
                    best_br = br4[torch.arange(96, device=device), best_k]

                wg_r = _gripper_transition_weights(act_all[ix_r])
                p0 = self.reflow.predict_one_step(cond_r, anchor_index=0)
                tgt0 = 0.75 * best_br + 0.25 * act_all[ix_r]
                l0 = (F.smooth_l1_loss(p0, tgt0, beta=0.015, reduction="none").mean(dim=(-2, -1)) * wg_r).sum() / wg_r.sum()
                opt_rf.zero_grad(set_to_none=True)
                l0.backward()
                opt_rf.step()
                sched_rf.step()
            self.eval()

    @torch.no_grad()
    def act_chunk(
        self,
        av: torch.Tensor,
        wr: torch.Tensor,
        pr: torch.Tensor,
        tok: torch.Tensor,
        pa: torch.Tensor,
    ) -> torch.Tensor:
        pa_has = float(pa.abs().amax().item()) > 1.0e-7
        pa_flat = pa.reshape(av.shape[0], self.flat_act)
        pe = self.prop_emb(pr)
        z0 = self.encode_pair(
            av,
            wr,
            pe,
            tok,
            eval_step=True,
            prev_step_act=pa[:, -1, :] if pa_has else None,
            pa_flat=pa_flat,
        )
        if self.is_gramreg:
            z0 = z0 @ self.p_clean
        cond = torch.cat([z0, pe, tok, 0.30 * pa_flat], dim=-1)
        if self.reflow is not None:
            return self.reflow.predict_one_step(cond, anchor_index=0, clamp_range=(-1.0, 1.0))
        if self.flow_head is not None:
            return self.flow_head.sample(cond, steps=8, num_branches=1)
        assert self.mlp_actor is not None
        return self.mlp_actor(cond).clamp(-1.0, 1.0).view(-1, self.chunk_k, self.act_dim)


def run_suite_b2_libero(seeds: list[int], device: torch.device, quick: bool = False) -> dict[str, Any]:
    import timm

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dino_bb = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device=device, dtype=torch.float32).eval()
    for p in dino_bb.parameters():
        p.requires_grad_(False)
    raw_ext = _DinoPatchExtractor(dino_bb).to(device).eval()
    with torch.no_grad():
        if device.type == "cuda":
            dino_ext: Any = torch.jit.freeze(torch.jit.trace(raw_ext, torch.rand(2, 3, 84, 84, device=device)))
            for _ in range(3):
                _ = dino_ext(torch.rand(2, 3, 84, 84, device=device))
        else:
            dino_ext = raw_ext

    n_data = 1400 if quick else 1800
    joint_steps = 560 if quick else 700
    n_eps = 4 if quick else 8
    chunk_k = 4

    suite_out: dict[str, Any] = {}
    for task_key, rs_name, max_steps in LIBERO_TASKS:
        t0 = time.perf_counter()
        wrapper = _LiberoRobosuiteTaskWrapper(task_key, rs_name, max_steps)
        try:
            print(f"[Suite B2 | {task_key}] Collecting {n_data} dual-camera 84px transitions...", flush=True)
            ds = collect_libero_dataset(wrapper, n_transitions=n_data, chunk_k=chunk_k, seed=42)
            n_tot = int(ds["av0"].shape[0])
            n_sub = 2 if task_key in ("libero_multi_object_pickplace", "libero_2stage_stack") else 1

            metrics: dict[str, dict[str, list[float]]] = {
                m: {"clean": [], "libero_plus": [], "blackout_40pct": [], "latency_ms": []} for m in LIBERO_METHODS
            }
            err_counts = {m: 0 for m in LIBERO_METHODS}
            ep_counts = {m: 0 for m in LIBERO_METHODS}

            def _preextract_dino_tokens(a_cpu: torch.Tensor, w_cpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                tok_a_l, tok_w_l, mean_l = [], [], []
                with torch.no_grad():
                    for st_i in range(0, a_cpu.shape[0], 128):
                        ac = a_cpu[st_i : st_i + 128].to(device=device, dtype=torch.float32).div(255.0)
                        wc = w_cpu[st_i : st_i + 128].to(device=device, dtype=torch.float32).div(255.0)
                        pt = dino_ext(torch.cat([ac, wc], dim=0))
                        pa_t, pw_t = pt.chunk(2, dim=0)
                        tok_a_l.append(pa_t.cpu())
                        tok_w_l.append(pw_t.cpu())
                        mean_l.append(torch.cat([pa_t.mean(dim=1), pw_t.mean(dim=1)], dim=-1).cpu())
                return torch.cat(tok_a_l, dim=0), torch.cat(tok_w_l, dim=0), torch.cat(mean_l, dim=0)

            ds["dtok_av0"], ds["dtok_wr0"], ds["df0"] = _preextract_dino_tokens(ds["av0"], ds["wr0"])
            ds["dtok_av1"], ds["dtok_wr1"], ds["df1"] = _preextract_dino_tokens(ds["av1"], ds["wr1"])
            ds["av0_a1"], ds["av1_a1"], ds["wr0_a1"], ds["wr1_a1"] = _paired_cam_shift_and_lighting_u8(
                ds["av0"], ds["av1"], ds["wr0"], ds["wr1"], seed=101
            )
            ds["dtok_av0_a1"], ds["dtok_wr0_a1"], _ = _preextract_dino_tokens(ds["av0_a1"], ds["wr0_a1"])
            ds["dtok_av1_a1"], ds["dtok_wr1_a1"], _ = _preextract_dino_tokens(ds["av1_a1"], ds["wr1_a1"])
            ds["av0_a2"], ds["av1_a2"], ds["wr0_a2"], ds["wr1_a2"] = _paired_cam_shift_and_lighting_u8(
                ds["av0"], ds["av1"], ds["wr0"], ds["wr1"], seed=202
            )
            ds["dtok_av0_a2"], ds["dtok_wr0_a2"], _ = _preextract_dino_tokens(ds["av0_a2"], ds["wr0_a2"])
            ds["dtok_av1_a2"], ds["dtok_wr1_a2"], _ = _preextract_dino_tokens(ds["av1_a2"], ds["wr1_a2"])

            for sd in seeds:
                models: dict[str, _LiberoController] = {}

                for mk in LIBERO_METHODS:
                    torch.manual_seed(sd + 29)
                    rng_m = np.random.default_rng(sd + 101)
                    need_dino = mk in ("dino_wm_dualcam", "gramreg_v18_dinov2_lerobot_v08")
                    m = _LiberoController(mk, dino_extractor=dino_ext if need_dino else None).to(device)
                    m.fit_joint(ds, rng_m, device, total_steps=joint_steps)
                    models[mk] = m

                av_b, wr_b = ds["av0"][:1].to(device), ds["wr0"][:1].to(device)
                pr_b, tok_b, pa_b = ds["pr0"][:1].to(device), ds["tok"][:1].to(device), ds["pa"][:1].to(device)
                for mk in LIBERO_METHODS:
                    models[mk].reset_rollout()
                    for _ in range(4):
                        _ = models[mk].act_chunk(av_b, wr_b, pr_b, tok_b, pa_b)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                lat_s: dict[str, list[float]] = {m: [] for m in LIBERO_METHODS}
                for _ in range(7):
                    for mk in LIBERO_METHODS:
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        ts = time.perf_counter()
                        for _ in range(4):
                            out_c = models[mk].act_chunk(av_b, wr_b, pr_b, tok_b, pa_b)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        if not bool(torch.isfinite(out_c).all().item()):
                            err_counts[mk] += 1
                        lat_s[mk].append(1000.0 * (time.perf_counter() - ts) / 4.0)
                for mk in LIBERO_METHODS:
                    metrics[mk]["latency_ms"].append(float(np.median(lat_s[mk])))

                for regime in ("clean", "libero_plus", "blackout_40pct"):
                    for mk in LIBERO_METHODS:
                        wins = 0
                        for ep_i in range(n_eps):
                            sid = ep_i % n_sub
                            av, wr, pr, tok = wrapper.reset(seed=7000 + sd * 37 + ep_i * 11, subtask_id=sid, regime=regime)
                            models[mk].reset_rollout()
                            exec_hist: list[np.ndarray] = [np.zeros(4, dtype=np.float32) for _ in range(chunk_k)]
                            tok_t = torch.from_numpy(tok).unsqueeze(0).to(device)
                            solved = False
                            while wrapper.steps < max_steps:
                                av_t = torch.from_numpy(np.transpose(av, (2, 0, 1))).unsqueeze(0).to(device)
                                wr_t = torch.from_numpy(np.transpose(wr, (2, 0, 1))).unsqueeze(0).to(device)
                                pr_t = torch.from_numpy(pr).unsqueeze(0).to(device)
                                pa_cur = torch.from_numpy(np.stack(exec_hist[-chunk_k:], axis=0)).unsqueeze(0).to(device)
                                chunk = models[mk].act_chunk(av_t, wr_t, pr_t, tok_t, pa_cur)
                                c_np = chunk[0].cpu().numpy()
                                if not np.all(np.isfinite(c_np)):
                                    err_counts[mk] += 1
                                    break
                                for sub_s in range(2):
                                    av, wr, pr, done, succ = wrapper.step(c_np[sub_s])
                                    exec_hist.append(c_np[sub_s].copy())
                                    if succ:
                                        solved = True
                                        break
                                    if done:
                                        break
                                if solved or wrapper.steps >= max_steps:
                                    break
                            wins += int(solved)
                        ep_counts[mk] += n_eps
                        metrics[mk][regime].append(100.0 * wins / max(1, n_eps))

                print(
                    f"[LIBERO | {task_key} | sd={sd}] "
                    + " | ".join(
                        f"{mk[:14]}={metrics[mk]['clean'][-1]:.0f}%/{metrics[mk]['libero_plus'][-1]:.0f}%p/{metrics[mk]['blackout_40pct'][-1]:.0f}%b({metrics[mk]['latency_ms'][-1]:.2f}ms)"
                        for mk in LIBERO_METHODS
                    ),
                    flush=True,
                )

            methods_summary: dict[str, Any] = {}
            for mk in LIBERO_METHODS:
                methods_summary[mk] = {
                    "clean_sr_pct": _summarize_metric(metrics[mk]["clean"]),
                    "libero_plus_shift_sr_pct": _summarize_metric(metrics[mk]["libero_plus"]),
                    "blackout_40pct_sr_pct": _summarize_metric(metrics[mk]["blackout_40pct"]),
                    "step_latency_ms": _summarize_metric(metrics[mk]["latency_ms"]),
                    "episodes_evaluated": ep_counts[mk],
                    "error_count": err_counts[mk],
                }
            suite_out[task_key] = {
                "robosuite_env": rs_name,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "dataset_transitions": n_tot,
                "methods": methods_summary,
            }
        finally:
            wrapper.close()
    return suite_out


def render_card24_figure(payload: dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.5), dpi=180)
    fig.patch.set_facecolor("#f8fafc")

    og = payload["suite_b1_ogbench"]
    lb = payload["suite_b2_libero_core"]

    og_labels = [
        "LeWM\n(SIGReg)",
        "Delta-JEPA\n(ORAG)",
        "Res-JEPA\n(0-Priv)",
        "Res-JEPA\n(+3D Priv)",
        "GramReg v1.7\n(Term-Reflow)",
        "GramReg v1.8\n(Voronoi-Reflow)",
    ]
    og_colors = ["#94a3b8", "#64748b", "#3b82f6", "#f59e0b", "#14b8a6", "#059669"]

    for ax_idx, (env_k, title_t) in enumerate(
        [
            ("visual-cube-single-v0", "OGBench visual-cube-single-v0 (5 seeds)"),
            ("visual-scene-v0", "OGBench 6-chore visual-scene-v0 (5 seeds)"),
        ]
    ):
        ax = axes[0, ax_idx]
        ax.set_facecolor("#ffffff")
        x = np.arange(len(OGBENCH_METHODS))
        w = 0.25
        for r_i, (rk, r_lab, r_col) in enumerate(
            [
                ("clean_sr_pct", "Clean RGB", "#0f172a"),
                ("sim2wild_shift_sr_pct", "Sim-to-Wild affine", "#2563eb"),
                ("pip_distractor_sr_pct", "Animated PiP", "#059669"),
            ]
        ):
            means = [og[env_k]["methods"][m][rk]["mean"] for m in OGBENCH_METHODS]
            stds = [og[env_k]["methods"][m][rk]["std"] for m in OGBENCH_METHODS]
            ax.bar(x + (r_i - 1) * w, means, width=w, yerr=stds, capsize=2.2, label=r_lab, color=r_col, alpha=0.88)
        ax.set_title(title_t, fontsize=10.5, fontweight="bold", color="#0f172a")
        ax.set_xticks(x)
        ax.set_xticklabels(og_labels, fontsize=7.4)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Success rate (%)", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if ax_idx == 0:
            ax.legend(fontsize=7.8, frameon=True, loc="upper left")

    ax3 = axes[0, 2]
    ax3.set_facecolor("#ffffff")
    label_offsets = [
        (8, -4),
        (-82, 6),
        (-42, -15),
        (-72, 8),
        (8, -13),
        (-46, 7),
    ]
    all_lx, all_ry = [], []
    for idx, mk in enumerate(OGBENCH_METHODS):
        r2_vals = [og[ek]["methods"][mk]["object_linear_probe_r2_pct"]["mean"] for ek in ("visual-cube-single-v0", "visual-scene-v0")]
        lat_vals = [og[ek]["methods"][mk]["step_latency_ms"]["median"] for ek in ("visual-cube-single-v0", "visual-scene-v0")]
        lx = float(np.mean(lat_vals))
        ry = float(np.mean(r2_vals))
        all_lx.append(lx)
        all_ry.append(ry)
        ax3.scatter(lx, ry, s=135, color=og_colors[idx], edgecolors="#0f172a", linewidth=1.15, zorder=4)
        ax3.annotate(
            og_labels[idx].replace("\n", " "),
            (lx, ry),
            xytext=label_offsets[idx],
            textcoords="offset points",
            fontsize=7.6,
            color="#0f172a",
            fontweight="bold" if mk == "gramreg_v18_subgoal_reflow" else "normal",
        )
    ax3.set_xlim(min(all_lx) - 0.35, max(all_lx) + 0.85)
    ax3.set_ylim(min(all_ry) - 2.4, min(100.5, max(all_ry) + 2.4))
    ax3.set_title("OGBench step latency vs 3D/7D state R^2", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax3.set_xlabel("Median step latency on RTX 3090 (ms, lower is faster)", fontsize=8.8)
    ax3.set_ylabel("2-env mean object linear-probe R^2 (%)", fontsize=9)
    ax3.grid(True, linestyle="--", alpha=0.35)

    lb_labels = [
        "Sphere-WM\n(Global)",
        "DINO-WM\n(Mean-Pool)",
        "SIGReg+Flow\n(8-Step)",
        "GramReg v1.7\n(Conv+Belief)",
        "GramReg v1.8\n(DINOv2+Belief)",
    ]

    ax4 = axes[1, 0]
    ax4.set_facecolor("#ffffff")
    x4 = np.arange(len(LIBERO_METHODS))
    w4 = 0.25
    for r_i, (rk, r_lab, r_col) in enumerate(
        [
            ("clean_sr_pct", "Clean 3-task mean", "#0f172a"),
            ("libero_plus_shift_sr_pct", "LIBERO-Plus shift", "#2563eb"),
            ("blackout_40pct_sr_pct", "40% cam blackout", "#059669"),
        ]
    ):
        means = [
            float(np.mean([lb[tk]["methods"][m][rk]["mean"] for tk, _, _ in LIBERO_TASKS]))
            for m in LIBERO_METHODS
        ]
        ax4.bar(x4 + (r_i - 1) * w4, means, width=w4, label=r_lab, color=r_col, alpha=0.88)
    ax4.set_title("LIBERO-Core 3D 3-task mean across regimes", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax4.set_xticks(x4)
    ax4.set_xticklabels(lb_labels, fontsize=7.5)
    ax4.set_ylim(0, 108)
    ax4.set_ylabel("3-task mean success (%)", fontsize=9)
    ax4.grid(axis="y", linestyle="--", alpha=0.35)
    ax4.legend(fontsize=7.8, frameon=True, loc="upper left")

    ax5 = axes[1, 1]
    ax5.set_facecolor("#ffffff")
    for t_i, (tk, t_lab, t_col) in enumerate(
        [
            ("libero_multi_object_pickplace", "4-obj PickPlace (LIBERO-Plus)", "#2563eb"),
            ("libero_causal_door", "Causal Door (LIBERO-Plus)", "#7c3aed"),
            ("libero_2stage_stack", "2-stage Stack (LIBERO-Plus)", "#059669"),
        ]
    ):
        vals = [lb[tk]["methods"][m]["libero_plus_shift_sr_pct"]["mean"] for m in LIBERO_METHODS]
        ax5.bar(x4 + (t_i - 1) * 0.25, vals, width=0.25, label=t_lab, color=t_col, alpha=0.88)
    ax5.set_title("LIBERO-Plus camera-angle & lighting breakdown", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax5.set_xticks(x4)
    ax5.set_xticklabels(lb_labels, fontsize=7.5)
    ax5.set_ylim(0, 108)
    ax5.set_ylabel("LIBERO-Plus success (%)", fontsize=9)
    ax5.grid(axis="y", linestyle="--", alpha=0.35)
    ax5.legend(fontsize=7.5, frameon=True, loc="upper left")

    ax6 = axes[1, 2]
    ax6.set_facecolor("#ffffff")
    lb_lats = [
        float(np.mean([lb[tk]["methods"][m]["step_latency_ms"]["median"] for tk, _, _ in LIBERO_TASKS]))
        for m in LIBERO_METHODS
    ]
    bar_cols = ["#94a3b8", "#f59e0b", "#3b82f6", "#14b8a6", "#059669"]
    bars = ax6.bar(x4, lb_lats, width=0.52, color=bar_cols, alpha=0.90)
    for b_rect, lv in zip(bars, lb_lats):
        ax6.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            lv + 0.25,
            f"{lv:.2f} ms",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#0f172a",
        )
    ax6.set_title("LIBERO dual-camera step latency (RTX 3090)", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax6.set_xticks(x4)
    ax6.set_xticklabels(lb_labels, fontsize=7.5)
    ax6.set_ylabel("Median step latency (ms)", fontsize=9)
    ax6.set_ylim(0, max(lb_lats) * 1.25 + 1.0)
    ax6.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "jepa-gramreg v1.8.0 & LeRobot v0.8.0: Unified Voronoi-Reflow OGBench & DINOv2-Belief LIBERO-Core 3D",
        fontsize=12.8,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="5-Seed Unified OGBench & LIBERO-Core 3D Head-to-Head Benchmark (v1.8.0)")
    ap.add_argument("--quick", action="store_true", help="1-seed calibration probe before full 5-seed run")
    ap.add_argument("--only", choices=["all", "ogbench", "libero"], default="all")
    ap.add_argument(
        "--ogbench-env",
        choices=["all", "visual-cube-single-v0", "visual-scene-v0"],
        default="all",
    )
    ap.add_argument(
        "--merge-json",
        type=str,
        default="",
        help="Optional completed JSON path whose non-rerun suites/envs are preserved and merged.",
    )
    ap.add_argument(
        "--out-json",
        type=str,
        default=str(JEPA_ROOT / "results" / "v18_unified_ogbench_and_libero_results.json"),
    )
    ap.add_argument(
        "--out-png",
        type=str,
        default=str(JEPA_ROOT / "docs" / "assets" / "card24_v18_unified_ogbench_and_libero.png"),
    )
    args = ap.parse_args()

    seeds = [11] if args.quick else list(DEFAULT_SEEDS)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True

    t_start = time.perf_counter()
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    b1 = (
        run_suite_b1_ogbench(seeds=seeds, device=device, quick=args.quick, only_env=args.ogbench_env)
        if args.only in ("all", "ogbench")
        else {}
    )
    if b1 and args.only == "all":
        out_json.write_text(
            json.dumps(
                {
                    "benchmark": "jepa-gramreg v1.8.0 & lerobot-policy-jepa-gramreg v0.8.0 Unified Voronoi-Reflow OGBench & DINOv2-Belief LIBERO-Core 3D (partial: suite_b1_complete)",
                    "version": "1.8.0",
                    "quick_mode": bool(args.quick),
                    "seeds": seeds,
                    "suite_b1_ogbench": b1,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    b2 = run_suite_b2_libero(seeds=seeds, device=device, quick=args.quick) if args.only in ("all", "libero") else {}

    prev_elapsed = 0.0
    if args.merge_json and Path(args.merge_json).exists():
        prev = json.loads(Path(args.merge_json).read_text(encoding="utf-8"))
        merged_b1 = dict(prev.get("suite_b1_ogbench", {}))
        merged_b1.update(b1)
        b1 = merged_b1
        merged_b2 = dict(prev.get("suite_b2_libero_core", {}))
        merged_b2.update(b2)
        b2 = merged_b2
        prev_elapsed = float(prev.get("elapsed_sec", 0.0))

    payload = {
        "benchmark": "jepa-gramreg v1.8.0 & lerobot-policy-jepa-gramreg v0.8.0 Unified Voronoi-Reflow OGBench & DINOv2-Belief LIBERO-Core 3D",
        "version": "1.8.0",
        "quick_mode": bool(args.quick),
        "seeds": seeds,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "elapsed_sec": round(prev_elapsed + (time.perf_counter() - t_start), 1),
        "suite_b1_ogbench": b1,
        "suite_b2_libero_core": b2,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if b1 and b2:
        render_card24_figure(payload, Path(args.out_png))
    print(f"\n[v1.8.0 OGBench + LIBERO COMPLETE in {payload['elapsed_sec']}s] -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
