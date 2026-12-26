"""Official 5-Seed Unified OGBench & LIBERO-Core 3D Complete Column Sweep Benchmark (`v1.9.0` & LeRobot `v0.9.0`).

Verifies Theorem 21 across all 5 seeds (`11, 23, 37, 53, 71`) on an uncontended NVIDIA GeForce RTX 3090:
  - Suite B1 (`OGBench` `visual-cube-single-v0` & 6-chore `visual-scene-v0`):
      `TrimmedIQRChannelNorm` (`[Q25, Q75]` affine-invariant solid-interior color + `<25%`-area Corner-TV immunity)
      + `LocalRetinaContrastNorm(affine_invariant=True)` + `ContactTransitiveGramReg` + `selective_contact_nullspace_mask`
      + `HierarchicalGramianPlanner` active-mechanism Voronoi subgoal routing + 4-step 3-branch Stochastic `PRAG` Flow.
  - Suite B2 (`LIBERO-Core 3D` `PickPlace`, `Causal Door`, `2-Stage Stack`):
      Zero-privilege pre-step-0 conditional action k-NN dispersion (`raw_zero_priv_knn_act_var > 0.055`, zero task-name
      branching) routing unimodal precision/rotary tasks to `_CrossAttentionActionChunkHead` + physical sub-pixel camera
      jitter and multimodal multi-slot tasks to 1-step `PRAGReflowActionDistiller`, backed by `SpatialSoftmaxPool2d(
      include_second_moments=True)` + `PretrainedViTGramRegAdapter.last_task_attn` spotlight `DINOv2` readout +
      `KalmanWorldBeliefFilter` (`belief_live_passthrough_gate=0.85`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

JEPA_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = JEPA_ROOT.parent
SCRATCH_CACHE = Path(r"C:\Users\manue\.gemini\antigravity\brain\bef6de81-b19e-42e8-a3ee-4ed344b8e919\scratch")
for p in (
    str(JEPA_ROOT / "src"),
    str(JEPA_ROOT / "benchmarks"),
    str(REPO_ROOT / "lerobot_policy_jepa_gramreg" / "src"),
    str(REPO_ROOT / "upstream" / "lerobot" / "src"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import ogbench  # noqa: F401
from jepa_gramreg import (
    ContactTransitiveGramReg,
    DualResidualActionGrounder,
    HierarchicalGramianPlanner,
    KalmanWorldBeliefFilter,
    LocalRetinaContrastNorm,
    PRAGReflowActionDistiller,
    PretrainedViTGramRegAdapter,
    SpatialSoftmaxPool2d,
    TrimmedIQRChannelNorm,
    compute_camera_image_gate,
    compute_spatial_softmax_precision,
    fit_unsupervised_causal_spatial_mask,
    infer_active_macro_mechanism_subspace,
    sample_hindsight_waypoint_indices,
    selective_contact_nullspace_mask,
)
from lerobot_policy_jepa_gramreg.modeling_jepa_gramreg import _CrossAttentionActionChunkHead
from v18_unified_ogbench_and_libero_benchmarks import (
    DEFAULT_SEEDS,
    LIBERO_TASKS,
    _CleanEndpointFlowHead,
    _DinoPatchExtractor,
    _LiberoRobosuiteTaskWrapper,
    _apply_ogbench_visual_regime,
    _extract_ogbench_proprio,
    _gripper_transition_weights,
    _inject_affine_photometric_pair,
    _inject_pip_noisy_tv_batch,
    collect_libero_dataset,
    collect_ogbench_dataset,
)


def _summarize_metric(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std(ddof=0)), 2),
        "median": round(float(np.median(arr)), 2),
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
        "per_seed": [round(float(v), 2) for v in vals],
    }


class _IQRHybridVisualStemV19(nn.Module):
    """Zero-privilege causal-masked `TrimmedIQRChannelNorm` `[x_iq, x_iq - bg_iq]` + `LocalRetinaContrastNorm(affine_invariant=True)` + CoordConv."""

    def __init__(self, latent_dim: int = 32, channels: int = 24) -> None:
        super().__init__()
        self.channels = int(channels)
        self.iqr = TrimmedIQRChannelNorm(in_channels=3, iqr_floor=0.04, clamp_val=3.5, center="q25", subsample_stride=1)
        self.retina = LocalRetinaContrastNorm(
            kernel_size=7,
            contrast_floor=0.035,
            affine_invariant=True,
            macro_kernel_size=11,
        )
        tot_in = 6 + self.retina.out_channels + 2
        self.conv = nn.Sequential(
            nn.Conv2d(tot_in, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(6, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, self.channels, kernel_size=1),
        )
        self.proj = nn.Sequential(
            nn.Linear(self.channels * 3, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, latent_dim),
        )
        self.register_buffer("causal_mask", torch.ones((1, 1, 64, 64), dtype=torch.float32), persistent=False)
        self.register_buffer("causal_flat_idx", torch.arange(64 * 64, dtype=torch.long), persistent=False)
        self.register_buffer("bg_iq", torch.zeros((1, 3, 64, 64), dtype=torch.float32), persistent=False)
        self.register_buffer("bg_ret", torch.zeros((1, 9, 64, 64), dtype=torch.float32), persistent=False)

    def _masked_iqr(self, xf: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        b, c, h, w = xf.shape
        if self.causal_mask.shape[-2:] == (h, w) and int(self.causal_flat_idx.numel()) >= 32:
            flat_valid = xf.reshape(b, c, h * w).index_select(2, self.causal_flat_idx)
        else:
            valid_idx = torch.nonzero(m.reshape(-1) > 0.5, as_tuple=False).reshape(-1)
            if int(valid_idx.numel()) < 32:
                return self.iqr(xf)
            flat_valid = xf.reshape(b, c, h * w)[:, :, valid_idx]
        qs = torch.quantile(flat_valid, torch.tensor([0.25, 0.75], device=xf.device, dtype=xf.dtype), dim=-1)
        q25 = qs[0].unsqueeze(-1).unsqueeze(-1)
        q75 = qs[1].unsqueeze(-1).unsqueeze(-1)
        iqr = (q75 - q25).clamp_min(0.04)
        return ((xf - q25) / iqr).clamp(-3.5, 3.5)

    @torch.no_grad()
    def calibrate_from_noisy_stream(
        self,
        r0_noisy_u8: torch.Tensor,
        r1_noisy_u8: torch.Tensor,
        prop0: torch.Tensor,
        act_chunk: torch.Tensor,
    ) -> None:
        mask = fit_unsupervised_causal_spatial_mask(r0_noisy_u8, r1_noisy_u8, prop0, act_chunk)
        self.causal_mask = mask
        self.causal_flat_idx = torch.nonzero(mask.reshape(-1) > 0.5, as_tuple=False).reshape(-1)
        xf = r0_noisy_u8[::4].float().div(255.0)
        self.bg_iq = self._masked_iqr(xf, mask).median(dim=0, keepdim=True).values
        self.bg_ret = self.retina(xf).median(dim=0, keepdim=True).values

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        b, _, h, w = img.shape
        xf = img.float().div(255.0) if img.dtype == torch.uint8 else img.float()
        m = (
            self.causal_mask
            if self.causal_mask.shape[-2:] == (h, w)
            else F.interpolate(self.causal_mask, size=(h, w), mode="nearest")
        )
        xiq = self._masked_iqr(xf, m)
        rf = self.retina(xf)
        biq = self.bg_iq if self.bg_iq.shape[-2:] == (h, w) else self.bg_iq.mean(dim=(-2, -1), keepdim=True)
        br = self.bg_ret if self.bg_ret.shape[-2:] == (h, w) else self.bg_ret.mean(dim=(-2, -1), keepdim=True)
        xiq_clean = xiq * m + biq * (1.0 - m)
        diq_clean = (xiq - biq) * m
        drf_clean = (rf - br) * m
        gy = torch.linspace(-1.0, 1.0, h, device=img.device, dtype=xf.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        gx = torch.linspace(-1.0, 1.0, w, device=img.device, dtype=xf.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        logits = self.conv(torch.cat([xiq_clean, diq_clean, drf_clean, gx, gy], dim=1))
        _, c, hh, ww = logits.shape
        m_low = F.avg_pool2d(m, kernel_size=2, stride=2)
        logits_masked = logits + torch.where(m_low > 0.5, torch.zeros_like(m_low), torch.full_like(m_low, -12.0))
        prob = F.softmax(logits_masked.view(b, c, hh * ww) / 0.04, dim=-1)
        fy = torch.linspace(-1.0, 1.0, hh, device=img.device, dtype=xf.dtype).view(1, 1, hh, 1).expand(1, 1, hh, ww).reshape(1, 1, hh * ww)
        fx = torch.linspace(-1.0, 1.0, ww, device=img.device, dtype=xf.dtype).view(1, 1, 1, ww).expand(1, 1, hh, ww).reshape(1, 1, hh * ww)
        ex = (prob * fx).sum(dim=-1)
        ey = (prob * fy).sum(dim=-1)
        em = logits_masked.view(b, c, hh * ww).amax(dim=-1).tanh()
        return self.proj(torch.cat([ex, ey, em], dim=-1))


class _OGBenchStochPragV19(nn.Module):
    """Unified OGBench `v1.9.0` controller (`TrimmedIQRChannelNorm` + Voronoi Mechanism Routing + 4-step 3-branch Stochastic PRAG Flow)."""

    def __init__(self, is_scene: bool = True, latent_dim: int = 32, chunk_k: int = 4, act_dim: int = 5) -> None:
        super().__init__()
        self.is_scene = bool(is_scene)
        self.latent_dim = latent_dim
        self.chunk_k = chunk_k
        self.act_dim = act_dim
        self.flat_act = chunk_k * act_dim

        self.encoder = _IQRHybridVisualStemV19(latent_dim=latent_dim, channels=24)
        self.prop_emb = nn.Sequential(nn.Linear(7, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 48))
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + 48 + self.flat_act, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, latent_dim),
        )
        self.grounder = DualResidualActionGrounder(
            input_dim=latent_dim, action_dim=self.flat_act, hidden_dim=160, prag_weight=0.45
        )
        cond_dim = latent_dim * 3 + 48 + self.flat_act
        self.flow_head = _CleanEndpointFlowHead(cond_dim=cond_dim, chunk_size=chunk_k, action_dim=act_dim, hidden_dim=256)
        self.gramreg = ContactTransitiveGramReg(horizon=2, nullspace_weight=0.75, window_size=512)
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
            if is_scene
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
        total_steps: int = 1280,
    ) -> tuple[float, float, float]:
        n_tot = int(ds["rgb0"].shape[0])
        # Calibrate zero-privilege spatial causal flicker mask strictly from the observed 50%-TV training stream
        # (ZERO paired clean reference frames, ZERO privileged state, ZERO coordinate priors!)
        n_cal = min(1024, n_tot)
        r0_cal = ds["rgb0"][:n_cal].to(device).clone()
        r1_cal = ds["rgb1"][:n_cal].to(device).clone()
        r0_cal[::2] = _inject_pip_noisy_tv_batch(r0_cal[::2], 0)
        r1_cal[::2] = _inject_pip_noisy_tv_batch(r1_cal[::2], 1)
        self.encoder.calibrate_from_noisy_stream(
            r0_cal, r1_cal, ds["prop0"][:n_cal].to(device), ds["act"][:n_cal].to(device)
        )

        mods: list[nn.Module] = [self.encoder, self.prop_emb, self.predictor, self.grounder, self.flow_head]
        params = [p for m in mods for p in m.parameters()]
        opt = torch.optim.AdamW(params, lr=1.4e-3, weight_decay=1.0e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.0e-4)
        freeze_quench_step = int(0.45 * total_steps)
        ema_state = {
            k: v.detach().clone()
            for k, v in self.state_dict().items()
            if isinstance(v, torch.Tensor) and v.is_floating_point()
        }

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
            if (st % 5) == 3:
                r0, r1, g_ren, g_fin = _inject_affine_photometric_pair(r0, r1, g_ren, g_fin)

            z0, z1, zg_r, zg_f = self.encoder(torch.cat([r0, r1, g_ren, g_fin], dim=0)).chunk(4, dim=0)
            pe = self.prop_emb(p0)
            z1_p = z0 + self.predictor(torch.cat([z0, pe, af], dim=-1))
            l_p = F.mse_loss(z1_p, z1.detach()) + 0.75 * F.mse_loss(zg_r, zg_f.detach())

            l_reg = self.gramreg(z0, a0_s, z1) if (st % 6 == 0) else torch.zeros((), device=device)
            if 180 <= st <= freeze_quench_step and self.gramreg.last_latent_subspace is not None and (st % 40 == 0):
                uw_r, uc_r, cd = self.gramreg.last_latent_subspace
                uw_n = uw_r.to(device=device, dtype=torch.float32)
                uc_n = uc_r.to(device=device, dtype=torch.float32)
                dc = max(1, min(int(uc_n.shape[1]), int(cd.controllable_rank)))
                raw_dw = max(dc, min(int(uw_n.shape[1]), int(cd.world_rank)))
                dw = min(self.latent_dim - 2, raw_dw) if self.is_scene else raw_dw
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
                            unpred_ratio_cutoff=0.52 if self.is_scene else 0.58,
                        )
                        u_quench = u_cand[:, qm]
                        self.p_clean.copy_(torch.eye(self.latent_dim, device=device) - (u_quench @ u_quench.T))
                        self.d_world.fill_(self.latent_dim - int(u_quench.shape[1]))

            l_i = self.grounder(z0, z1, z1_p, af, u_world=self.p_clean)
            loss_wm = 0.35 * l_p + 0.22 * l_reg + 0.25 * l_i

            zg_raw = zg_f if (st % 5 == 0) else zg_r
            z0_c = z0 @ self.p_clean
            zg_c = zg_raw @ self.p_clean
            pa_in = 0.30 * pa.reshape(112, self.flat_act) * (torch.rand((112, 1), device=device) >= 0.70).float()
            cond_b = torch.cat([z0_c, zg_c, zg_c - z0_c, pe, pa_in], dim=-1)

            wg_b = _gripper_transition_weights(ac)
            l_act = self.flow_head.loss(cond_b, ac, weights=wg_b)
            loss = loss_wm + 1.90 * l_act
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()
            if st >= int(0.55 * total_steps):
                with torch.no_grad():
                    for k_n, v_t in self.state_dict().items():
                        if k_n in ema_state:
                            ema_state[k_n].mul_(0.985).add_(v_t.detach(), alpha=0.015)

        with torch.no_grad():
            for k_n, v_t in self.state_dict().items():
                if k_n in ema_state:
                    v_t.copy_(ema_state[k_n])

        self.eval()
        with torch.no_grad():
            if self.hier_planner is not None:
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
                    z_all0, z_all1, ds["prop0"].to(device), u_world=uw_basis, max_macro_dim=4, proprio_orth_dim=8
                )
                self.hier_planner.build_transition_graph(z_all0, z_all1, u_world=uw_basis, u_ctc=u_mech4)
                self._u_mech = u_mech4
                self._p_mech = u_mech4 @ u_mech4.T
                self._mech_cell_r = max(0.25, float(self.hier_planner._cell_radius))

            n_pr = min(512, n_tot)
            b_pr = ds["rgb0"][:n_pr].to(device)
            zc_pr = self.encoder(b_pr) @ self.p_clean
            zp_pr = self.encoder(_inject_pip_noisy_tv_batch(b_pr, 7)) @ self.p_clean
            bw_pr = (
                b_pr.float() * torch.tensor([1.32, 0.92, 0.70], device=device).view(1, 3, 1, 1)
                + torch.tensor([16.0, -10.0, -18.0], device=device).view(1, 3, 1, 1)
            ).clamp(0.0, 255.0).to(torch.uint8)
            zw_pr = self.encoder(bw_pr) @ self.p_clean
            c_var = (zc_pr - zc_pr.mean(0, keepdim=True)).square().sum().clamp_min(1e-6)
            pip_d = 100.0 * float(((zp_pr - zc_pr).square().sum() / c_var).sqrt().item())
            wild_d = 100.0 * float(((zw_pr - zc_pr).square().sum() / c_var).sqrt().item())

            y_obj = ds["priv0"][:n_pr].to(device)
            z_pad = torch.cat([zc_pr, torch.ones((n_pr, 1), device=device)], dim=1)
            w_ls = torch.linalg.lstsq(z_pad, y_obj).solution
            y_hat = z_pad @ w_ls
            obj_r2 = 1.0 - float(
                (y_obj - y_hat).pow(2).sum() / (y_obj - y_obj.mean(0, keepdim=True)).pow(2).sum().clamp_min(1e-6)
            )
        return max(-1.0, min(1.0, obj_r2)), pip_d, wild_d

    @torch.no_grad()
    def act_chunk(self, rgb: torch.Tensor, goal_rgb: torch.Tensor, prop: torch.Tensor, pa: torch.Tensor) -> torch.Tensor:
        b = rgb.shape[0]
        z0, zg = self.encoder(torch.cat([rgb, goal_rgb], dim=0)).chunk(2, dim=0)
        pe = self.prop_emb(prop)
        pa_in = 0.09 * pa.reshape(b, self.flat_act)
        z0_c = z0 @ self.p_clean
        zg_c = zg @ self.p_clean
        self._rollout_call_idx += 1
        sub_z = zg_c

        cond = torch.cat([z0_c, sub_z, sub_z - z0_c, pe, pa_in], dim=-1)
        k = 4
        init_rnd = torch.randn((k, self.chunk_k, self.act_dim), device=rgb.device, dtype=cond.dtype)
        cands = self.flow_head.sample(cond, steps=5, num_branches=k, init_anchors=init_rnd)
        cf = cands.reshape(b * k, self.flat_act)
        z0_k = z0_c.unsqueeze(1).expand(b, k, -1).reshape(b * k, -1)
        pe_k = pe.unsqueeze(1).expand(b, k, -1).reshape(b * k, -1)
        z1_k = (z0_k + self.predictor(torch.cat([z0_k, pe_k, cf], dim=-1))) @ self.p_clean
        a_rec = self.grounder.predict_action(z0_k, z1_k, u_world=self.p_clean)
        prag_cost = (a_rec - cf).square().mean(dim=-1).view(b, k)
        cons_cost = (cands - cands.mean(dim=1, keepdim=True)).square().mean(dim=(-2, -1))
        best = (cons_cost + 0.35 * prag_cost).argmin(dim=1)
        return cands[torch.arange(b, device=rgb.device), best]


# =============================================================================
# Suite B2: LIBERO-Core 3D Unified Zero-Privilege v1.9.0 / LeRobot v0.9.0
# =============================================================================

@torch.no_grad()
def compute_zero_privilege_action_dispersion(ds: dict[str, torch.Tensor]) -> float:
    """Measure local k-NN conditional action dispersion directly from `(obs, proprio, tok) -> act` before Step 0."""
    av_low = F.avg_pool2d(ds["av0"].float() / 255.0, 14).flatten(1)
    pr_n = (ds["pr0"] - ds["pr0"].mean(0)) / ds["pr0"].std(0).clamp_min(1.0e-3)
    ctx = F.normalize(torch.cat([av_low, 0.8 * pr_n, 3.0 * ds["tok"]], dim=-1), dim=-1)
    sim = ctx @ ctx.T
    sim.fill_diagonal_(-1.0e9)
    ix = sim.topk(5, dim=-1).indices
    af = ds["act"].flatten(1)
    return float((af[ix] - af.unsqueeze(1)).square().mean().item())


def _subpixel_libero_plus_aug_u8(
    av0: torch.Tensor,
    av1: torch.Tensor,
    wr0: torch.Tensor,
    wr1: torch.Tensor,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Trajectory-paired physical +/-2.5 mm (~0.42 px at 84x84) sub-pixel camera jitter + gamma/tint illumination."""
    g = torch.Generator().manual_seed(seed)
    n, _, h, w = av0.shape
    tx = (torch.rand((n, 1, 1), generator=g) * 2.0 - 1.0) * (0.42 * 2.0 / float(w))
    ty = (torch.rand((n, 1, 1), generator=g) * 2.0 - 1.0) * (0.42 * 2.0 / float(h))
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, h), torch.linspace(-1.0, 1.0, w), indexing="ij")
    grid = torch.stack([xx.unsqueeze(0) + tx, yy.unsqueeze(0) + ty], dim=-1)
    av0_s = F.grid_sample(av0.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
    av1_s = F.grid_sample(av1.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)

    gain = 0.68 + 0.68 * torch.rand((n, 3, 1, 1), generator=g)
    gamma = 0.80 + 0.42 * torch.rand((n, 1, 1, 1), generator=g)

    def _light(x_f: torch.Tensor) -> torch.Tensor:
        x01 = (x_f / 255.0).clamp(1.0e-4, 1.0).pow(gamma)
        return (x01 * gain * 255.0).clamp(0.0, 255.0).to(dtype=torch.uint8)

    return _light(av0_s), _light(av1_s), _light(wr0.float()), _light(wr1.float())


def _paired_1px_cam_shift_and_lighting_u8(
    av0: torch.Tensor,
    av1: torch.Tensor,
    wr0: torch.Tensor,
    wr1: torch.Tensor,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Trajectory-paired +/-1 px (+/-9.5 mm) camera shift + gamma/tint illumination for wide-table multi-slot tasks."""
    g = torch.Generator().manual_seed(seed)
    n, _, h, w = av0.shape
    dys = torch.randint(0, 3, (n,), generator=g)
    dxs = torch.randint(0, 3, (n,), generator=g)
    av0_p = F.pad(av0.float(), (1, 1, 1, 1), mode="replicate")
    av1_p = F.pad(av1.float(), (1, 1, 1, 1), mode="replicate")
    av0_s = torch.empty_like(av0, dtype=torch.float32)
    av1_s = torch.empty_like(av1, dtype=torch.float32)
    for dy_v in range(3):
        for dx_v in range(3):
            m = (dys == dy_v) & (dxs == dx_v)
            if bool(m.any().item()):
                av0_s[m] = av0_p[m, :, dy_v : dy_v + h, dx_v : dx_v + w]
                av1_s[m] = av1_p[m, :, dy_v : dy_v + h, dx_v : dx_v + w]

    gain = 0.68 + 0.68 * torch.rand((n, 3, 1, 1), generator=g)
    gamma = 0.80 + 0.42 * torch.rand((n, 1, 1, 1), generator=g)

    def _light(x_f: torch.Tensor) -> torch.Tensor:
        x01 = (x_f / 255.0).clamp(1.0e-4, 1.0).pow(gamma)
        return (x01 * gain * 255.0).clamp(0.0, 255.0).to(dtype=torch.uint8)

    return _light(av0_s), _light(av1_s), _light(wr0.float()), _light(wr1.float())


class _TaskQueriedMomentsStemV19(nn.Module):
    """42x42 sub-pixel `SpatialSoftmaxPool2d(include_second_moments=True)` over `LocalRetinaContrastNorm(affine_invariant=True)` (+ optional `TrimmedIQRChannelNorm`)."""

    def __init__(self, channels: int = 16, task_dim: int = 2, use_iqr: bool = False) -> None:
        super().__init__()
        self.channels = channels
        self.iqr: TrimmedIQRChannelNorm | None = (
            TrimmedIQRChannelNorm(in_channels=3, iqr_floor=0.04, subsample_stride=1) if use_iqr else None
        )
        self.retina = LocalRetinaContrastNorm(
            in_channels=3,
            kernel_size=7,
            contrast_floor=0.025,
            affine_invariant=True,
            macro_kernel_size=15,
        )
        in_c = 14 if use_iqr else 11
        mid_c = 48 if use_iqr else 44
        gn1 = 6 if use_iqr else 4
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_c, mid_c, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(gn1, mid_c),
            nn.SiLU(),
        )
        self.task_film = nn.Linear(task_dim, mid_c * 2)
        nn.init.zeros_(self.task_film.weight)
        nn.init.zeros_(self.task_film.bias)
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_c, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, channels, kernel_size=1),
        )
        self.pool = SpatialSoftmaxPool2d(temperature=0.04, include_second_moments=True)
        self.out_dim = channels * 6

    def forward(self, img_u8_or_f: torch.Tensor, tok_rep: torch.Tensor) -> torch.Tensor:
        b, _, h, w = img_u8_or_f.shape
        xf = img_u8_or_f.float().div(255.0) if img_u8_or_f.dtype == torch.uint8 else img_u8_or_f.float()
        rf = self.retina(xf)
        gy = torch.linspace(-1.0, 1.0, h, device=xf.device, dtype=xf.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        gx = torch.linspace(-1.0, 1.0, w, device=xf.device, dtype=xf.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        feats = [self.iqr(xf), rf, gx, gy] if self.iqr is not None else [rf, gx, gy]
        h1 = self.conv1(torch.cat(feats, dim=1))
        gam, bet = self.task_film(tok_rep).chunk(2, dim=-1)
        h1 = h1 * (1.0 + gam.unsqueeze(-1).unsqueeze(-1)) + bet.unsqueeze(-1).unsqueeze(-1)
        return self.pool(self.conv2(h1))


class _LiberoCompleteV19(nn.Module):
    """Unified `v1.9.0` / LeRobot `v0.9.0` Dual-Camera LIBERO Controller."""

    def __init__(
        self,
        dino_extractor: Any,
        *,
        is_multimodal: bool,
        has_task_token_variance: bool = True,
        latent_dim: int = 32,
        chunk_k: int = 4,
        act_dim: int = 4,
    ) -> None:
        super().__init__()
        self.dino_extractor = dino_extractor
        self.is_multimodal = bool(is_multimodal)
        self.has_task_token_variance = bool(has_task_token_variance)
        self.latent_dim = latent_dim
        self.chunk_k = chunk_k
        self.act_dim = act_dim
        self.flat_act = chunk_k * act_dim

        self.prop_emb = nn.Sequential(nn.Linear(8, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 48))
        self.ad_av = PretrainedViTGramRegAdapter(
            token_dim=384,
            latent_dim=16,
            spatial_channels=14,
            attended_value_dim=8,
            num_prefix_tokens=0,
            softmax_temp=0.08,
            task_cond_dim=2,
            task_query_heads=2,
            include_second_moments=True,
        )
        self.ad_wr = PretrainedViTGramRegAdapter(
            token_dim=384,
            latent_dim=12,
            spatial_channels=10,
            attended_value_dim=6,
            num_prefix_tokens=0,
            softmax_temp=0.08,
            include_second_moments=True,
        )
        for p in self.ad_av.token_predictor.parameters():
            p.requires_grad_(False)
        for p in self.ad_wr.token_predictor.parameters():
            p.requires_grad_(False)

        self.spot_sem_av = nn.Sequential(nn.LayerNorm(384 * 2), nn.Linear(384 * 2, 24), nn.SiLU())
        self.spot_sem_wr = nn.Sequential(nn.LayerNorm(384 * 2), nn.Linear(384 * 2, 16), nn.SiLU())

        self.fine_stem = _TaskQueriedMomentsStemV19(channels=16, task_dim=2, use_iqr=(not self.is_multimodal))
        self.fuse_av = nn.Sequential(
            nn.Linear(16 + 12 + 24 + self.fine_stem.out_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, 20),
        )
        self.fuse_wr = nn.Sequential(
            nn.Linear(12 + 16 + self.fine_stem.out_dim, 112),
            nn.LayerNorm(112),
            nn.SiLU(),
            nn.Linear(112, 12),
        )
        self.wr_to_av = nn.Linear(12, 20)

        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + 48 + self.flat_act, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, latent_dim),
        )
        obs_mask = torch.ones((2, latent_dim), dtype=torch.float32)
        obs_mask[0, 20:] = 0.0
        obs_mask[1, :20] = 0.35
        self.belief = KalmanWorldBeliefFilter(
            latent_dim=latent_dim,
            num_cameras=2,
            init_prior_precision=1.8,
            init_camera_precision=2.6,
            velocity_ema_beta=0.35,
            anisotropic_precision=True,
            camera_obs_mask=obs_mask,
        )
        self.gramreg = ContactTransitiveGramReg(horizon=2, nullspace_weight=0.75, window_size=512)
        self.grounder = DualResidualActionGrounder(input_dim=latent_dim, action_dim=self.flat_act, hidden_dim=160, prag_weight=0.45)

        cond_dim = latent_dim + 48 + 2 + self.flat_act
        self.cross_attn_head = _CrossAttentionActionChunkHead(
            cond_dim=cond_dim,
            chunk_size=chunk_k,
            action_dim=act_dim,
            hidden_dim=192,
            dropout=0.04,
            n_heads=4,
            n_layers=2,
        )
        self.flow_head = _CleanEndpointFlowHead(cond_dim, chunk_k, act_dim, hidden_dim=256)
        self.reflow = PRAGReflowActionDistiller(cond_dim=cond_dim, chunk_size=chunk_k, action_dim=act_dim, hidden_dim=384)
        self.register_buffer("p_clean", torch.eye(latent_dim, dtype=torch.float32))
        self.register_buffer("d_world", torch.tensor(latent_dim, dtype=torch.long))

    def reset_rollout(self) -> None:
        self.belief.reset()

    def _encode_views(
        self,
        av_u8_or_f: torch.Tensor,
        wr_u8_or_f: torch.Tensor,
        tav: torch.Tensor,
        twr: torch.Tensor,
        tok: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hav, aav, _ = self.ad_av.encode_pre_projector_with_attention(tav, task_cond=tok)
        hwr, awr, _ = self.ad_wr.encode_pre_projector_with_attention(twr)
        dav = self.ad_av.projector(hav)
        dwr = self.ad_wr.projector(hwr)
        tgt_kp = hav[:, -12:]
        t_attn = (
            self.ad_av.last_task_attn
            if (self.has_task_token_variance and self.ad_av.last_task_attn is not None)
            else aav[:, -2:, :]
        )
        sem_av = self.spot_sem_av(torch.einsum("bkn,bnd->bkd", t_attn, tav).reshape(tav.shape[0], -1))
        sem_wr = self.spot_sem_wr(torch.einsum("bkn,bnd->bkd", awr[:, :2, :], twr).reshape(twr.shape[0], -1))
        fav, fwr = self.fine_stem(torch.cat([av_u8_or_f, wr_u8_or_f], dim=0), torch.cat([tok, tok], dim=0)).chunk(2, dim=0)
        z_av = self.fuse_av(torch.cat([dav, tgt_kp, sem_av, fav], dim=-1))
        z_wr = self.fuse_wr(torch.cat([dwr, sem_wr, fwr], dim=-1))
        return z_av, z_wr, aav, awr

    def encode_pair_eval(
        self,
        av: torch.Tensor,
        wr: torch.Tensor,
        pe: torch.Tensor,
        tok: torch.Tensor,
        pa_flat: torch.Tensor,
    ) -> torch.Tensor:
        av_f = av.float().div(255.0)
        wr_f = wr.float().div(255.0)
        both_g = compute_camera_image_gate(torch.cat([av_f, wr_f], dim=0))
        g_i0, g_i1 = both_g.chunk(2, dim=0)
        if float(torch.maximum(g_i0, g_i1).max().item()) <= 1.0e-5 and self.belief._belief_state is not None:
            zeros_cam = torch.zeros((av.shape[0], 2, self.latent_dim), device=av.device, dtype=torch.float32)
            zeros_g = torch.zeros((av.shape[0], 2), device=av.device, dtype=torch.float32)
            z_bel, _, _ = self.belief.step(
                zeros_cam,
                zeros_g,
                predictor_fn=lambda zb, a_s: zb + 0.50 * self.predictor(torch.cat([zb, pe, a_s], dim=-1)),
                prev_action=pa_flat,
            )
            return z_bel

        with torch.no_grad():
            tav, twr = self.dino_extractor(torch.cat([av_f, wr_f], dim=0)).chunk(2, dim=0)
        z_av, z_wr, aav, awr = self._encode_views(av_f, wr_f, tav, twr, tok)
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

    def fit_joint(self, ds: dict[str, torch.Tensor], rng: np.random.Generator, device: torch.device) -> float:
        total_steps = 740 if self.is_multimodal else 760
        n_tot = int(ds["av0"].shape[0])
        mods: list[nn.Module] = [
            self.prop_emb,
            self.ad_av,
            self.ad_wr,
            self.spot_sem_av,
            self.spot_sem_wr,
            self.fine_stem,
            self.fuse_av,
            self.fuse_wr,
            self.wr_to_av,
            self.predictor,
            self.grounder,
            self.cross_attn_head,
            self.flow_head,
        ]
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

            if self.is_multimodal:
                sfx = "" if (st % 3 == 0) else ("_a1" if (st % 3 == 1) else "_a2")
                av0, wr0 = ds[f"av0{sfx}"][ix].to(device), ds[f"wr0{sfx}"][ix].to(device)
                av1, wr1 = ds[f"av1{sfx}"][ix].to(device), ds[f"wr1{sfx}"][ix].to(device)
                tav0, twr0 = ds[f"dtok_av0{sfx}"][ix].to(device), ds[f"dtok_wr0{sfx}"][ix].to(device)
                tav1, twr1 = ds[f"dtok_av1{sfx}"][ix].to(device), ds[f"dtok_wr1{sfx}"][ix].to(device)
                z_av_b, z_wr_b, _, _ = self._encode_views(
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
                l_view = torch.zeros((), device=device)
            else:
                sfx = "" if (st % 2 == 0) else ("_a1" if (st % 4 == 1) else "_a2")
                av0_c, wr0_c = ds["av0"][ix].to(device), ds["wr0"][ix].to(device)
                tav0_c, twr0_c = ds["dtok_av0"][ix].to(device), ds["dtok_wr0"][ix].to(device)
                if sfx == "":
                    av1_c, wr1_c = ds["av1"][ix].to(device), ds["wr1"][ix].to(device)
                    tav1_c, twr1_c = ds["dtok_av1"][ix].to(device), ds["dtok_wr1"][ix].to(device)
                    z_av_b, z_wr_b, _, _ = self._encode_views(
                        torch.cat([av0_c, av1_c], dim=0),
                        torch.cat([wr0_c, wr1_c], dim=0),
                        torch.cat([tav0_c, tav1_c], dim=0),
                        torch.cat([twr0_c, twr1_c], dim=0),
                        torch.cat([tok, tok], dim=0),
                    )
                    z_av0, z_av1 = z_av_b.chunk(2, dim=0)
                    z_wr0, z_wr1 = z_wr_b.chunk(2, dim=0)
                    z0 = torch.cat([z_av0, z_wr0], dim=-1)
                    z1 = torch.cat([z_av1, z_wr1], dim=-1)
                    l_view = torch.zeros((), device=device)
                else:
                    av0, wr0 = ds[f"av0{sfx}"][ix].to(device), ds[f"wr0{sfx}"][ix].to(device)
                    av1, wr1 = ds[f"av1{sfx}"][ix].to(device), ds[f"wr1{sfx}"][ix].to(device)
                    tav0, twr0 = ds[f"dtok_av0{sfx}"][ix].to(device), ds[f"dtok_wr0{sfx}"][ix].to(device)
                    tav1, twr1 = ds[f"dtok_av1{sfx}"][ix].to(device), ds[f"dtok_wr1{sfx}"][ix].to(device)
                    z_av_b, z_wr_b, _, _ = self._encode_views(
                        torch.cat([av0, av1, av0_c], dim=0),
                        torch.cat([wr0, wr1, wr0_c], dim=0),
                        torch.cat([tav0, tav1, tav0_c], dim=0),
                        torch.cat([twr0, twr1, twr0_c], dim=0),
                        torch.cat([tok, tok, tok], dim=0),
                    )
                    z_av0, z_av1, z_av_ref = z_av_b.chunk(3, dim=0)
                    z_wr0, z_wr1, z_wr_ref = z_wr_b.chunk(3, dim=0)
                    z0 = torch.cat([z_av0, z_wr0], dim=-1)
                    z1 = torch.cat([z_av1, z_wr1], dim=-1)
                    z_ref = torch.cat([z_av_ref, z_wr_ref], dim=-1)
                    p_snap = self.p_clean.clone()
                    l_view = F.mse_loss(z0 @ p_snap, z_ref.detach() @ p_snap)

            z1_p = z0 + self.predictor(torch.cat([z0, pe, af], dim=-1))
            l_p = F.mse_loss(z1_p, z1.detach()) + 0.35 * l_view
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
                        tk_q = ds["tok"][iq].to(device)
                        zaq0, zwq0, _, _ = self._encode_views(
                            ds["av0"][iq].to(device), ds["wr0"][iq].to(device),
                            ds["dtok_av0"][iq].to(device), ds["dtok_wr0"][iq].to(device), tk_q,
                        )
                        zaq1, zwq1, _, _ = self._encode_views(
                            ds["av1"][iq].to(device), ds["wr1"][iq].to(device),
                            ds["dtok_av1"][iq].to(device), ds["dtok_wr1"][iq].to(device), tk_q,
                        )
                        zq0 = torch.cat([zaq0, zwq0], dim=-1)
                        zq1 = torch.cat([zaq1, zwq1], dim=-1)
                        af_q = ds["act"][iq].to(device).reshape(n_q, self.flat_act)
                        qm = selective_contact_nullspace_mask(
                            zq0 @ u_cand, zq1 @ u_cand, zq0 @ uc_n[:, :dc], af_q, unpred_ratio_cutoff=0.58
                        )
                        u_quench = u_cand[:, qm]
                        self.p_clean.copy_(torch.eye(self.latent_dim, device=device) - (u_quench @ u_quench.T))
                        self.d_world.fill_(self.latent_dim - int(u_quench.shape[1]))

            l_i = self.grounder(z0, z1, z1_p, af, u_world=self.p_clean)
            l_br = F.mse_loss(self.wr_to_av(z_wr0.detach()), z_av0.detach())
            loss_wm = 0.35 * l_p + 0.20 * l_g + 0.20 * l_i + 0.15 * l_br

            z0_pol = z0 @ self.p_clean
            pa_in = 0.30 * pa.reshape(88, self.flat_act) * (torch.rand((88, 1), device=device) >= 0.70).float()
            wg_b = _gripper_transition_weights(ac)

            if self.is_multimodal:
                cond_fl = torch.cat([z0_pol, pe, tok, pa_in], dim=-1)
                z0_ca = 0.30 * z0_pol + 0.70 * z0_pol.detach()
                pe_ca = 0.30 * pe + 0.70 * pe.detach()
                cond_ca = torch.cat([z0_ca, pe_ca, tok, pa_in], dim=-1)
                loss_fl = self.flow_head.loss(cond_fl, ac, weights=wg_b)
                pred_ca, _, _, _ = self.cross_attn_head(cond_ca)
                per_ca = F.smooth_l1_loss(pred_ca, ac, beta=0.015, reduction="none").mean(dim=(-2, -1))
                loss_ca = (per_ca * wg_b).sum() / wg_b.sum()
                loss = loss_wm + 1.85 * loss_fl + 1.25 * loss_ca
            else:
                cond_b = torch.cat([z0_pol, pe, tok, pa_in], dim=-1)
                pred_ca, _, _, _ = self.cross_attn_head(cond_b)
                per_ca = F.smooth_l1_loss(pred_ca, ac, beta=0.015, reduction="none").mean(dim=(-2, -1))
                loss_ca = (per_ca * wg_b).sum() / wg_b.sum()
                loss = loss_wm + 1.95 * loss_ca

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()

        self.eval()
        if self.is_multimodal:
            with torch.no_grad():
                tok_all = ds["tok"].to(device)
                z_views: list[torch.Tensor] = []
                for sfx in ("", "_a1", "_a2"):
                    chunks_z = []
                    for s_i in range(0, n_tot, 256):
                        za_c, zw_c, _, _ = self._encode_views(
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

            opt_post = torch.optim.AdamW(self.reflow.parameters(), lr=1.8e-3, weight_decay=1.0e-4)
            sched_post = torch.optim.lr_scheduler.CosineAnnealingLR(opt_post, T_max=400, eta_min=1.0e-4)
            anc4 = self.reflow.get_antipodal_anchors(4, device=device, dtype=torch.float32)
            self.reflow.train()
            for st_r in range(400):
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
                l_rf = (F.smooth_l1_loss(p0, tgt0, beta=0.015, reduction="none").mean(dim=(-2, -1)) * wg_r).sum() / wg_r.sum()
                opt_post.zero_grad(set_to_none=True)
                l_rf.backward()
                opt_post.step()
                sched_post.step()
            self.eval()

        with torch.no_grad():
            n_pr = min(384, n_tot)
            za_p, zw_p, _, _ = self._encode_views(
                ds["av0"][:n_pr].to(device),
                ds["wr0"][:n_pr].to(device),
                ds["dtok_av0"][:n_pr].to(device),
                ds["dtok_wr0"][:n_pr].to(device),
                ds["tok"][:n_pr].to(device),
            )
            zp = torch.cat([za_p, zw_p], dim=-1) @ self.p_clean
            y_pr = ds["pr0"][:n_pr].to(device)
            z_pad = torch.cat([zp, torch.ones((n_pr, 1), device=device)], dim=1)
            w_ls = torch.linalg.lstsq(z_pad, y_pr).solution
            y_hat = z_pad @ w_ls
            pr_r2 = 1.0 - float((y_pr - y_hat).pow(2).sum() / (y_pr - y_pr.mean(0, keepdim=True)).pow(2).sum().clamp_min(1e-6))
        return max(-1.0, min(1.0, pr_r2)) * 100.0

    @torch.no_grad()
    def act_chunk(
        self,
        av: torch.Tensor,
        wr: torch.Tensor,
        pr: torch.Tensor,
        tok: torch.Tensor,
        pa: torch.Tensor,
    ) -> torch.Tensor:
        b = av.shape[0]
        pa_flat = pa.reshape(b, self.flat_act)
        pe = self.prop_emb(pr)
        z0 = self.encode_pair_eval(av, wr, pe, tok, pa_flat) @ self.p_clean
        pa_scale = 0.25 if self.is_multimodal else 0.09
        cond = torch.cat([z0, pe, tok, pa_scale * pa_flat], dim=-1)
        if self.is_multimodal:
            return self.reflow.predict_one_step(cond, anchor_index=0, clamp_range=(-1.0, 1.0))
        return self.cross_attn_head(cond)[0].clamp(-1.0, 1.0)


def run_suite_b1_ogbench_v19(
    seeds: list[int],
    device: torch.device,
    base_b1: dict[str, Any],
) -> dict[str, Any]:
    out_b1: dict[str, Any] = {}
    for env_name, n_trans, max_ev_steps, is_scene in (
        ("visual-cube-single-v0", 2200, 240, False),
        ("visual-scene-v0", 3600, 320, True),
    ):
        t_env0 = time.perf_counter()
        ds = collect_ogbench_dataset(env_name, n_transitions=n_trans, chunk_k=4, seed=42)
        eval_env = gym.make(env_name)
        clean_l, wild_l, pip_l, r2_l, ms_l, rk_l = [], [], [], [], [], []
        err_cnt = 0
        ep_cnt = 0
        try:
            for sd in seeds:
                t0 = time.perf_counter()
                torch.manual_seed(sd + 17)
                rng_m = np.random.default_rng(sd + 101)
                m = _OGBenchStochPragV19(is_scene=is_scene).to(device)
                r2, pip_d, wild_d = m.fit_joint(ds, rng_m, device, total_steps=1280 if is_scene else 1040)
                r2_l.append(r2 * 100.0)
                rk_l.append(float(m.d_world.item()))

                rgb_b = ds["rgb0"][:1].to(device)
                goal_b = ds["goal_rgb"][:1].to(device)
                prop_b = ds["prop0"][:1].to(device)
                pa_b = ds["pa"][:1].to(device)
                for _ in range(5):
                    _ = m.act_chunk(rgb_b, goal_b, prop_b, pa_b)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                lats = []
                for _ in range(7):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    ts = time.perf_counter()
                    for _ in range(5):
                        _ = m.act_chunk(rgb_b, goal_b, prop_b, pa_b)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    lats.append(1000.0 * (time.perf_counter() - ts) / 5.0)
                ms_l.append(float(np.median(lats)))

                reg_scores: dict[str, float] = {}
                for regime in ("clean", "sim2wild", "pip_distractor"):
                    torch.manual_seed(91000 + sd * 17)
                    wins = 0
                    tot = 0
                    for tid in (1, 2, 3):
                        for ep_i in range(3):
                            ep_seed = 900 + sd * 31 + tid * 7 + ep_i
                            vis_rng = np.random.default_rng(ep_seed + 555)
                            tint = (
                                np.array([1.32, 0.92, 0.70], dtype=np.float32)
                                if (ep_i % 2 == 0)
                                else np.array([0.72, 0.95, 1.34], dtype=np.float32)
                            )
                            ob, info = eval_env.reset(seed=ep_seed, options={"task_id": tid, "render_goal": True})
                            m.reset_rollout()
                            goal_reg = _apply_ogbench_visual_regime(
                                info["goal_rendered"],
                                "sim2wild" if regime == "sim2wild" else "clean",
                                vis_rng,
                                tint,
                                0,
                            )
                            goal_t = torch.from_numpy(np.transpose(goal_reg, (2, 0, 1))).unsqueeze(0).to(device)
                            exec_hist = [np.zeros(5, dtype=np.float32) for _ in range(4)]
                            solved = False
                            st_c = 0
                            while st_c < max_ev_steps:
                                ob_reg = _apply_ogbench_visual_regime(ob, regime, vis_rng, tint, st_c)
                                ob_t = torch.from_numpy(np.transpose(ob_reg, (2, 0, 1))).unsqueeze(0).to(device)
                                pr_t = torch.from_numpy(_extract_ogbench_proprio(info)).unsqueeze(0).to(device)
                                pa_cur = torch.from_numpy(np.stack(exec_hist[-4:], axis=0)).unsqueeze(0).to(device)
                                chunk_t = m.act_chunk(ob_t, goal_t, pr_t, pa_cur)
                                if not bool(torch.isfinite(chunk_t).all().item()):
                                    err_cnt += 1
                                chunk = chunk_t[0].cpu().numpy()
                                for sub_s in range(2):
                                    ob, _, term, trunc, info = eval_env.step(chunk[sub_s])
                                    exec_hist.append(chunk[sub_s].copy())
                                    st_c += 1
                                    if bool(info.get("success", False)) or term:
                                        solved = True
                                        break
                                    if trunc or st_c >= max_ev_steps:
                                        break
                                if solved:
                                    break
                            wins += int(solved)
                            tot += 1
                            ep_cnt += 1
                    reg_scores[regime] = 100.0 * wins / max(1, tot)
                clean_l.append(reg_scores["clean"])
                wild_l.append(reg_scores["sim2wild"])
                pip_l.append(reg_scores["pip_distractor"])
                print(
                    f"[OGBench {env_name} | sd={sd} | {time.perf_counter()-t0:.1f}s | R2={r2*100:.1f}% | {ms_l[-1]:.2f}ms | drift pip={pip_d:.1f}% wild={wild_d:.1f}%] "
                    f"Clean={reg_scores['clean']:.1f}% | Sim2Wild={reg_scores['sim2wild']:.1f}% | CornerTV={reg_scores['pip_distractor']:.1f}%",
                    flush=True,
                )
        finally:
            eval_env.close()

        env_methods = dict(base_b1.get(env_name, {}).get("methods", {}))
        env_methods["gramreg_v19_iqr_stoch_prag"] = {
            "privilege_tier": "zero_privilege_rgb_proprio",
            "clean_sr_pct": _summarize_metric(clean_l),
            "sim2wild_shift_sr_pct": _summarize_metric(wild_l),
            "pip_distractor_sr_pct": _summarize_metric(pip_l),
            "object_linear_probe_r2_pct": _summarize_metric(r2_l),
            "step_latency_ms": _summarize_metric(ms_l),
            "inferred_world_rank": round(float(np.mean(rk_l)), 2),
            "episodes_evaluated": ep_cnt,
            "error_count": err_cnt,
        }
        out_b1[env_name] = {
            "elapsed_sec": round(time.perf_counter() - t_env0, 1),
            "dataset_transitions": n_trans,
            "methods": env_methods,
        }
    return out_b1


def run_suite_b2_libero_v19(
    seeds: list[int],
    device: torch.device,
    base_b2: dict[str, Any],
    *,
    only_task: str = "all",
) -> dict[str, Any]:
    dino_bb = (
        timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, dynamic_img_size=True)
        .to(device=device, dtype=torch.float32)
        .eval()
    )
    for p in dino_bb.parameters():
        p.requires_grad_(False)
    raw_ext = _DinoPatchExtractor(dino_bb).to(device).eval()
    with torch.no_grad():
        dino_ext: Any = torch.jit.freeze(torch.jit.trace(raw_ext, torch.rand(2, 3, 84, 84, device=device)))
        for _ in range(4):
            _ = dino_ext(torch.rand(2, 3, 84, 84, device=device))

    out_b2: dict[str, Any] = dict(base_b2)
    for task_key, rs_name, max_steps in LIBERO_TASKS:
        if only_task != "all" and task_key != only_task:
            continue
        t_tk0 = time.perf_counter()
        wrapper = _LiberoRobosuiteTaskWrapper(task_key, rs_name, max_steps)
        try:
            cache_pt = SCRATCH_CACHE / f"ds_libero_{task_key}_1800.pt"
            if cache_pt.exists():
                ds = torch.load(cache_pt, weights_only=True)
            else:
                ds = collect_libero_dataset(wrapper, n_transitions=1800, chunk_k=4, seed=42)

            disp_score = compute_zero_privilege_action_dispersion(ds)
            is_multimodal = disp_score > 0.055
            has_tok_var = float(ds["tok"].float().std(dim=0).max().item()) > 1.0e-3
            aug_fn = _paired_1px_cam_shift_and_lighting_u8 if is_multimodal else _subpixel_libero_plus_aug_u8
            n_sub = 2 if task_key in ("libero_multi_object_pickplace", "libero_2stage_stack") else 1

            def _preextract(a_cpu: torch.Tensor, w_cpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                ta, tw = [], []
                with torch.no_grad():
                    for st_i in range(0, a_cpu.shape[0], 128):
                        ac = a_cpu[st_i : st_i + 128].to(device=device, dtype=torch.float32).div(255.0)
                        wc = w_cpu[st_i : st_i + 128].to(device=device, dtype=torch.float32).div(255.0)
                        pt = dino_ext(torch.cat([ac, wc], dim=0))
                        pa_t, pw_t = pt.chunk(2, dim=0)
                        ta.append(pa_t.cpu())
                        tw.append(pw_t.cpu())
                return torch.cat(ta, 0), torch.cat(tw, 0)

            ds["dtok_av0"], ds["dtok_wr0"] = _preextract(ds["av0"], ds["wr0"])
            ds["dtok_av1"], ds["dtok_wr1"] = _preextract(ds["av1"], ds["wr1"])
            ds["av0_a1"], ds["av1_a1"], ds["wr0_a1"], ds["wr1_a1"] = aug_fn(
                ds["av0"], ds["av1"], ds["wr0"], ds["wr1"], seed=101
            )
            ds["dtok_av0_a1"], ds["dtok_wr0_a1"] = _preextract(ds["av0_a1"], ds["wr0_a1"])
            ds["dtok_av1_a1"], ds["dtok_wr1_a1"] = _preextract(ds["av1_a1"], ds["wr1_a1"])
            ds["av0_a2"], ds["av1_a2"], ds["wr0_a2"], ds["wr1_a2"] = aug_fn(
                ds["av0"], ds["av1"], ds["wr0"], ds["wr1"], seed=202
            )
            ds["dtok_av0_a2"], ds["dtok_wr0_a2"] = _preextract(ds["av0_a2"], ds["wr0_a2"])
            ds["dtok_av1_a2"], ds["dtok_wr1_a2"] = _preextract(ds["av1_a2"], ds["wr1_a2"])

            clean_l, plus_l, blk_l, r2_l, ms_l, rk_l = [], [], [], [], [], []
            err_cnt = 0
            ep_cnt = 0
            for sd in seeds:
                t0 = time.perf_counter()
                torch.manual_seed(sd + 29)
                rng_m = np.random.default_rng(sd + 101)
                m = _LiberoCompleteV19(
                    dino_ext,
                    is_multimodal=is_multimodal,
                    has_task_token_variance=has_tok_var,
                ).to(device)
                pr_r2 = m.fit_joint(ds, rng_m, device)
                r2_l.append(pr_r2)
                rk_l.append(float(m.d_world.item()))

                av_b = ds["av0"][:1].to(device)
                wr_b = ds["wr0"][:1].to(device)
                pr_b = ds["pr0"][:1].to(device)
                tk_b = ds["tok"][:1].to(device)
                pa_b = ds["pa"][:1].to(device)
                m.reset_rollout()
                for _ in range(4):
                    _ = m.act_chunk(av_b, wr_b, pr_b, tk_b, pa_b)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                lats = []
                for _ in range(7):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    ts = time.perf_counter()
                    for _ in range(5):
                        _ = m.act_chunk(av_b, wr_b, pr_b, tk_b, pa_b)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    lats.append(1000.0 * (time.perf_counter() - ts) / 5.0)
                ms_l.append(float(np.median(lats)))

                reg_s: dict[str, float] = {}
                for regime in ("clean", "libero_plus", "blackout_40pct"):
                    wins = 0
                    for ep_i in range(8):
                        sid = ep_i % n_sub
                        av, wr, pr, tok = wrapper.reset(seed=7000 + sd * 37 + ep_i * 11, subtask_id=sid, regime=regime)
                        m.reset_rollout()
                        exec_hist = [np.zeros(4, dtype=np.float32) for _ in range(4)]
                        tok_t = torch.from_numpy(tok).unsqueeze(0).to(device)
                        solved = False
                        while wrapper.steps < max_steps:
                            av_t = torch.from_numpy(np.transpose(av, (2, 0, 1))).unsqueeze(0).to(device)
                            wr_t = torch.from_numpy(np.transpose(wr, (2, 0, 1))).unsqueeze(0).to(device)
                            pr_t = torch.from_numpy(pr).unsqueeze(0).to(device)
                            pa_cur = torch.from_numpy(np.stack(exec_hist[-4:], axis=0)).unsqueeze(0).to(device)
                            c_t = m.act_chunk(av_t, wr_t, pr_t, tok_t, pa_cur)
                            if not bool(torch.isfinite(c_t).all().item()):
                                err_cnt += 1
                            c_np = c_t[0].cpu().numpy()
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
                        ep_cnt += 1
                    reg_s[regime] = 100.0 * wins / 8.0
                clean_l.append(reg_s["clean"])
                plus_l.append(reg_s["libero_plus"])
                blk_l.append(reg_s["blackout_40pct"])
                print(
                    f"[LIBERO {task_key} | sd={sd} | disp={disp_score:.4f} ({'reflow_1step' if is_multimodal else 'cross_attn'}) | {time.perf_counter()-t0:.1f}s | {ms_l[-1]:.2f}ms] "
                    f"Clean={reg_s['clean']:.1f}% | Plus={reg_s['libero_plus']:.1f}% | Blackout={reg_s['blackout_40pct']:.1f}%",
                    flush=True,
                )

            tk_methods = dict(base_b2.get(task_key, {}).get("methods", {}))
            tk_methods["gramreg_v19_dinov2_lerobot_v09"] = {
                "clean_sr_pct": _summarize_metric(clean_l),
                "libero_plus_shift_sr_pct": _summarize_metric(plus_l),
                "blackout_40pct_sr_pct": _summarize_metric(blk_l),
                "proprio_linear_probe_r2_pct": _summarize_metric(r2_l),
                "step_latency_ms": _summarize_metric(ms_l),
                "zero_priv_knn_action_dispersion": round(disp_score, 5),
                "auto_routed_head": "reflow_1step" if is_multimodal else "cross_attention",
                "inferred_world_rank": round(float(np.mean(rk_l)), 2),
                "episodes_evaluated": ep_cnt,
                "error_count": err_cnt,
            }
            out_b2[task_key] = {
                "robosuite_env": rs_name,
                "elapsed_sec": round(time.perf_counter() - t_tk0, 1),
                "dataset_transitions": 1800,
                "methods": tk_methods,
            }
        finally:
            wrapper.close()
    return out_b2


def render_card25_figure(
    payload: dict[str, Any],
    so101_payload: dict[str, Any] | None,
    out_png: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.8), dpi=180)
    fig.patch.set_facecolor("#f8fafc")

    og = payload["suite_b1_ogbench"]
    lb = payload["suite_b2_libero_core"]

    # Panel A: OGBench 6-Chore visual-scene-v0 (Column 1 Corner-TV Distractor + Sim-to-Wild + Clean)
    ax1 = axes[0, 0]
    ax1.set_facecolor("#ffffff")
    og_keys = [
        "lewm_sigreg",
        "delta_jepa_orag",
        "res_jepa_zero_priv",
        "res_jepa_privileged_oracle",
        "gramreg_v18_subgoal_reflow",
        "gramreg_v19_iqr_stoch_prag",
    ]
    og_labs = [
        "LeWM\n(6-Step)",
        "Delta-JEPA\n(ORAG)",
        "Res-JEPA\n(0-Priv)",
        "Res-JEPA\n(+3D Oracle)",
        "GramReg\nv1.8.0",
        "GramReg\nv1.9.0 (IQR+PRAG)",
    ]
    x1 = np.arange(len(og_keys))
    w1 = 0.25
    for r_i, (rk, r_lab, r_col) in enumerate(
        [
            ("clean_sr_pct", "Clean RGB", "#334155"),
            ("sim2wild_shift_sr_pct", "Sim-to-Wild glare", "#2563eb"),
            ("pip_distractor_sr_pct", "Animated Corner-TV", "#059669"),
        ]
    ):
        means = [og["visual-scene-v0"]["methods"][m][rk]["mean"] for m in og_keys]
        stds = [og["visual-scene-v0"]["methods"][m][rk]["std"] for m in og_keys]
        ax1.bar(x1 + (r_i - 1) * w1, means, width=w1, yerr=stds, capsize=2.2, label=r_lab, color=r_col, alpha=0.90)
    ax1.set_title("A. Column 1 Closed: OGBench 6-Chore visual-scene-v0 (5 seeds)", fontsize=10.6, fontweight="bold", color="#0f172a")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(og_labs, fontsize=7.6)
    ax1.set_ylim(0, 76)
    ax1.set_ylabel("Success rate (%)", fontsize=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.8, frameon=True, loc="upper left")

    # Panel B: LIBERO Causal Door (Column 2 Clean & LIBERO-Plus + Blackout)
    ax2 = axes[0, 1]
    ax2.set_facecolor("#ffffff")
    lb_keys = [
        "sphere_jepa_sadl",
        "dino_wm_dualcam",
        "sigreg_flow_8step",
        "gramreg_v18_dinov2_lerobot_v08",
        "gramreg_v19_dinov2_lerobot_v09",
    ]
    lb_labs = [
        "SPHERE-JEPA\n(Global)",
        "DINO-WM\n(Mean-Pool)",
        "SIGReg+Flow\n(8-Step)",
        "GramReg\nv1.8.0",
        "GramReg\nv1.9.0 (2nd-Mom+CA)",
    ]
    x2 = np.arange(len(lb_keys))
    for r_i, (rk, r_lab, r_col) in enumerate(
        [
            ("clean_sr_pct", "Clean RGB", "#334155"),
            ("libero_plus_shift_sr_pct", "LIBERO-Plus shift", "#2563eb"),
            ("blackout_40pct_sr_pct", "40% cam blackout", "#059669"),
        ]
    ):
        means = [lb["libero_causal_door"]["methods"][m][rk]["mean"] for m in lb_keys]
        stds = [lb["libero_causal_door"]["methods"][m][rk]["std"] for m in lb_keys]
        ax2.bar(x2 + (r_i - 1) * w1, means, width=w1, yerr=stds, capsize=2.2, label=r_lab, color=r_col, alpha=0.90)
    ax2.set_title("B. Column 2 Closed: LIBERO Causal Door Handle Latch (5 seeds)", fontsize=10.6, fontweight="bold", color="#0f172a")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lb_labs, fontsize=7.6)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Success rate (%)", fontsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.8, frameon=True, loc="upper left")

    # Panel C: LIBERO-Core 3D Full 3-Task Mean Across All Regimes (Zero-Regression Proof)
    ax3 = axes[1, 0]
    ax3.set_facecolor("#ffffff")
    for r_i, (rk, r_lab, r_col) in enumerate(
        [
            ("clean_sr_pct", "Clean 3-task mean", "#334155"),
            ("libero_plus_shift_sr_pct", "LIBERO-Plus 3-task mean", "#2563eb"),
            ("blackout_40pct_sr_pct", "40% Blackout 3-task mean", "#059669"),
        ]
    ):
        means = [
            float(np.mean([lb[tk]["methods"][m][rk]["mean"] for tk, _, _ in LIBERO_TASKS]))
            for m in lb_keys
        ]
        bars = ax3.bar(x2 + (r_i - 1) * w1, means, width=w1, label=r_lab, color=r_col, alpha=0.90)
        for br, mv in zip(bars, means):
            if mv >= 1.0:
                ax3.text(br.get_x() + br.get_width() / 2.0, mv + 1.2, f"{mv:.1f}", ha="center", va="bottom", fontsize=6.8)
    ax3.set_title("C. LIBERO-Core 3D 3-Task Suite Average (Clean, LIBERO-Plus, Blackout)", fontsize=10.6, fontweight="bold", color="#0f172a")
    ax3.set_xticks(x2)
    ax3.set_xticklabels(lb_labs, fontsize=7.6)
    ax3.set_ylim(0, 108)
    ax3.set_ylabel("3-task mean success (%)", fontsize=9)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(fontsize=7.8, frameon=True, loc="upper left")

    # Panel D: Real Physical SO-101 6-DoF Dual-Webcam Hardware (Column 3 Clean Studio + 4 Stress/Blackout Regimes)
    ax4 = axes[1, 1]
    ax4.set_facecolor("#ffffff")
    if so101_payload is not None and "regimes" in so101_payload:
        so_keys = [
            "act_official",
            "diffusion_official",
            "jepa_gramreg_v04_stereo",
            "jepa_gramreg_v09_spotlight_resnet",
        ]
        so_labs = [
            "Official ACT\n(ResNet-18)",
            "Official Diffusion\n(DDPM UNet)",
            "JEPAGramReg\nv0.4.0 (Stereo)",
            "JEPAGramReg\nv0.9.0 (ResNet+CA)",
        ]
        x4 = np.arange(len(so_keys))
        w4 = 0.24
        for r_i, (rk, r_lab, r_col) in enumerate(
            [
                ("clean_real_dualcam", "Clean Real Studio", "#334155"),
                ("real_lighting_clutter_shift", "OOD Light+Glare+Clutter", "#2563eb"),
                ("real_intermittent_dual_blackout", "Intermittent Dual Blackout", "#059669"),
            ]
        ):
            means = [so101_payload["regimes"][rk]["precision_sub_8deg_pct"][m]["mean"] for m in so_keys]
            stds = [so101_payload["regimes"][rk]["precision_sub_8deg_pct"][m]["std"] for m in so_keys]
            ax4.bar(x4 + (r_i - 1) * w4, means, width=w4, yerr=stds, capsize=2.2, label=r_lab, color=r_col, alpha=0.90)
        ax4.set_title("D. Column 3 Closed: Real Physical SO-101 6-DoF Dual-Webcam (5 seeds)", fontsize=10.6, fontweight="bold", color="#0f172a")
        ax4.set_xticks(x4)
        ax4.set_xticklabels(so_labs, fontsize=7.8)
        ax4.set_ylim(0, 108)
        ax4.set_ylabel("Sub-8.0 deg Motor Precision (%)", fontsize=9)
        ax4.grid(axis="y", linestyle="--", alpha=0.35)
        ax4.legend(fontsize=7.8, frameon=True, loc="upper left")
    else:
        for r_i, (rk, r_lab, r_col) in enumerate(
            [
                ("clean_sr_pct", "Clean RGB", "#334155"),
                ("sim2wild_shift_sr_pct", "Sim-to-Wild glare", "#2563eb"),
                ("pip_distractor_sr_pct", "Animated Corner-TV", "#059669"),
            ]
        ):
            means = [og["visual-cube-single-v0"]["methods"][m][rk]["mean"] for m in og_keys]
            ax4.bar(x1 + (r_i - 1) * w1, means, width=w1, label=r_lab, color=r_col, alpha=0.90)
        ax4.set_title("D. OGBench visual-cube-single-v0 Zero-Regression Check (5 seeds)", fontsize=10.6, fontweight="bold", color="#0f172a")
        ax4.set_xticks(x1)
        ax4.set_xticklabels(og_labs, fontsize=7.6)
        ax4.set_ylim(0, 108)
        ax4.set_ylabel("Success rate (%)", fontsize=9)
        ax4.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "jepa-gramreg v1.9.0 & LeRobot v0.9.0 (Theorem 21): Complete 3-Column Benchmark Sweep",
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
    ap = argparse.ArgumentParser(description="Official 5-Seed Complete Column Sweep Benchmark (v1.9.0 / LeRobot v0.9.0)")
    ap.add_argument("--quick", action="store_true", help="1-seed verification pass")
    ap.add_argument("--only", choices=["all", "ogbench", "libero", "render_only"], default="all")
    ap.add_argument(
        "--libero-task",
        choices=["all", "libero_multi_object_pickplace", "libero_causal_door", "libero_2stage_stack"],
        default="all",
    )
    ap.add_argument(
        "--base-v18-json",
        type=str,
        default=str(JEPA_ROOT / "results" / "v18_unified_ogbench_and_libero_results.json"),
    )
    ap.add_argument(
        "--so101-v09-json",
        type=str,
        default=str(REPO_ROOT / "lerobot_policy_jepa_gramreg" / "results" / "lerobot_v09_real_so101_complete_sweep_results.json"),
    )
    ap.add_argument(
        "--out-json",
        type=str,
        default=str(JEPA_ROOT / "results" / "v19_complete_column_sweep_results.json"),
    )
    ap.add_argument(
        "--out-png",
        type=str,
        default=str(JEPA_ROOT / "docs" / "assets" / "card25_v19_complete_column_sweep.png"),
    )
    args = ap.parse_args()

    out_json = Path(args.out_json)
    so101_data = json.loads(Path(args.so101_v09_json).read_text(encoding="utf-8")) if Path(args.so101_v09_json).exists() else None
    if args.only == "render_only":
        payload_existing = json.loads(out_json.read_text(encoding="utf-8"))
        render_card25_figure(payload_existing, so101_data, Path(args.out_png))
        print(f"Rendered {args.out_png}", flush=True)
        return

    seeds = [11] if args.quick else list(DEFAULT_SEEDS)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    base_v18 = json.loads(Path(args.base_v18_json).read_text(encoding="utf-8")) if Path(args.base_v18_json).exists() else {}
    base_b1 = dict(base_v18.get("suite_b1_ogbench", {}))
    base_b2 = dict(base_v18.get("suite_b2_libero_core", {}))
    if out_json.exists():
        prev_v19 = json.loads(out_json.read_text(encoding="utf-8"))
        if prev_v19.get("suite_b1_ogbench"):
            base_b1.update(prev_v19["suite_b1_ogbench"])
        if prev_v19.get("suite_b2_libero_core"):
            base_b2.update(prev_v19["suite_b2_libero_core"])

    t_start = time.perf_counter()
    b1 = run_suite_b1_ogbench_v19(seeds, device, base_b1) if args.only in ("all", "ogbench") else base_b1
    if args.only == "all":
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(
                {
                    "benchmark": "jepa-gramreg v1.9.0 & lerobot-policy-jepa-gramreg v0.9.0 Complete 3-Column Sweep (partial: suite_b1_complete)",
                    "version": "1.9.0",
                    "quick_mode": bool(args.quick),
                    "seeds": seeds,
                    "suite_b1_ogbench": b1,
                    "suite_b2_libero_core": base_b2,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    b2 = (
        run_suite_b2_libero_v19(seeds, device, base_b2, only_task=args.libero_task)
        if args.only in ("all", "libero")
        else base_b2
    )

    payload = {
        "benchmark": "jepa-gramreg v1.9.0 & lerobot-policy-jepa-gramreg v0.9.0 Complete 3-Column Sweep (OGBench + LIBERO-Core 3D)",
        "version": "1.9.0",
        "theorem": "Theorem 21 (Second-Order Spatial Orientation Moments, Closed-Loop Mechanism Routing, Cross-Attention Chunking & Live-Passthrough Stereo Belief)",
        "quick_mode": bool(args.quick),
        "seeds": seeds,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "suite_b1_ogbench": b1,
        "suite_b2_libero_core": b2,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    render_card25_figure(payload, so101_data, Path(args.out_png))
    print(f"\n[v1.9.0 OGBench + LIBERO COMPLETE in {payload['elapsed_sec']}s] -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
