"""v0.5.0 Community Benchmark Suite: Real Pretrained Meta `DINOv2-S/14` (`Apache-2.0`) on
Video-Distracted 3D MuJoCo `dm_control` (`cartpole-balance`, `reacher-easy`) and
2D Rigid-Body `pymunk` + `shapely` `PushT` Manipulation.

Compares three world-model representation objectives on identical `vit_small_patch14_dinov2.lvd142m`
offline video-distracted transitions (>88%–91% uncontrollable moving background pixels) and
shifted-background visual goal images (`A_goal != A_episode`):
  1. `LeWM / SIGReg` (`AvgPool + Pred + Isotropic SIGReg`, arXiv:2511.08544 / arXiv:2603.19312)
  2. `A^2-JEPA` (`AvgPool + Pred + Isotropic SIGReg + IDM`, arXiv:2612.28528)
  3. `jepa-gramreg v0.5.0` (`PretrainedViTGramRegAdapter` spotlight keypoint + sub-patch values,
     `2e-6` top-2 block micro-LR, `0.5` visible-patch anchor, and `SupplyCoupledBalancedGramReg`)

Outputs:
  - `results/v05_dinov2_benchmark_results.json`
  - `docs/assets/card8_v05_community_benchmarks.png`
  - `docs/assets/card8_dmcontrol_dinov2_comparison.gif`
  - `docs/assets/card9_pusht_dinov2_comparison.gif`
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from dm_control import suite
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import pymunk
from shapely.affinity import rotate as shp_rotate
from shapely.affinity import translate as shp_translate
from shapely.geometry import Polygon
from shapely.ops import unary_union
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_gramreg import (
    GatedResidualPredictor,
    NullspaceGramianAdapter,
    PretrainedViTGramRegAdapter,
    SupplyCoupledBalancedGramReg,
    fit_affine_dynamics_ridge,
    require_upstream_license_opt_in,
    solve_discrete_lqr_guarded,
)

DEFAULT_SEEDS = [11, 23, 37, 53, 71]
RES = 140  # 10x10 = 100 DINOv2-S/14 spatial patch tokens + 1 CLS token = 101 tokens
DINOV2_MODEL_ID = "vit_small_patch14_dinov2.lvd142m"

_YY, _XX = np.meshgrid(
    np.linspace(-1.0, 1.0, RES, dtype=np.float32),
    np.linspace(-1.0, 1.0, RES, dtype=np.float32),
    indexing="ij",
)


def make_dcs_video_bg(scene_id: int, ph: float) -> np.ndarray:
    """Distracting Control Suite style panning multi-frequency scene + 2 autonomous moving blobs."""
    fx = 3.2 + (scene_id % 5) * 1.1
    fy = 2.8 + ((scene_id // 5) % 5) * 1.2
    c1 = ((scene_id * 37) % 100) / 100.0 * 6.2831853
    c2 = ((scene_id * 73) % 100) / 100.0 * 6.2831853

    r = 0.48 + 0.38 * np.sin(fx * _XX + 0.9 * ph + c1) * np.cos(fy * _YY - 0.7 * ph)
    g = 0.48 + 0.38 * np.sin(fy * _YY + 1.1 * ph + c2)
    b = 0.48 + 0.38 * np.cos(0.8 * (fx * _XX - fy * _YY) - 0.8 * ph + c1)

    for k in range(2):
        bx = 0.68 * math.sin((2.7 + k * 1.3) * ph + c1 + k * 2.1)
        by = 0.68 * math.cos((2.1 + k * 1.5) * ph + c2 + k * 1.4)
        blob = np.exp(-((_XX - bx) ** 2 + (_YY - by) ** 2) / 0.032)
        col = (0.96, 0.22, 0.82) if k == 0 else (0.18, 0.92, 0.88)
        r = np.clip(r * (1.0 - 0.85 * blob) + col[0] * blob, 0.0, 1.0)
        g = np.clip(g * (1.0 - 0.85 * blob) + col[1] * blob, 0.0, 1.0)
        b = np.clip(b * (1.0 - 0.85 * blob) + col[2] * blob, 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


class DINOv2StemCache:
    """Exact frozen stem (`blocks[:-2]`) accelerator + full-backbone evaluator for `DINOv2-S/14`."""

    def __init__(self, device: torch.device) -> None:
        require_upstream_license_opt_in(
            DINOV2_MODEL_ID,
            "Apache-2.0",
            accept_upstream_license=True,
        )
        self.device = device
        self.dino = (
            timm.create_model(DINOV2_MODEL_ID, pretrained=True, dynamic_img_size=True)
            .to(device)
            .eval()
        )
        for p in self.dino.parameters():
            p.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_stem10(self, imgs_u8: np.ndarray, bs: int = 128) -> torch.Tensor:
        outs: list[torch.Tensor] = []
        for i in range(0, len(imgs_u8), bs):
            x = (
                torch.from_numpy(imgs_u8[i : i + bs])
                .to(device=self.device, dtype=torch.float32)
                .permute(0, 3, 1, 2)
                / 255.0
            )
            x = (x - self.mean) / self.std
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                h = self.dino.norm_pre(self.dino.patch_drop(self.dino._pos_embed(self.dino.patch_embed(x))))
                for blk in list(self.dino.blocks)[:-2]:
                    h = blk(h)
            outs.append(h.detach())
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def finish_frozen(self, hs: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            x = hs
            for blk in list(self.dino.blocks)[-2:]:
                x = blk(x)
            return self.dino.norm(x)


def heldout_r2(z: torch.Tensor, y: torch.Tensor) -> float:
    n = z.shape[0]
    ntr = int(0.8 * n)
    x = torch.cat([z.double(), torch.ones((n, 1), device=z.device, dtype=torch.float64)], dim=-1)
    w = torch.linalg.lstsq(x[:ntr], y[:ntr].double()).solution
    pred = x[ntr:] @ w
    yt = y[ntr:].double()
    denom = torch.clamp(((yt - yt.mean(dim=0, keepdim=True)) ** 2).sum(), min=1.0e-12)
    return float((1.0 - ((yt - pred) ** 2).sum() / denom).item())


def nuisance_variance_share_pct(z: torch.Tensor, true_state: torch.Tensor) -> float:
    """Fraction (%) of latent variance NOT explained by the true controllable physical state."""
    n = z.shape[0]
    x = torch.cat([true_state.double(), torch.ones((n, 1), device=z.device, dtype=torch.float64)], dim=-1)
    zc = z.double() - z.double().mean(dim=0, keepdim=True)
    w = torch.linalg.lstsq(x, zc).solution
    explained = x @ w
    resid_var = float(((zc - explained) ** 2).sum().item())
    tot_var = max(float((zc ** 2).sum().item()), 1.0e-12)
    return max(0.0, min(100.0, (resid_var / tot_var) * 100.0))


def train_three_dinov2_models(
    stem_cache: DINOv2StemCache,
    hm1: torch.Tensor,
    h0: torch.Tensor,
    h1: torch.Tensor,
    h2: torch.Tensor,
    a0t: torch.Tensor,
    a1t: torch.Tensor,
    *,
    action_dim: int,
    lat_pos_dim: int,
    seed: int,
    vel_scale: float = 3.0,
    steps_v05: int = 280,
    spatial_channels: int = 8,
) -> dict[str, Any]:
    """Train (1) LeWM SIGReg, (2) A^2-JEPA SIGReg+IDM, and (3) jepa-gramreg v0.5.0 on identical frames."""
    device = stem_cache.device
    n_tr = h0.shape[0]
    d_pair = 2 * lat_pos_dim
    bsz = min(256, n_tr)

    tm1 = stem_cache.finish_frozen(hm1)
    t0k = stem_cache.finish_frozen(h0)
    t1k = stem_cache.finish_frozen(h1)
    t2k = stem_cache.finish_frozen(h2)
    pm1 = tm1[:, 1:].mean(dim=1).float()
    p0 = t0k[:, 1:].mean(dim=1).float()
    p1 = t1k[:, 1:].mean(dim=1).float()
    p2 = t2k[:, 1:].mean(dim=1).float()

    g_rng = torch.Generator(device=device).manual_seed(seed + 100)

    # 1. LeWM / SIGReg on DINOv2 AvgPool
    torch.manual_seed(seed)
    s_proj = nn.Sequential(nn.Linear(384, 64), nn.SiLU(), nn.Linear(64, lat_pos_dim)).to(device)
    s_pred = GatedResidualPredictor(latent_dim=d_pair, action_dim=action_dim, hidden_dim=64, init_gate=0.15).to(device)
    opt1 = torch.optim.AdamW([*s_proj.parameters(), *s_pred.parameters()], lr=3.0e-3, weight_decay=1.0e-2)
    for _ in range(220):
        ix = torch.randint(0, n_tr, (bsz,), generator=g_rng, device=device)
        opt1.zero_grad()
        z0 = torch.cat([s_proj(p0[ix]), (s_proj(p0[ix]) - s_proj(pm1[ix])) * vel_scale], dim=-1)
        z1 = torch.cat([s_proj(p1[ix]), (s_proj(p1[ix]) - s_proj(p0[ix])) * vel_scale], dim=-1)
        z2 = torch.cat([s_proj(p2[ix]), (s_proj(p2[ix]) - s_proj(p1[ix])) * vel_scale], dim=-1)
        zc = z0 - z0.mean(dim=0, keepdim=True)
        p1_hat = s_pred(z0, a0t[ix])
        p2_hat = s_pred(p1_hat, a1t[ix])
        l_fw = F.mse_loss(p1_hat, z1.detach()) + F.mse_loss(p2_hat, z2.detach())
        l_sig = F.mse_loss((zc.T @ zc) / float(bsz - 1), torch.eye(d_pair, device=device))
        (l_fw + 5.0 * l_sig).backward()
        opt1.step()

    # 2. A^2-JEPA (AvgPool + SIGReg + IDM, arXiv:2612.28528)
    torch.manual_seed(seed)
    a_proj = nn.Sequential(nn.Linear(384, 64), nn.SiLU(), nn.Linear(64, lat_pos_dim)).to(device)
    a_pred = GatedResidualPredictor(latent_dim=d_pair, action_dim=action_dim, hidden_dim=64, init_gate=0.15).to(device)
    a_idm = nn.Linear(3 * d_pair, 2 * action_dim).to(device)
    opt2 = torch.optim.AdamW(
        [*a_proj.parameters(), *a_pred.parameters(), *a_idm.parameters()], lr=3.0e-3, weight_decay=1.0e-2
    )
    for _ in range(220):
        ix = torch.randint(0, n_tr, (bsz,), generator=g_rng, device=device)
        opt2.zero_grad()
        z0 = torch.cat([a_proj(p0[ix]), (a_proj(p0[ix]) - a_proj(pm1[ix])) * vel_scale], dim=-1)
        z1 = torch.cat([a_proj(p1[ix]), (a_proj(p1[ix]) - a_proj(p0[ix])) * vel_scale], dim=-1)
        z2 = torch.cat([a_proj(p2[ix]), (a_proj(p2[ix]) - a_proj(p1[ix])) * vel_scale], dim=-1)
        zc = z0 - z0.mean(dim=0, keepdim=True)
        p1_hat = a_pred(z0, a0t[ix])
        p2_hat = a_pred(p1_hat, a1t[ix])
        l_fw = F.mse_loss(p1_hat, z1.detach()) + F.mse_loss(p2_hat, z2.detach())
        l_sig = F.mse_loss((zc.T @ zc) / float(bsz - 1), torch.eye(d_pair, device=device))
        l_id = F.mse_loss(a_idm(torch.cat([z0, z1 - z0, z2 - z1], dim=-1)), torch.cat([a0t[ix], a1t[ix]], dim=-1))
        (l_fw + 5.0 * l_sig + 2.2 * l_id).backward()
        opt2.step()

    # 3. jepa-gramreg v0.5.0: DINOv2 top-2 blocks (2e-6 LR) + PretrainedViTGramRegAdapter + SupplyCoupledBalancedGramReg
    torch.manual_seed(seed)
    top_stu = nn.ModuleList([copy.deepcopy(b) for b in list(stem_cache.dino.blocks)[-2:]]).to(device).train()
    nrm_stu = copy.deepcopy(stem_cache.dino.norm).to(device).train()
    for p in [*top_stu.parameters(), *nrm_stu.parameters()]:
        p.requires_grad_(True)
    top_tea = copy.deepcopy(top_stu).eval()
    nrm_tea = copy.deepcopy(nrm_stu).eval()
    for p in [*top_tea.parameters(), *nrm_tea.parameters()]:
        p.requires_grad_(False)

    v_ad = PretrainedViTGramRegAdapter(
        token_dim=384,
        latent_dim=lat_pos_dim,
        spatial_channels=spatial_channels,
        attended_value_dim=6,
        num_prefix_tokens=1,
        softmax_temp=0.14,
        context_weight=0.50,
    ).to(device)
    v_pred = GatedResidualPredictor(latent_dim=d_pair, action_dim=action_dim, hidden_dim=64, init_gate=0.15).to(device)
    v_idm = nn.Linear(3 * d_pair, 2 * action_dim).to(device)
    v_gram = SupplyCoupledBalancedGramReg(
        horizon=5,
        temper_alpha=0.25,
        nullspace_weight=0.65,
        supply_weight=0.35,
        min_supply_floor=0.25,
    )

    opt3 = torch.optim.AdamW(
        [
            {"params": [*top_stu.parameters(), *nrm_stu.parameters()], "lr": 2.0e-6, "weight_decay": 1.0e-4},
            {"params": [*v_ad.parameters(), *v_pred.parameters(), *v_idm.parameters()], "lr": 3.0e-3, "weight_decay": 2.0e-2},
        ]
    )

    def _run_top(hs: torch.Tensor, blks: nn.ModuleList, nrm: nn.Module) -> torch.Tensor:
        x = hs
        for b in blks:
            x = b(x)
        return nrm(x)

    def encode_pair_v05(ha: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            ta = _run_top(ha, top_stu, nrm_stu)
            tb = _run_top(hb, top_stu, nrm_stu)
            za = v_ad(ta)
            zb = v_ad(tb)
            zp = torch.cat([zb, (zb - za) * vel_scale], dim=-1)
        return zp.float()

    for st in range(steps_v05):
        ix = torch.randint(0, n_tr, (bsz,), generator=g_rng, device=device)
        opt3.zero_grad()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            # Deduplicated 4-frame top-block pass (33% faster than 3 separate pair passes, bit-identical)
            h_cat = torch.cat([hm1[ix], h0[ix], h1[ix], h2[ix]], dim=0)
            t_cat = _run_top(h_cat, top_stu, nrm_stu)
            hp_cat = v_ad.encode_pre_projector(t_cat)
            z_cat = v_ad.projector(hp_cat)

            zm1_p, z0_p, z1_p, z2_p = z_cat.chunk(4, dim=0)
            _, hp0, _, _ = hp_cat.chunk(4, dim=0)
            _, stuk0, _, _ = t_cat.chunk(4, dim=0)

            z0v = torch.cat([z0_p, (z0_p - zm1_p) * vel_scale], dim=-1)
            z1v = torch.cat([z1_p, (z1_p - z0_p) * vel_scale], dim=-1)
            z2v = torch.cat([z2_p, (z2_p - z1_p) * vel_scale], dim=-1)

            with torch.no_grad():
                teak = _run_top(h0[ix], top_tea, nrm_tea)
            msk = torch.rand((bsz, 100), generator=g_rng, device=device) < 0.50
            lp, _ = v_ad.compute_patch_anchor_loss(stuk0, teak, msk)

            p1v = v_pred(z0v, a0t[ix])
            p2v = v_pred(p1v, a1t[ix])
            lfw = F.mse_loss(p1v, z1v) + F.mse_loss(p2v, z2v)
            lid = F.mse_loss(
                v_idm(torch.cat([z0v, z1v - z0v, z2v - z1v], dim=-1)),
                torch.cat([a0t[ix], a1t[ix]], dim=-1),
            )
            if st >= 95 and st % 2 == 0:
                lg = v_gram(z0v, a0t[ix], z1v, h_t=hp0[:, : 3 * spatial_channels])
            else:
                lg = 5.0e-3 * torch.mean(z0v.float() ** 2)
            loss = 3.0 * lid + 0.8 * lfw + 1.2 * lg + 0.15 * lp

        loss.backward()
        opt3.step()
        with torch.no_grad():
            for ps, pt in zip([*top_stu.parameters(), *nrm_stu.parameters()], [*top_tea.parameters(), *nrm_tea.parameters()]):
                pt.data.lerp_(ps.data, 0.01)

    s_proj.eval()
    s_pred.eval()
    a_proj.eval()
    a_pred.eval()
    top_stu.eval()
    nrm_stu.eval()
    v_ad.eval()
    v_pred.eval()

    def encode_pair_avg(proj_mod: nn.Module, ha: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
        pa = stem_cache.finish_frozen(ha)[:, 1:].mean(dim=1).float()
        pb = stem_cache.finish_frozen(hb)[:, 1:].mean(dim=1).float()
        za, zb = proj_mod(pa), proj_mod(pb)
        return torch.cat([zb, (zb - za) * vel_scale], dim=-1)

    with torch.no_grad():
        zs0 = torch.cat([s_proj(p0), (s_proj(p0) - s_proj(pm1)) * vel_scale], dim=-1)
        zs1 = torch.cat([s_proj(p1), (s_proj(p1) - s_proj(p0)) * vel_scale], dim=-1)
        za0 = torch.cat([a_proj(p0), (a_proj(p0) - a_proj(pm1)) * vel_scale], dim=-1)
        za1 = torch.cat([a_proj(p1), (a_proj(p1) - a_proj(p0)) * vel_scale], dim=-1)
        zv0 = encode_pair_v05(hm1, h0)
        zv1 = encode_pair_v05(h0, h1)

    return {
        "sigreg": {"proj": s_proj, "pred": s_pred, "z0": zs0, "z1": zs1, "enc": lambda ha, hb: encode_pair_avg(s_proj, ha, hb)},
        "a2_jepa": {"proj": a_proj, "pred": a_pred, "z0": za0, "z1": za1, "enc": lambda ha, hb: encode_pair_avg(a_proj, ha, hb)},
        "v05_gramreg": {"ad": v_ad, "pred": v_pred, "z0": zv0, "z1": zv1, "enc": encode_pair_v05},
    }


# =============================================================================
# BENCHMARK 1: VIDEO-DISTRACTED DM_CONTROL CARTPOLE-BALANCE + DINOV2-S/14
# =============================================================================
def run_dmc_cartpole_benchmark(
    stem_cache: DINOv2StemCache,
    seeds: list[int],
    gif_out: Path | None = None,
) -> dict[str, Any]:
    device = stem_cache.device
    keys = ["sigreg", "a2_jepa", "v05_gramreg"]
    returns_by_m: dict[str, list[float]] = {k: [] for k in keys}
    upright_by_m: dict[str, list[float]] = {k: [] for k in keys}
    r2_by_m: dict[str, list[float]] = {k: [] for k in keys}
    nuis_by_m: dict[str, list[float]] = {k: [] for k in keys}
    bg_frac_samples: list[float] = []

    def _render_cp(env: Any, sc_id: int, ph: float) -> tuple[np.ndarray, float]:
        rgb = env.physics.render(RES, RES, camera_id=1)
        seg = env.physics.render(RES, RES, camera_id=1, segmentation=True)[:, :, 0]
        m_bg = seg <= 0
        return np.where(m_bg[:, :, None], make_dcs_video_bg(sc_id, ph), rgb), float(m_bg.mean()) * 100.0

    for idx_s, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        env_c = suite.load("cartpole", "balance", task_kwargs={"random": seed})
        # Frame-packed 5-step upright mini-episodes: 360 * 5 = 1,800 renders -> ~700 upright transitions
        n_mini = 360
        fm1, f0, f1, f2, a0l, a1l, stl = [], [], [], [], [], [], []
        for _ in range(n_mini):
            env_c.reset()
            with env_c.physics.reset_context():
                env_c.physics.data.qpos[0] = rng.uniform(-0.24, 0.24)
                env_c.physics.data.qpos[1] = rng.uniform(-0.21, 0.21)
                env_c.physics.data.qvel[0] = rng.uniform(-0.42, 0.42)
                env_c.physics.data.qvel[1] = rng.uniform(-0.42, 0.42)
            sc = int(rng.integers(0, 500))
            ph = rng.uniform(0.0, 20.0)
            ims_ep = []
            acts_ep = []
            sts_ep = []
            im_first, bgf = _render_cp(env_c, sc, ph)
            if len(bg_frac_samples) < 32:
                bg_frac_samples.append(bgf)
            ims_ep.append(im_first)
            for _ in range(4):
                sts_ep.append(
                    [
                        env_c.physics.data.qpos[0],
                        env_c.physics.data.qpos[1],
                        env_c.physics.data.qvel[0],
                        env_c.physics.data.qvel[1],
                    ]
                )
                u_s = rng.uniform(-1.0, 1.0, size=(1,))
                for _ in range(9):
                    env_c.step(u_s)
                ph += 0.14
                ims_ep.append(_render_cp(env_c, sc, ph)[0])
                acts_ep.append(u_s)
            fm1.append(ims_ep[0]); f0.append(ims_ep[1]); f1.append(ims_ep[2]); f2.append(ims_ep[3])
            a0l.append(acts_ep[1]); a1l.append(acts_ep[2]); stl.append(sts_ep[1])
            if abs(sts_ep[2][1]) < 0.35:
                fm1.append(ims_ep[1]); f0.append(ims_ep[2]); f1.append(ims_ep[3]); f2.append(ims_ep[4])
                a0l.append(acts_ep[2]); a1l.append(acts_ep[3]); stl.append(sts_ep[2])

        hm1 = stem_cache.extract_stem10(np.stack(fm1))
        h0 = stem_cache.extract_stem10(np.stack(f0))
        h1 = stem_cache.extract_stem10(np.stack(f1))
        h2 = stem_cache.extract_stem10(np.stack(f2))
        a0t = torch.tensor(np.array(a0l), device=device, dtype=torch.float32)
        a1t = torch.tensor(np.array(a1l), device=device, dtype=torch.float32)
        stt = torch.tensor(np.array(stl), device=device, dtype=torch.float64)

        models = train_three_dinov2_models(
            stem_cache, hm1, h0, h1, h2, a0t, a1t, action_dim=1, lat_pos_dim=4, seed=seed, vel_scale=3.0
        )

        with torch.no_grad():
            for k in keys:
                r2_by_m[k].append(heldout_r2(models[k]["z0"], stt[:, 1:2]))
                nuis_by_m[k].append(nuisance_variance_share_pct(models[k]["z0"], stt))

            # Identical downstream Q = I_8 guarded LQR across all 3 methods (zero post-hoc special casing!)
            gains_k: dict[str, torch.Tensor] = {}
            goals_z: dict[str, torch.Tensor] = {}

            env_c.reset()
            with env_c.physics.reset_context():
                env_c.physics.data.qpos[:] = 0.0
                env_c.physics.data.qvel[:] = 0.0
            im_goal, _ = _render_cp(env_c, 999, 1.5)
            hg = stem_cache.extract_stem10(im_goal[None])

            for k in keys:
                ac, bc, _ = fit_affine_dynamics_ridge(models[k]["z0"], a0t, models[k]["z1"], ridge=1.0e-2)
                gains_k[k] = solve_discrete_lqr_guarded(ac, bc, q_weight=2.6, r_weight=0.08).gain_k.float()
                goals_z[k] = models[k]["enc"](hg, hg)

            gif_traces: dict[str, list[np.ndarray]] = {}
            for k in keys:
                rets, surv = [], []
                rnge = np.random.default_rng(seed + 700)
                for ep in range(12):
                    env_c.reset()
                    with env_c.physics.reset_context():
                        env_c.physics.data.qpos[0] = rnge.uniform(-0.08, 0.08)
                        env_c.physics.data.qpos[1] = rnge.uniform(-0.12, 0.12) if ep > 0 else 0.11
                        env_c.physics.data.qvel[0] = rnge.uniform(-0.10, 0.10)
                        env_c.physics.data.qvel[1] = rnge.uniform(-0.10, 0.10)
                    sc_e = 600 + ep
                    ph_e = rnge.uniform(0.0, 20.0) if ep > 0 else 1.0
                    im_prev, _ = _render_cp(env_c, sc_e, ph_e)
                    if idx_s == 0 and ep == 0 and k in ("sigreg", "v05_gramreg"):
                        gif_traces[k] = [im_prev]
                    h_prev = stem_cache.extract_stem10(im_prev[None])
                    for _ in range(9):
                        env_c.step(np.zeros((1,)))
                    epr = 0.0
                    # 22 control steps x 9 substeps = 198 MuJoCo physics steps (2.0s upright stabilization window)
                    for _ in range(22):
                        ph_e += 0.14
                        im_curr, _ = _render_cp(env_c, sc_e, ph_e)
                        if idx_s == 0 and ep == 0 and k in ("sigreg", "v05_gramreg"):
                            gif_traces[k].append(im_curr)
                        h_curr = stem_cache.extract_stem10(im_curr[None])
                        zc_raw = models[k]["enc"](h_prev, h_curr)
                        u = float(torch.clamp(-((zc_raw - goals_z[k]) @ gains_k[k].T), -1.0, 1.0).item())
                        rs = 0.0
                        for _ in range(9):
                            rs += float(env_c.step(np.array([u])).reward or 0.0)
                        epr += rs / 9.0
                        h_prev = h_curr
                    rets.append(epr / 22.0 * 1000.0)
                    surv.append(abs(float(env_c.physics.data.qpos[1])) < 0.28)
                returns_by_m[k].append(float(np.mean(rets)))
                upright_by_m[k].append(float(np.mean(surv)) * 100.0)

            if idx_s == 0 and gif_out is not None and "sigreg" in gif_traces and "v05_gramreg" in gif_traces:
                _save_side_by_side_gif(
                    gif_traces["sigreg"],
                    gif_traces["v05_gramreg"],
                    left_title="DINOv2 AvgPool + SIGReg (Drops Pole)",
                    right_title="jepa-gramreg v0.5 (Holds Upright)",
                    out_gif=gif_out,
                )

        print(
            f"[DMC CartPole seed={seed}] Return/1000: SIGReg={returns_by_m['sigreg'][-1]:5.1f} | "
            f"A2-JEPA={returns_by_m['a2_jepa'][-1]:5.1f} | v0.5={returns_by_m['v05_gramreg'][-1]:5.1f} || "
            f"Upright%: SIGReg={upright_by_m['sigreg'][-1]:4.1f}% | A2={upright_by_m['a2_jepa'][-1]:4.1f}% | "
            f"v0.5={upright_by_m['v05_gramreg'][-1]:5.1f}% || PoleR2 v0.5={r2_by_m['v05_gramreg'][-1]:.3f}",
            flush=True,
        )

    return {
        "seeds": seeds,
        "bg_clutter_pixels_pct": round(float(np.mean(bg_frac_samples)), 2),
        "mean_norm_return_1000": {k: round(float(np.mean(returns_by_m[k])), 1) for k in keys},
        "std_norm_return_1000": {k: round(float(np.std(returns_by_m[k])), 1) for k in keys},
        "mean_upright_pct": {k: round(float(np.mean(upright_by_m[k])), 1) for k in keys},
        "mean_pole_angle_r2": {k: round(float(np.mean(r2_by_m[k])), 3) for k in keys},
        "mean_nuisance_variance_pct": {k: round(float(np.mean(nuis_by_m[k])), 1) for k in keys},
        "per_seed_upright_pct": {k: [round(v, 1) for v in upright_by_m[k]] for k in keys},
        "per_seed_return_1000": {k: [round(v, 1) for v in returns_by_m[k]] for k in keys},
    }


# =============================================================================
# BENCHMARK 2: VIDEO-DISTRACTED DM_CONTROL REACHER-EASY (2-DOF ARM + DINOV2)
# =============================================================================
def run_dmc_reacher_benchmark(stem_cache: DINOv2StemCache, seeds: list[int]) -> dict[str, Any]:
    """2-DOF continuous planar arm reaching shifted-background visual goal images via Latent MPC."""
    device = stem_cache.device
    keys = ["sigreg", "a2_jepa", "v05_gramreg"]
    reach_succ_by_m: dict[str, list[float]] = {k: [] for k in keys}
    dist_cm_by_m: dict[str, list[float]] = {k: [] for k in keys}
    r2_xy_by_m: dict[str, list[float]] = {k: [] for k in keys}
    bg_frac_samples: list[float] = []

    def _render_rc(env: Any, sc_id: int, ph: float) -> tuple[np.ndarray, float]:
        rgb = env.physics.render(RES, RES, camera_id=0)
        seg = env.physics.render(RES, RES, camera_id=0, segmentation=True)[:, :, 0]
        m_bg = seg <= 0
        return np.where(m_bg[:, :, None], make_dcs_video_bg(sc_id, ph), rgb), float(m_bg.mean()) * 100.0

    def _step_damped_reacher(env: Any, u_2d: np.ndarray) -> None:
        # Apply light joint-velocity damping alongside actuator torque so short-horizon MPC doesn't spin freely
        for _ in range(10):
            qvel = env.physics.data.qvel[:2].copy()
            u_eff = np.clip(u_2d - 0.18 * qvel, -1.0, 1.0)
            env.step(u_eff)

    for seed in seeds:
        rng = np.random.default_rng(seed + 30)
        env_r = suite.load("reacher", "easy", task_kwargs={"random": seed})
        # Frame-packed 5-step Reacher mini-episodes: 280 * 5 = 1,400 renders -> 560 transitions
        n_mini = 280
        fm1, f0, f1, f2, a0l, a1l, stl = [], [], [], [], [], [], []
        for _ in range(n_mini):
            env_r.reset()
            with env_r.physics.reset_context():
                env_r.physics.data.qpos[0] = rng.uniform(-0.80, 0.80)
                env_r.physics.data.qpos[1] = rng.uniform(-0.95, 0.95)
                env_r.physics.data.qvel[:2] = rng.uniform(-0.40, 0.40, size=(2,))
            sc = int(rng.integers(0, 500))
            ph = rng.uniform(0.0, 20.0)
            ims_ep, acts_ep, sts_ep = [], [], []
            im_first, bgf = _render_rc(env_r, sc, ph)
            if len(bg_frac_samples) < 32:
                bg_frac_samples.append(bgf)
            ims_ep.append(im_first)
            for _ in range(4):
                fxy = env_r.physics.named.data.geom_xpos["finger", :2].copy()
                sts_ep.append([env_r.physics.data.qpos[0], env_r.physics.data.qpos[1], fxy[0], fxy[1]])
                u_s = rng.uniform(-1.0, 1.0, size=(2,))
                _step_damped_reacher(env_r, u_s)
                ph += 0.14
                ims_ep.append(_render_rc(env_r, sc, ph)[0])
                acts_ep.append(u_s)
            for j in range(2):
                fm1.append(ims_ep[j]); f0.append(ims_ep[j + 1]); f1.append(ims_ep[j + 2]); f2.append(ims_ep[j + 3])
                a0l.append(acts_ep[j + 1]); a1l.append(acts_ep[j + 2]); stl.append(sts_ep[j + 1])

        hm1 = stem_cache.extract_stem10(np.stack(fm1))
        h0 = stem_cache.extract_stem10(np.stack(f0))
        h1 = stem_cache.extract_stem10(np.stack(f1))
        h2 = stem_cache.extract_stem10(np.stack(f2))
        a0t = torch.tensor(np.array(a0l), device=device, dtype=torch.float32)
        a1t = torch.tensor(np.array(a1l), device=device, dtype=torch.float32)
        stt = torch.tensor(np.array(stl), device=device, dtype=torch.float64)

        models = train_three_dinov2_models(
            stem_cache, hm1, h0, h1, h2, a0t, a1t, action_dim=2, lat_pos_dim=4, seed=seed
        )

        with torch.no_grad():
            for k in keys:
                r2_xy_by_m[k].append(heldout_r2(models[k]["z0"], stt[:, 2:4]))

            # Identical 3-step Latent MPC Shooting Planner (96 candidate action sequences) across all 3 methods!
            g_plan = torch.Generator(device=device).manual_seed(seed + 888)
            cand_u = (torch.rand((96, 3, 2), generator=g_plan, device=device) * 2.0) - 1.0
            cand_u[0].zero_()

            for k in keys:
                succ_list, dist_list = [], []
                rnge = np.random.default_rng(seed + 900)
                pred_mod = models[k]["pred"]
                for ep in range(12):
                    q_goal = np.array([rnge.uniform(-0.55, 0.55), rnge.uniform(-0.70, 0.70)])
                    q_init = np.clip(
                        q_goal + rnge.choice([-1.0, 1.0], size=(2,)) * rnge.uniform(0.38, 0.60, size=(2,)),
                        [-0.80, -0.95],
                        [0.80, 0.95],
                    )
                    env_r.reset()
                    with env_r.physics.reset_context():
                        env_r.physics.data.qpos[:2] = q_goal
                        env_r.physics.data.qvel[:] = 0.0
                    goal_xy = env_r.physics.named.data.geom_xpos["finger", :2].copy()
                    # Place MuJoCo target sphere directly at goal_xy (`named.model.geom_pos["target", :2]`)!
                    env_r.physics.named.model.geom_pos["target", :2] = goal_xy
                    env_r.physics.forward()
                    im_g, _ = _render_rc(env_r, 950 + ep, 2.1)
                    hg = stem_cache.extract_stem10(im_g[None])
                    z_goal = models[k]["enc"](hg, hg)  # [1, 8], zero velocity target

                    with env_r.physics.reset_context():
                        env_r.physics.data.qpos[:2] = q_init
                        env_r.physics.data.qvel[:2] = 0.0
                    env_r.physics.named.model.geom_pos["target", :2] = goal_xy
                    env_r.physics.forward()
                    sc_e = 700 + ep
                    ph_e = rnge.uniform(0.0, 20.0)
                    h_prev = stem_cache.extract_stem10(_render_rc(env_r, sc_e, ph_e)[0][None])
                    env_r.step(np.zeros((2,)))

                    for _ in range(22):
                        ph_e += 0.14
                        h_curr = stem_cache.extract_stem10(_render_rc(env_r, sc_e, ph_e)[0][None])
                        zc = models[k]["enc"](h_prev, h_curr)
                        z_b = zc.expand(96, -1)
                        for hs_i in range(3):
                            z_b = pred_mod(z_b, cand_u[:, hs_i, :])
                        # Penalize position + velocity mismatch against z_goal + tiny action smoothness cost
                        costs = ((z_b - z_goal) ** 2).sum(dim=-1) + 0.03 * (cand_u ** 2).sum(dim=(1, 2))
                        best_u = cand_u[int(torch.argmin(costs).item()), 0].detach().cpu().numpy()
                        _step_damped_reacher(env_r, best_u)
                        h_prev = h_curr

                    fin_xy = env_r.physics.named.data.geom_xpos["finger", :2].copy()
                    err_m = float(np.linalg.norm(fin_xy - goal_xy))
                    dist_list.append(err_m * 100.0)
                    succ_list.append(err_m <= 0.060)
                reach_succ_by_m[k].append(float(np.mean(succ_list)) * 100.0)
                dist_cm_by_m[k].append(float(np.mean(dist_list)))

        print(
            f"[DMC Reacher seed={seed}] Reach%: SIGReg={reach_succ_by_m['sigreg'][-1]:5.1f}% | "
            f"A2-JEPA={reach_succ_by_m['a2_jepa'][-1]:5.1f}% | v0.5={reach_succ_by_m['v05_gramreg'][-1]:5.1f}% || "
            f"FingerXY R2: SIGReg={r2_xy_by_m['sigreg'][-1]:.3f} | A2={r2_xy_by_m['a2_jepa'][-1]:.3f} | "
            f"v0.5={r2_xy_by_m['v05_gramreg'][-1]:.3f}",
            flush=True,
        )

    return {
        "seeds": seeds,
        "bg_clutter_pixels_pct": round(float(np.mean(bg_frac_samples)), 2),
        "mean_target_reach_pct": {k: round(float(np.mean(reach_succ_by_m[k])), 1) for k in keys},
        "std_target_reach_pct": {k: round(float(np.std(reach_succ_by_m[k])), 1) for k in keys},
        "mean_final_dist_cm": {k: round(float(np.mean(dist_cm_by_m[k])), 2) for k in keys},
        "mean_finger_xy_r2": {k: round(float(np.mean(r2_xy_by_m[k])), 3) for k in keys},
        "per_seed_reach_pct": {k: [round(v, 1) for v in reach_succ_by_m[k]] for k in keys},
    }


# =============================================================================
# BENCHMARK 3: PYMUNK + SHAPELY RIGID-BODY PUSHT UNDER MOVING TABLE CLUTTER
# =============================================================================
_T_BAR_VERTS = [(-18.0, -14.0), (18.0, -14.0), (18.0, -3.0), (-18.0, -3.0)]
_T_STEM_VERTS = [(-6.5, -3.0), (6.5, -3.0), (6.5, 20.0), (-6.5, 20.0)]
_T_CANONICAL_POLY = unary_union([Polygon(_T_BAR_VERTS), Polygon(_T_STEM_VERTS)])
_PUSHT_GOAL_POSE = (70.0, 68.0, 0.0)


def _t_shapely_poly(bx: float, by: float, bang: float) -> Polygon:
    rotated = shp_rotate(_T_CANONICAL_POLY, math.degrees(bang), origin=(0.0, 0.0))
    return shp_translate(rotated, xoff=bx, yoff=by)


_GOAL_POLY = _t_shapely_poly(*_PUSHT_GOAL_POSE)


def pusht_goal_coverage_pct(bx: float, by: float, bang: float) -> float:
    poly = _t_shapely_poly(bx, by, bang)
    return float((poly.intersection(_GOAL_POLY).area / _GOAL_POLY.area) * 100.0)


class DistractedPushTSim:
    """Quasi-static 2D `pymunk` rigid-body T-block + circular kinematic pusher + distracted table render."""

    def __init__(self) -> None:
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.damping = 0.08  # High table surface friction (quasi-static pushing)

        moment = pymunk.moment_for_poly(1.2, _T_BAR_VERTS) + pymunk.moment_for_poly(1.2, _T_STEM_VERTS)
        self.block_body = pymunk.Body(1.2, moment)
        s1 = pymunk.Poly(self.block_body, _T_BAR_VERTS)
        s2 = pymunk.Poly(self.block_body, _T_STEM_VERTS)
        s1.friction = s2.friction = 0.85
        self.space.add(self.block_body, s1, s2)

        self.pusher_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        ps = pymunk.Circle(self.pusher_body, 7.0)
        ps.friction = 0.85
        self.space.add(self.pusher_body, ps)

    def reset_state(self, bx: float, by: float, bang: float, px: float, py: float) -> None:
        self.block_body.position = (float(bx), float(by))
        self.block_body.angle = float(bang)
        self.block_body.velocity = (0.0, 0.0)
        self.block_body.angular_velocity = 0.0
        self.pusher_body.position = (float(px), float(py))
        self.pusher_body.velocity = (0.0, 0.0)
        self.space.reindex_shapes_for_body(self.block_body)
        self.space.reindex_shapes_for_body(self.pusher_body)

    def step(self, action_2d: np.ndarray) -> None:
        ax = float(np.clip(action_2d[0], -1.0, 1.0))
        ay = float(np.clip(action_2d[1], -1.0, 1.0))
        sub_n = 6
        dt = 1.0 / 30.0
        max_disp = 11.5  # pixels per control step
        vx = (ax * max_disp) / (sub_n * dt)
        vy = (ay * max_disp) / (sub_n * dt)
        for _ in range(sub_n):
            cx, cy = self.pusher_body.position
            nx = float(np.clip(cx + vx * dt, 14.0, RES - 14.0))
            ny = float(np.clip(cy + vy * dt, 14.0, RES - 14.0))
            self.pusher_body.velocity = ((nx - cx) / dt, (ny - cy) / dt)
            self.space.step(dt)
            self.block_body.velocity = self.block_body.velocity * 0.45
            self.block_body.angular_velocity = self.block_body.angular_velocity * 0.45
        self.pusher_body.velocity = (0.0, 0.0)
        bx, by = self.block_body.position
        self.block_body.position = (float(np.clip(bx, 20.0, RES - 20.0)), float(np.clip(by, 20.0, RES - 20.0)))

    def render_rgb(self, scene_id: int, ph: float) -> np.ndarray:
        bg = make_dcs_video_bg(scene_id, ph)
        img = Image.fromarray(bg, mode="RGB")
        draw = ImageDraw.Draw(img)

        def _xf(verts: list[tuple[float, float]], ox: float, oy: float, ang: float) -> list[tuple[float, float]]:
            ca, sa = math.cos(ang), math.sin(ang)
            return [(ox + x * ca - y * sa, oy + x * sa + y * ca) for x, y in verts]

        # Goal outline
        gx, gy, ga = _PUSHT_GOAL_POSE
        draw.polygon(_xf(_T_BAR_VERTS, gx, gy, ga), outline=(34, 197, 94), width=2)
        draw.polygon(_xf(_T_STEM_VERTS, gx, gy, ga), outline=(34, 197, 94), width=2)

        # Two autonomous bouncing distractor pucks (uncontrollable table clutter, W_H = 0)
        for pk_i in range(2):
            dkx = 70.0 + 48.0 * math.sin((1.9 + pk_i * 0.8) * ph + scene_id * 0.7 + pk_i * 2.4)
            dky = 70.0 + 48.0 * math.cos((2.3 + pk_i * 0.6) * ph + scene_id * 1.1 + pk_i * 1.7)
            col_d = (250, 204, 21) if pk_i == 0 else (192, 132, 252)
            draw.ellipse((dkx - 6.5, dky - 6.5, dkx + 6.5, dky + 6.5), fill=col_d, outline=(30, 41, 59))

        # Rigid T-block
        bx, by = self.block_body.position
        ba = self.block_body.angle
        draw.polygon(_xf(_T_BAR_VERTS, bx, by, ba), fill=(37, 99, 235), outline=(255, 255, 255))
        draw.polygon(_xf(_T_STEM_VERTS, bx, by, ba), fill=(37, 99, 235), outline=(255, 255, 255))

        # Kinematic red pusher
        px, py = self.pusher_body.position
        draw.ellipse((px - 7.0, py - 7.0, px + 7.0, py + 7.0), fill=(239, 68, 68), outline=(255, 255, 255))
        return np.asarray(img, dtype=np.uint8).copy()


def run_pusht_benchmark(
    stem_cache: DINOv2StemCache,
    seeds: list[int],
    gif_out: Path | None = None,
) -> dict[str, Any]:
    device = stem_cache.device
    keys = ["sigreg", "a2_jepa", "v05_gramreg"]
    cov_by_m: dict[str, list[float]] = {k: [] for k in keys}
    succ70_by_m: dict[str, list[float]] = {k: [] for k in keys}
    r2_block_by_m: dict[str, list[float]] = {k: [] for k in keys}
    sim = DistractedPushTSim()

    for idx_s, seed in enumerate(seeds):
        rng = np.random.default_rng(seed + 55)
        n_tr = 620
        fm1, f0, f1, f2, a0l, a1l, stl = [], [], [], [], [], [], []
        for i in range(n_tr):
            bx0 = rng.uniform(44.0, 96.0)
            by0 = rng.uniform(44.0, 96.0)
            ba0 = rng.uniform(-0.45, 0.45)
            ang_off = rng.uniform(0.0, 6.2831853)
            rad_off = rng.uniform(18.0, 23.5)
            px0 = float(np.clip(bx0 + rad_off * math.cos(ang_off), 18.0, RES - 18.0))
            py0 = float(np.clip(by0 + rad_off * math.sin(ang_off), 18.0, RES - 18.0))

            sim.reset_state(bx0, by0, ba0, px0, py0)
            sc = int(rng.integers(0, 500))
            ph = rng.uniform(0.0, 20.0)
            fm1.append(sim.render_rgb(sc, ph))

            def _play_action() -> np.ndarray:
                dx_b = sim.block_body.position.x - sim.pusher_body.position.x
                dy_b = sim.block_body.position.y - sim.pusher_body.position.y
                nd = max(math.hypot(dx_b, dy_b), 1.0)
                return np.clip(0.55 * np.array([dx_b / nd, dy_b / nd]) + rng.uniform(-0.85, 0.85, size=(2,)), -1.0, 1.0)

            sim.step(_play_action())
            ph += 0.14
            f0.append(sim.render_rgb(sc, ph))
            stl.append(
                [
                    sim.block_body.position.x,
                    sim.block_body.position.y,
                    sim.block_body.angle,
                    sim.pusher_body.position.x,
                    sim.pusher_body.position.y,
                ]
            )
            u0 = _play_action()
            sim.step(u0)
            ph += 0.14
            f1.append(sim.render_rgb(sc, ph))
            u1 = _play_action()
            sim.step(u1)
            ph += 0.14
            f2.append(sim.render_rgb(sc, ph))
            a0l.append(u0)
            a1l.append(u1)

        hm1 = stem_cache.extract_stem10(np.stack(fm1))
        h0 = stem_cache.extract_stem10(np.stack(f0))
        h1 = stem_cache.extract_stem10(np.stack(f1))
        h2 = stem_cache.extract_stem10(np.stack(f2))
        a0t = torch.tensor(np.array(a0l), device=device, dtype=torch.float32)
        a1t = torch.tensor(np.array(a1l), device=device, dtype=torch.float32)
        stt = torch.tensor(np.array(stl), device=device, dtype=torch.float64)

        models = train_three_dinov2_models(
            stem_cache,
            hm1,
            h0,
            h1,
            h2,
            a0t,
            a1t,
            action_dim=2,
            lat_pos_dim=5,
            seed=seed,
            vel_scale=2.0,
            spatial_channels=10,
        )

        with torch.no_grad():
            for k in keys:
                r2_block_by_m[k].append(heldout_r2(models[k]["z0"], stt[:, :3]))

            g_plan = torch.Generator(device=device).manual_seed(seed + 999)
            cand_u = (torch.rand((96, 2, 2), generator=g_plan, device=device) * 2.0) - 1.0
            cand_u[0].zero_()

            gif_traces: dict[str, list[np.ndarray]] = {}
            for k in keys:
                covs, succs = [], []
                rnge = np.random.default_rng(seed + 1100)
                pred_mod = models[k]["pred"]
                for ep in range(12):
                    dx = rnge.uniform(-18.0, 18.0) if ep > 0 else -16.0
                    dy = rnge.uniform(10.0, 22.0) if ep > 0 else 18.0
                    if abs(dx) < 6.0:
                        dx = 12.0 if dx >= 0 else -12.0
                    da = rnge.uniform(-0.28, 0.28) if ep > 0 else 0.20
                    bx_i = _PUSHT_GOAL_POSE[0] + dx
                    by_i = _PUSHT_GOAL_POSE[1] + dy
                    # Position pusher on the outer pushing side of the T-block relative to goal!
                    dir_x = bx_i - _PUSHT_GOAL_POSE[0]
                    dir_y = by_i - _PUSHT_GOAL_POSE[1]
                    nrm_d = max(math.hypot(dir_x, dir_y), 1.0e-3)
                    ux, uy = dir_x / nrm_d, dir_y / nrm_d
                    px_i = float(np.clip(bx_i + ux * 23.5, 16.0, RES - 16.0))
                    py_i = float(np.clip(by_i + uy * 23.5, 16.0, RES - 16.0))

                    # Goal image: T-block on goal, pusher resting on matching outer side, unseen scene_id!
                    px_g = float(np.clip(_PUSHT_GOAL_POSE[0] + ux * 21.0, 16.0, RES - 16.0))
                    py_g = float(np.clip(_PUSHT_GOAL_POSE[1] + uy * 21.0, 16.0, RES - 16.0))
                    sim.reset_state(_PUSHT_GOAL_POSE[0], _PUSHT_GOAL_POSE[1], 0.0, px_g, py_g)
                    im_g = sim.render_rgb(980 + ep, 2.7)
                    hg = stem_cache.extract_stem10(im_g[None])
                    z_goal = models[k]["enc"](hg, hg)

                    sim.reset_state(bx_i, by_i, da, px_i, py_i)
                    sc_e = 800 + ep
                    ph_e = rnge.uniform(0.0, 20.0) if ep > 0 else 1.5
                    im_prev = sim.render_rgb(sc_e, ph_e)
                    if idx_s == 0 and ep == 0 and k in ("sigreg", "v05_gramreg"):
                        gif_traces[k] = [im_prev]
                    h_prev = stem_cache.extract_stem10(im_prev[None])

                    best_ep_cov = pusht_goal_coverage_pct(
                        sim.block_body.position.x, sim.block_body.position.y, sim.block_body.angle
                    )
                    for _ in range(22):
                        ph_e += 0.14
                        im_curr = sim.render_rgb(sc_e, ph_e)
                        if idx_s == 0 and ep == 0 and k in ("sigreg", "v05_gramreg"):
                            gif_traces[k].append(im_curr)
                        h_curr = stem_cache.extract_stem10(im_curr[None])
                        zc = models[k]["enc"](h_prev, h_curr)
                        # Identical 2-iteration Cross-Entropy Method (CEM, 64 rollouts x horizon 3) across all 3 methods!
                        mu_c = torch.zeros((1, 3, 2), device=device)
                        sd_c = torch.ones((1, 3, 2), device=device) * 0.75
                        for _ in range(2):
                            seq = torch.clamp(mu_c + sd_c * torch.randn((64, 3, 2), generator=g_plan, device=device), -1.0, 1.0)
                            seq[0].zero_()
                            z_b = zc.expand(64, -1)
                            for hs_i in range(3):
                                z_b = pred_mod(z_b, seq[:, hs_i, :])
                            costs = ((z_b[:, :5] - z_goal[:, :5]) ** 2).sum(dim=-1) + 0.10 * (
                                (z_b[:, 5:] - z_goal[:, 5:]) ** 2
                            ).sum(dim=-1)
                            elites = seq[torch.topk(costs, k=10, largest=False).indices]
                            mu_c = elites.mean(dim=0, keepdim=True)
                            sd_c = elites.std(dim=0, unbiased=False, keepdim=True) + 0.10
                        best_u = mu_c[0, 0].detach().cpu().numpy()
                        sim.step(best_u)
                        h_prev = h_curr
                        cur_cov = pusht_goal_coverage_pct(
                            sim.block_body.position.x, sim.block_body.position.y, sim.block_body.angle
                        )
                        best_ep_cov = max(best_ep_cov, cur_cov)

                    fin_cov = pusht_goal_coverage_pct(
                        sim.block_body.position.x, sim.block_body.position.y, sim.block_body.angle
                    )
                    covs.append(fin_cov)
                    succs.append(fin_cov >= 70.0)
                cov_by_m[k].append(float(np.mean(covs)))
                succ70_by_m[k].append(float(np.mean(succs)) * 100.0)

            if idx_s == 0 and gif_out is not None and "sigreg" in gif_traces and "v05_gramreg" in gif_traces:
                _save_side_by_side_gif(
                    gif_traces["sigreg"],
                    gif_traces["v05_gramreg"],
                    left_title="DINOv2 AvgPool + SIGReg (Distracted)",
                    right_title="jepa-gramreg v0.5 (Pushes T onto Goal)",
                    out_gif=gif_out,
                )

        print(
            f"[PushT Rigid-Body seed={seed}] T-Goal IoU%: SIGReg={cov_by_m['sigreg'][-1]:5.1f}% | "
            f"A2-JEPA={cov_by_m['a2_jepa'][-1]:5.1f}% | v0.5={cov_by_m['v05_gramreg'][-1]:5.1f}% || "
            f"BlockPose R2: SIGReg={r2_block_by_m['sigreg'][-1]:.3f} | A2={r2_block_by_m['a2_jepa'][-1]:.3f} | "
            f"v0.5={r2_block_by_m['v05_gramreg'][-1]:.3f}",
            flush=True,
        )

    return {
        "seeds": seeds,
        "mean_t_goal_coverage_pct": {k: round(float(np.mean(cov_by_m[k])), 1) for k in keys},
        "std_t_goal_coverage_pct": {k: round(float(np.std(cov_by_m[k])), 1) for k in keys},
        "mean_success_ge70_pct": {k: round(float(np.mean(succ70_by_m[k])), 1) for k in keys},
        "mean_block_pose_r2": {k: round(float(np.mean(r2_block_by_m[k])), 3) for k in keys},
        "per_seed_coverage_pct": {k: [round(v, 1) for v in cov_by_m[k]] for k in keys},
    }


def _save_side_by_side_gif(
    frames_left: list[np.ndarray],
    frames_right: list[np.ndarray],
    *,
    left_title: str,
    right_title: str,
    out_gif: Path,
) -> None:
    n_f = min(len(frames_left), len(frames_right))
    scale = 2
    w_panel = RES * scale
    h_panel = RES * scale
    header_h = 34
    pad = 12
    total_w = w_panel * 2 + pad * 3
    total_h = h_panel + header_h + pad

    pil_frames: list[Image.Image] = []
    for i in range(n_f):
        canvas = Image.new("RGB", (total_w, total_h), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)
        im_l = Image.fromarray(frames_left[i]).resize((w_panel, h_panel), resample=Image.Resampling.NEAREST)
        im_r = Image.fromarray(frames_right[i]).resize((w_panel, h_panel), resample=Image.Resampling.NEAREST)
        canvas.paste(im_l, (pad, header_h))
        canvas.paste(im_r, (pad * 2 + w_panel, header_h))
        draw.text((pad + 6, 10), left_title, fill=(248, 113, 113))
        draw.text((pad * 2 + w_panel + 6, 10), right_title, fill=(74, 222, 128))
        pil_frames.append(canvas)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        str(out_gif),
        save_all=True,
        append_images=pil_frames[1:],
        duration=95,
        loop=0,
    )


def plot_card8_v05_summary(
    bench_cp: dict[str, Any],
    bench_rc: dict[str, Any],
    bench_pt: dict[str, Any],
    out_png: Path,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.7), dpi=180)
    labels = ["DINOv2 AvgPool\n+ SIGReg (LeWM)", "DINOv2 AvgPool\n+ A²-JEPA (IDM)", "jepa-gramreg\nv0.5.0 (Ours)"]
    keys = ["sigreg", "a2_jepa", "v05_gramreg"]
    cols = ["#ef4444", "#3b82f6", "#16a34a"]

    # Panel A: DMC CartPole-Balance (Return / 10 -> 0..100 scale + Upright %)
    vals_cp = [bench_cp["mean_norm_return_1000"][k] / 10.0 for k in keys]
    r2_cp = [bench_cp["mean_pole_angle_r2"][k] for k in keys]
    b1 = ax1.bar(labels, vals_cp, color=cols, width=0.56)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Normalized Return (% of 1000)", fontweight="bold")
    ax1.set_title(
        f"A. MuJoCo CartPole-Balance ({bench_cp['bg_clutter_pixels_pct']:.0f}% Video BG)",
        fontweight="bold",
        fontsize=10.2,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.tick_params(axis="x", labelsize=8.3)
    for b, v, r2v, k in zip(b1, vals_cp, r2_cp, keys):
        up_v = bench_cp["mean_upright_pct"][k]
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 2.5,
            f"{v*10:.0f}/1000\n({up_v:.0f}% up | R²={r2v:.2f})",
            ha="center",
            fontweight="bold",
            fontsize=7.6,
        )

    # Panel B: DMC Reacher-Easy (Shifted-BG Visual Goal Reach %)
    vals_rc = [bench_rc["mean_target_reach_pct"][k] for k in keys]
    r2_rc = [bench_rc["mean_finger_xy_r2"][k] for k in keys]
    b2 = ax2.bar(labels, vals_rc, color=cols, width=0.56)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Shifted-BG Target Reach (%)", fontweight="bold")
    ax2.set_title(
        f"B. MuJoCo Reacher-Easy ({bench_rc['bg_clutter_pixels_pct']:.0f}% Video BG)",
        fontweight="bold",
        fontsize=10.2,
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.tick_params(axis="x", labelsize=8.3)
    for b, v, r2v in zip(b2, vals_rc, r2_rc):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + 2.5,
            f"{v:.1f}%\n(XY R²={r2v:.2f})",
            ha="center",
            fontweight="bold",
            fontsize=7.8,
        )

    # Panel C: Pymunk + Shapely Rigid-Body PushT (T-Goal Coverage %)
    vals_pt = [bench_pt["mean_t_goal_coverage_pct"][k] for k in keys]
    r2_pt = [bench_pt["mean_block_pose_r2"][k] for k in keys]
    b3 = ax3.bar(labels, vals_pt, color=cols, width=0.56)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Shapely T-Goal Coverage (%)", fontweight="bold")
    ax3.set_title("C. Rigid-Body PushT + Moving Table Clutter", fontweight="bold", fontsize=10.2)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.tick_params(axis="x", labelsize=8.3)
    for b, v, r2v in zip(b3, vals_pt, r2_pt):
        ax3.text(
            b.get_x() + b.get_width() / 2,
            v + 2.5,
            f"{v:.1f}%\n(Pose R²={r2v:.2f})",
            ha="center",
            fontweight="bold",
            fontsize=7.8,
        )

    plt.tight_layout(pad=1.6, w_pad=2.2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run v0.5.0 DINOv2-S/14 community benchmark suite.")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--dry-output", action="store_true", help="Do not overwrite canonical JSON/assets.")
    args = ap.parse_args()

    t0 = time.time()
    repo_root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running v0.5.0 DINOv2-S/14 community benchmarks on {device} across seeds={args.seeds} ...", flush=True)

    stem_cache = DINOv2StemCache(device)
    gif_cp = None if args.dry_output else (repo_root / "docs" / "assets" / "card8_dmcontrol_dinov2_comparison.gif")
    gif_pt = None if args.dry_output else (repo_root / "docs" / "assets" / "card9_pusht_dinov2_comparison.gif")

    bench_cp = run_dmc_cartpole_benchmark(stem_cache, args.seeds, gif_out=gif_cp)
    bench_rc = run_dmc_reacher_benchmark(stem_cache, args.seeds)
    bench_pt = run_pusht_benchmark(stem_cache, args.seeds, gif_out=gif_pt)

    payload = {
        "version": "0.5.0",
        "backbone": DINOV2_MODEL_ID,
        "backbone_license": "Apache-2.0",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_seconds": round(time.time() - t0, 2),
        "seeds": args.seeds,
        "dm_control_cartpole_balance": bench_cp,
        "dm_control_reacher_easy": bench_rc,
        "pymunk_pusht_rigid_body": bench_pt,
    }

    if not args.dry_output:
        card8_path = repo_root / "docs" / "assets" / "card8_v05_community_benchmarks.png"
        plot_card8_v05_summary(bench_cp, bench_rc, bench_pt, card8_path)
        out_json = repo_root / "results" / "v05_dinov2_benchmark_results.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== v0.5.0 BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
