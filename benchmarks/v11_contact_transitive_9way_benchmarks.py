"""v1.1.0 Benchmark Suite: 9-Way Head-to-Head Contact-Transitive Controllability & Holonomic
Ego-Shadow Immunity (`Theorem 13`, `CTC-JEPA`) on `O(16)` Multi-Object Random Play and Pretrained
Meta `DINOv2-S/14` Closed-Loop `pymunk` `PushT`.

Evaluates all 9 self-supervised JEPA world-model families across 5 seeds (`11, 23, 37, 53, 71`):
  1. `lewm_sigreg`: LeWM (`SIGReg`, Maes et al., arXiv:2603.19312)
  2. `sadl`: SADL (`Slowness + VarCov`, Sun et al., arXiv:2611.21596, ICLR 2027)
  3. `motion_jepa_disreg`: MotionJEPA (`DISReg`, arXiv:2609.23881, ICLR 2027)
  4. `lpwm_rdmreg`: LpWM (`Sparse ReLU RDMReg + Jaccard`, Kuang et al., arXiv:2608.22764)
  5. `slow_svreg`: Slow SVReg (`Sliced Variance Floor + Slowness`, Ren et al., arXiv:2611.35007)
  6. `smwm_pure_idm`: SMWM (`Pure 1-Step IDM`, Ivashkov et al., arXiv:2606.20104)
  7. `cf_jepa`: CF-JEPA (`z_c/z_u IDM + GRL Factorization`, Byrd et al., arXiv:2610.00727)
  8. `v101_kalman_minimal`: `jepa-gramreg v1.0.1` (`KalmanMinimalGramReg`, Theorem 12 self-ablation)
  9. `v110_contact_transitive`: `jepa-gramreg v1.1.0` (`ContactTransitiveGramReg` / `CTC-JEPA`, Theorem 13)

Outputs:
  - `results/v11_contact_transitive_results.json`
  - `docs/assets/card14_v11_contact_transitive_9way.png`
  - `docs/assets/card14_v11_random_play_pusht.gif`
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

import v05_dinov2_community_benchmarks as b5
import v09_lerobot_benchmarks as b9
from jepa_gramreg import (
    ContactTransitiveGramReg,
    GatedResidualPredictor,
    KalmanMinimalGramReg,
    infer_contact_transitive_subspace,
    infer_kalman_task_subspace,
)

DEFAULT_SEEDS = [11, 23, 37, 53, 71]
RES = b5.RES
ALL_9_METHODS = [
    "lewm_sigreg",
    "sadl",
    "motion_jepa_disreg",
    "lpwm_rdmreg",
    "slow_svreg",
    "smwm_pure_idm",
    "cf_jepa",
    "v101_kalman_minimal",
    "v110_contact_transitive",
]


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.scale * grad_out, None


def _grad_reverse(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, scale)


def _var_cov_loss(z: torch.Tensor, std_target: float = 1.0) -> torch.Tensor:
    """Standard VICReg-style variance hinge + off-diagonal covariance decorrelation."""
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1.0e-4)
    l_var = F.relu(std_target - std).mean()
    n, d = zc.shape
    cov = (zc.T @ zc) / max(1.0, float(n - 1))
    off = cov - torch.diag(torch.diagonal(cov))
    l_cov = (off ** 2).sum() / float(d)
    return l_var + 0.08 * l_cov


def _sliced_var_floor_loss(z: torch.Tensor, g: torch.Generator, num_slices: int = 64) -> torch.Tensor:
    """Slow SVReg (Ren et al., arXiv:2611.35007): lower-bound sliced variance floor without isotropy ceiling."""
    zc = z - z.mean(dim=0, keepdim=True)
    dirs = torch.randn((zc.shape[1], num_slices), generator=g, device=z.device, dtype=z.dtype)
    dirs = dirs / torch.clamp(torch.linalg.norm(dirs, dim=0, keepdim=True), min=1.0e-8)
    proj_std = torch.sqrt((zc @ dirs).var(dim=0, unbiased=False) + 1.0e-4)
    return F.relu(1.0 - proj_std).mean()


def _lpwm_rdm_jaccard_loss(z0_pos: torch.Tensor, z1_pos: torch.Tensor) -> torch.Tensor:
    """LpWM (Kuang et al., arXiv:2608.22764): non-negative sparse half-Gaussian moment + temporal Jaccard."""
    m1 = z0_pos.mean(dim=0)
    m2 = (z0_pos ** 2).mean(dim=0)
    l_mom = ((m1 - 0.55) ** 2).mean() + ((m2 - 0.85) ** 2).mean()
    zc = z0_pos - m1.unsqueeze(0)
    cov = (zc.T @ zc) / max(1.0, float(z0_pos.shape[0] - 1))
    off = cov - torch.diag(torch.diagonal(cov))
    l_decorr = (off ** 2).sum() / float(z0_pos.shape[1])
    inter = torch.minimum(z0_pos, z1_pos).sum(dim=-1)
    union = torch.maximum(z0_pos, z1_pos).sum(dim=-1) + 1.0e-4
    l_jacc = (1.0 - inter / union).mean()
    return l_mom + 0.08 * l_decorr + 0.35 * l_jacc


def _spherical_kmeans_farthest(vecs: torch.Tensor, k: int, iters: int = 18) -> torch.Tensor:
    """Deterministic label-free spherical K-means (`[M, D] -> [k, D]`) with farthest-cosine seeding."""
    vn = F.normalize(vecs, dim=-1)
    m_n = int(vn.shape[0])
    if m_n <= k:
        pad = vn[:1].expand(max(0, k - m_n), -1)
        return F.normalize(torch.cat([vn, pad], dim=0), dim=-1)
    centers = [vn[0]]
    min_sim_to_any = vn @ centers[0]
    for _ in range(1, k):
        # Pick point with MINIMUM maximum cosine similarity to existing centers (farthest on S^{D-1})
        idx = int(torch.argmin(min_sim_to_any).item())
        c_new = vn[idx]
        centers.append(c_new)
        min_sim_to_any = torch.maximum(min_sim_to_any, vn @ c_new)
    c_mat = torch.stack(centers, dim=0)  # [k, D]
    for _ in range(iters):
        assign = torch.argmax(vn @ c_mat.T, dim=-1)
        new_c = []
        for j in range(k):
            mask_j = assign == j
            if bool(mask_j.any().item()):
                new_c.append(F.normalize(vn[mask_j].mean(dim=0), dim=-1))
            else:
                new_c.append(c_mat[j])
        c_mat = torch.stack(new_c, dim=0)
    return F.normalize(c_mat, dim=-1)


def _train_single_world_model(
    method: str,
    x0_tr: torch.Tensor,
    act_tr: torch.Tensor,
    x1_tr: torch.Tensor,
    *,
    d_lat: int,
    seed: int,
    steps: int = 320,
    batch_size: int = 768,
) -> tuple[nn.Linear, Any, nn.Module, nn.Module, torch.Tensor, dict[str, int]]:
    """Train one of the 9 matched-capacity JEPA world-model families (`d_in -> d_lat` bottleneck) on identical random play."""
    device = x0_tr.device
    d_in = int(x0_tr.shape[1])
    n_tr = int(x0_tr.shape[0])
    d_c = d_lat // 2

    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed)

    enc = nn.Linear(d_in, d_lat).to(device)
    with torch.no_grad():
        nn.init.orthogonal_(enc.weight)
        nn.init.zeros_(enc.bias)

    fwd = GatedResidualPredictor(d_lat, 2, hidden_dim=64).to(device)
    idm = nn.Sequential(nn.Linear(2 * d_lat, 64), nn.SiLU(), nn.Linear(64, 2)).to(device)

    fwd_c = GatedResidualPredictor(d_c, 2, hidden_dim=48).to(device)
    fwd_u = nn.Sequential(nn.Linear(d_lat - d_c, 48), nn.SiLU(), nn.Linear(48, d_lat - d_c)).to(device)
    idm_c = nn.Sequential(nn.Linear(2 * d_c, 48), nn.SiLU(), nn.Linear(48, 2)).to(device)
    adv_u = nn.Sequential(nn.Linear(2 * (d_lat - d_c), 48), nn.SiLU(), nn.Linear(48, 2)).to(device)

    kalman_reg = KalmanMinimalGramReg(
        horizon=4,
        nullspace_weight=0.90,
        ctrl_threshold_rel=1.0e-3,
        obs_mp_safety=1.50,
        obs_var_weight=0.90,
        min_var_per_ctrl_dim=0.85,
        supply_weight=0.0,
    )
    ctc_reg = ContactTransitiveGramReg(
        horizon=4,
        nullspace_weight=0.95,
        ctrl_threshold_rel=1.0e-3,
        passive_var_weight=0.90,
        obs_mp_safety=1.85,
        min_var_per_ctrl_dim=0.85,
        supply_weight=0.0,
        window_size=min(n_tr, 1280),
        force_cpu_eigh=True,
    )

    params = [
        *enc.parameters(),
        *fwd.parameters(),
        *idm.parameters(),
        *fwd_c.parameters(),
        *fwd_u.parameters(),
        *idm_c.parameters(),
        *adv_u.parameters(),
    ]
    lr_init = 2.8e-2 if method == "v110_contact_transitive" else 6.0e-3
    opt = torch.optim.AdamW(params, lr=lr_init, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    def _encode(x_in: torch.Tensor) -> torch.Tensor:
        raw = enc(x_in)
        return F.relu(raw) if method == "lpwm_rdmreg" else raw

    bsz = min(batch_size, n_tr)
    for _ in range(steps):
        ix = torch.randperm(n_tr, generator=g, device=device)[:bsz]
        opt.zero_grad()
        h0_b = x0_tr[ix]
        h1_b = x1_tr[ix]
        z0 = _encode(h0_b)
        z1 = _encode(h1_b)
        u_b = act_tr[ix]

        if method == "lewm_sigreg":
            l_pred = F.mse_loss(fwd(z0, u_b), z1)
            l_reg = b9._isotropic_sigreg_loss(z0)
            l_idm = F.mse_loss(idm(torch.cat([z0.detach(), (z1 - z0).detach()], dim=-1)), u_b)
            loss = 1.0 * l_pred + 3.5 * l_reg + 1.0 * l_idm
        elif method == "sadl":
            l_pred = F.mse_loss(fwd(z0, u_b), z1)
            l_slow = ((z1 - z0) ** 2).mean()
            l_vc = _var_cov_loss(z0)
            l_idm = F.mse_loss(idm(torch.cat([z0.detach(), (z1 - z0).detach()], dim=-1)), u_b)
            loss = 1.0 * l_pred + 0.85 * l_slow + 2.5 * l_vc + 1.0 * l_idm
        elif method == "motion_jepa_disreg":
            l_pred = F.mse_loss(fwd(z0, u_b), z1)
            l_dis = _var_cov_loss(z1 - z0, std_target=0.75) + 0.5 * _var_cov_loss(z0)
            l_idm = F.mse_loss(idm(torch.cat([z0.detach(), (z1 - z0).detach()], dim=-1)), u_b)
            loss = 1.0 * l_pred + 2.2 * l_dis + 1.0 * l_idm
        elif method == "lpwm_rdmreg":
            l_pred = F.mse_loss(fwd(z0, u_b), z1)
            l_rdm = _lpwm_rdm_jaccard_loss(z0, z1)
            l_idm = F.mse_loss(idm(torch.cat([z0.detach(), (z1 - z0).detach()], dim=-1)), u_b)
            loss = 1.0 * l_pred + 2.2 * l_rdm + 1.0 * l_idm
        elif method == "slow_svreg":
            l_pred = F.mse_loss(fwd(z0, u_b), z1)
            l_sv = _sliced_var_floor_loss(z0, g)
            l_slow = ((z1 - z0) ** 2).mean()
            l_idm = F.mse_loss(idm(torch.cat([z0.detach(), (z1 - z0).detach()], dim=-1)), u_b)
            loss = 1.0 * l_pred + 2.5 * l_sv + 0.35 * l_slow + 1.0 * l_idm
        elif method == "smwm_pure_idm":
            l_pred = F.mse_loss(fwd(z0, u_b), z1)
            l_idm = F.mse_loss(idm(torch.cat([z0, z1 - z0], dim=-1)), u_b)
            l_scale = 0.05 * ((z0.pow(2).mean(dim=-1) - 1.0) ** 2).mean()
            loss = 1.0 * l_pred + 2.5 * l_idm + l_scale
        elif method == "cf_jepa":
            zc0, zu0 = z0[:, :d_c], z0[:, d_c:]
            zc1, zu1 = z1[:, :d_c], z1[:, d_c:]
            l_pc = F.mse_loss(fwd_c(zc0, u_b), zc1)
            l_pu = F.mse_loss(fwd_u(zu0), zu1)
            l_ic = F.mse_loss(idm_c(torch.cat([zc0, zc1 - zc0], dim=-1)), u_b)
            zu_grl = _grad_reverse(torch.cat([zu0, zu1 - zu0], dim=-1), 1.0)
            l_iu = F.mse_loss(adv_u(zu_grl), u_b)
            l_vc = _var_cov_loss(z0)
            loss = 1.0 * (l_pc + l_pu) + 2.2 * l_ic + 1.0 * l_iu + 1.5 * l_vc
        elif method == "v101_kalman_minimal":
            l_pred = F.mse_loss(fwd(z0, u_b), z1)
            l_idm = F.mse_loss(idm(torch.cat([z0.detach(), (z1 - z0).detach()], dim=-1)), u_b) + 0.45 * F.mse_loss(
                idm(torch.cat([z0, z1 - z0], dim=-1)), u_b
            )
            l_reg = kalman_reg(z0, u_b, z1)
            loss = 0.5 * l_pred + 1.0 * l_idm + 2.8 * l_reg
        else:
            l_pred = F.mse_loss(fwd(z0, u_b), z1)
            l_idm = F.mse_loss(idm(torch.cat([z0.detach(), (z1 - z0).detach()], dim=-1)), u_b)
            l_reg = ctc_reg(z0, u_b, z1, h_t=h0_b, h_next=h1_b)
            loss = 0.35 * l_pred + 1.0 * l_idm + 2.8 * l_reg

        loss.backward()
        opt.step()
        sched.step()

    # Post-fit predictor & IDM cleanly on the learned frozen encoder so CEM planning evaluates representation quality fairly!
    enc.eval()
    opt_post = torch.optim.AdamW([*fwd.parameters(), *idm.parameters()], lr=4.0e-3)
    for _ in range(80):
        ix = torch.randint(0, n_tr, (bsz,), generator=g, device=device)
        opt_post.zero_grad()
        with torch.no_grad():
            z0f = _encode(x0_tr[ix])
            z1f = _encode(x1_tr[ix])
        lp = F.mse_loss(fwd(z0f, act_tr[ix]), z1f)
        li = F.mse_loss(idm(torch.cat([z0f, z1f - z0f], dim=-1)), act_tr[ix])
        (lp + li).backward()
        opt_post.step()

    fwd.eval()
    idm.eval()
    rank_info: dict[str, int] = {}
    with torch.no_grad():
        zt0 = _encode(x0_tr)
        zt1 = _encode(x1_tr)
        if method == "cf_jepa":
            p_mat = torch.zeros((d_lat, d_lat), device=device)
            p_mat[:d_c, :d_c] = torch.eye(d_c, device=device)
            rank_info["world_rank"] = d_c
        elif method == "v101_kalman_minimal":
            u_sub, _, _, kd = infer_kalman_task_subspace(
                zt0,
                act_tr,
                zt1,
                horizon=4,
                obs_mp_safety=1.30,
                obs_var_floor=0.10,
                obs_quench_deadzone=True,
                ctrl_quenched_var_floor=0.04,
            )
            p_mat = u_sub @ u_sub.T
            rank_info["ctrl_rank"] = int(kd.controllable_rank)
            rank_info["world_rank"] = int(kd.minimal_task_rank)
        elif method == "v110_contact_transitive":
            diag_last = ctc_reg.last_diagnostics
            c_rk = int(diag_last.controllable_rank) if diag_last is not None else 2
            ctc_rk = int(diag_last.contact_transitive_rank) if diag_last is not None else 0
            w_rk = min(d_lat, int(diag_last.world_rank)) if diag_last is not None else d_lat
            hp_rk = int(diag_last.holonomic_shadow_pruned_rank) if diag_last is not None else 0
            p_mat = torch.zeros((d_lat, d_lat), device=device)
            p_mat[:w_rk, :w_rk] = torch.eye(w_rk, device=device)
            rank_info["ctrl_rank"] = c_rk
            rank_info["ctc_rank"] = ctc_rk
            rank_info["world_rank"] = w_rk
            rank_info["holo_pruned"] = hp_rk
        else:
            p_mat = torch.eye(d_lat, device=device)
            rank_info["world_rank"] = d_lat

    return enc, _encode, fwd, idm, p_mat, rank_info


def evaluate_16d_9way_random_play(
    device: torch.device,
    seeds: list[int],
) -> dict[str, Any]:
    """Benchmark A: 9-method head-to-head on 16D O(16) reward-free random play + cast shadow + clutter."""
    methods = ALL_9_METHODS
    succ_2obj: dict[str, list[float]] = {m: [] for m in methods}
    objs_r2: dict[str, list[float]] = {m: [] for m in methods}
    arm_r2: dict[str, list[float]] = {m: [] for m in methods}
    shadow_leak_r2: dict[str, list[float]] = {m: [] for m in methods}
    nuis_pct: dict[str, list[float]] = {m: [] for m in methods}
    v101_ranks: list[int] = []
    v110_ctrl_ranks: list[int] = []
    v110_ctc_ranks: list[int] = []
    v110_world_ranks: list[int] = []
    v110_holo_pruned: list[int] = []

    d_in, d_lat = 16, 8
    n_tr = 1600

    for seed in seeds:
        g_data = torch.Generator(device=device).manual_seed(seed + 202)
        q_mix, _ = torch.linalg.qr(
            torch.randn((d_in, d_in), generator=g_data, device=device, dtype=torch.float64)
        )
        qf = q_mix.to(dtype=torch.float32)

        # 100% Undirected Random Play: zero goal policy, ~5% sparse collisions per passive block!
        arm0 = (torch.rand((n_tr, 2), generator=g_data, device=device) * 2.0 - 1.0) * 0.85
        act = torch.rand((n_tr, 2), generator=g_data, device=device) * 2.0 - 1.0
        obja0 = (torch.rand((n_tr, 2), generator=g_data, device=device) * 2.0 - 1.0) * 0.65
        objb0 = (torch.rand((n_tr, 2), generator=g_data, device=device) * 2.0 - 1.0) * 0.65

        hit_a = ((arm0[:, 1] > 0.68) & (act[:, 0].abs() > 0.50)).to(dtype=torch.float32).unsqueeze(-1)
        hit_b = ((arm0[:, 1] < -0.68) & (act[:, 1].abs() > 0.50)).to(dtype=torch.float32).unsqueeze(-1)

        arm1 = 0.80 * arm0 + 0.50 * act - 0.22 * (hit_a + hit_b) * act + 0.035 * torch.randn(
            (n_tr, 2), generator=g_data, device=device
        )
        obja1 = 0.992 * obja0 + hit_a * (0.60 * act) + 0.012 * torch.randn(
            (n_tr, 2), generator=g_data, device=device
        )
        objb1 = 0.992 * objb0 + hit_b * (0.60 * act) + 0.012 * torch.randn(
            (n_tr, 2), generator=g_data, device=device
        )

        # Holonomic curved overhead-lamp cast shadow: sh_t = psi(s_arm,t) + eps_t (zero independent memory,
        # 100% action-correlated on every step; s_arm and (s_arm^2 - E[s_arm^2]) are exact orthogonal 2D + 2D = 4D!).
        s2_mean = (arm0 ** 2).mean(dim=0, keepdim=True)
        sh_nl0 = 1.25 * (arm0 ** 2 - s2_mean) + 0.08 * torch.randn((n_tr, 2), generator=g_data, device=device)
        sh_nl1 = 1.25 * (arm1 ** 2 - s2_mean) + 0.08 * torch.randn((n_tr, 2), generator=g_data, device=device)
        sh0 = 1.35 * arm0 + sh_nl0
        sh1 = 1.35 * arm1 + sh_nl1

        wall0 = torch.randn((n_tr, 4), generator=g_data, device=device) * 3.8
        wall1 = 0.995 * wall0 + 0.25 * torch.randn((n_tr, 4), generator=g_data, device=device)
        tv0 = torch.randn((n_tr, 4), generator=g_data, device=device) * 3.8
        tv1 = 0.35 * tv0 + 3.5 * torch.randn((n_tr, 4), generator=g_data, device=device)

        x0_tr = torch.cat([arm0, obja0, objb0, sh0, wall0, tv0], dim=-1) @ qf
        x1_tr = torch.cat([arm1, obja1, objb1, sh1, wall1, tv1], dim=-1) @ qf
        objs_tr = torch.cat([obja0, objb0], dim=-1).double()
        arm_tr = arm0.double()
        sh_raw_tr = sh_nl0.double()

        # Held-out test room: shifted wallpaper + shifted TV + flipped overhead lamp (`-1.35 arm - 1.20 arm^2 + 1.25`)
        arm_te = (torch.rand((256, 2), generator=g_data, device=device) * 2.0 - 1.0) * 0.85
        obja_te = (torch.rand((256, 2), generator=g_data, device=device) * 2.0 - 1.0) * 0.65
        objb_te = (torch.rand((256, 2), generator=g_data, device=device) * 2.0 - 1.0) * 0.65
        sh_te_a = 1.35 * arm_te + 1.25 * (arm_te ** 2 - s2_mean) + 0.08 * torch.randn(
            (256, 2), generator=g_data, device=device
        )
        sh_te_b = -1.35 * arm_te - 1.20 * (arm_te ** 2 - s2_mean) + 1.25 + 0.08 * torch.randn(
            (256, 2), generator=g_data, device=device
        )
        wall_te_a = torch.randn((256, 4), generator=g_data, device=device) * 3.8
        wall_te_b = torch.randn((256, 4), generator=g_data, device=device) * 3.8 + 2.6
        tv_te_a = torch.randn((256, 4), generator=g_data, device=device) * 3.8
        tv_te_b = torch.randn((256, 4), generator=g_data, device=device) * 3.8 - 2.2

        x_te_a = torch.cat([arm_te, obja_te, objb_te, sh_te_a, wall_te_a, tv_te_a], dim=-1) @ qf
        x_te_b = torch.cat([arm_te, obja_te, objb_te, sh_te_b, wall_te_b, tv_te_b], dim=-1) @ qf
        objs_te = torch.cat([obja_te, objb_te], dim=-1).double()
        arm_te_d = arm_te.double()

        for m in methods:
            _, _encode_feat, _, _, p_mat, rk = _train_single_world_model(
                m, x0_tr, act, x1_tr, d_lat=d_lat, seed=seed, steps=460, batch_size=1024
            )
            if m == "v101_kalman_minimal":
                v101_ranks.append(rk["world_rank"])
            elif m == "v110_contact_transitive":
                v110_ctrl_ranks.append(rk["ctrl_rank"])
                v110_ctc_ranks.append(rk["ctc_rank"])
                v110_world_ranks.append(rk["world_rank"])
                v110_holo_pruned.append(rk["holo_pruned"])

            with torch.no_grad():
                zt0 = _encode_feat(x0_tr)
                za = _encode_feat(x_te_a) @ p_mat
                zb = _encode_feat(x_te_b) @ p_mat
                nuis_pct[m].append(b9._paired_background_nuisance_pct(za, zb))

                z_tr_p = (zt0 @ p_mat).double()
                z_te_p = zb.double()
                x_pr_tr = torch.cat([z_tr_p, torch.ones((n_tr, 1), device=device, dtype=torch.float64)], dim=-1)
                x_pr_te = torch.cat([z_te_p, torch.ones((256, 1), device=device, dtype=torch.float64)], dim=-1)
                reg_eye = 1.0e-1 * torch.eye(d_lat + 1, device=device, dtype=torch.float64)

                w_obj = torch.linalg.solve(x_pr_tr.T @ x_pr_tr + reg_eye, x_pr_tr.T @ objs_tr)
                objs_r2[m].append(max(0.0, b9._r2_score_tensors(x_pr_te @ w_obj, objs_te)))

                w_arm = torch.linalg.solve(x_pr_tr.T @ x_pr_tr + reg_eye, x_pr_tr.T @ arm_tr)
                arm_r2[m].append(max(0.0, b9._r2_score_tensors(x_pr_te @ w_arm, arm_te_d)))

                zc_tr = z_tr_p - z_tr_p.mean(dim=0, keepdim=True)
                shc = sh_raw_tr - sh_raw_tr.mean(dim=0, keepdim=True)
                armc = arm_tr - arm_tr.mean(dim=0, keepdim=True)
                sh_orth = shc - armc @ torch.linalg.lstsq(armc, shc).solution
                z_no_arm = zc_tr - armc @ torch.linalg.lstsq(armc, zc_tr).solution
                w_sh = torch.linalg.solve(
                    z_no_arm.T @ z_no_arm + 2.0e-2 * torch.eye(d_lat, device=device, dtype=torch.float64),
                    z_no_arm.T @ sh_orth,
                )
                shadow_leak_r2[m].append(max(0.0, b9._r2_score_tensors(z_no_arm @ w_sh, sh_orth)))

                # Few-shot (K = 64) 2-Object Sequential Reach in Shifted-BG + Flipped-Lamp Room!
                k_few = 64
                zf_few = (zt0[:k_few] @ p_mat).double()
                stage_few = (torch.arange(k_few, device=device) % 2).double().unsqueeze(-1)
                tgt_few = torch.where(stage_few < 0.5, obja0[:k_few].double(), objb0[:k_few].double())
                s_sign = 2.0 * stage_few - 1.0
                phi_few = torch.cat(
                    [zf_few, zf_few * s_sign, torch.ones((k_few, 1), device=device, dtype=torch.float64)],
                    dim=-1,
                )
                a_clean = 2.0 * (tgt_few - 0.80 * arm0[:k_few].double())
                w_skill = torch.linalg.solve(
                    phi_few.T @ phi_few + 2.0e-2 * torch.eye(phi_few.shape[1], device=device, dtype=torch.float64),
                    phi_few.T @ a_clean,
                ).to(dtype=torch.float32)

                g_eval = torch.Generator(device=device).manual_seed(seed + 909)
                n_ep = 100
                arm_c = (torch.rand((n_ep, 2), generator=g_eval, device=device) * 2.0 - 1.0) * 0.80
                oa_e = (torch.rand((n_ep, 2), generator=g_eval, device=device) * 2.0 - 1.0) * 0.65
                ob_e = (torch.rand((n_ep, 2), generator=g_eval, device=device) * 2.0 - 1.0) * 0.65
                wall_e = torch.randn((n_ep, 4), generator=g_eval, device=device) * 3.8 + 2.6
                tv_e = torch.randn((n_ep, 4), generator=g_eval, device=device) * 3.8 - 2.2
                ones_ep = torch.ones((n_ep, 1), device=device)

                for _ in range(16):
                    sh_e = -1.35 * arm_c - 1.20 * (arm_c ** 2 - s2_mean) + 1.25
                    x_obs = torch.cat([arm_c, oa_e, ob_e, sh_e, wall_e, tv_e], dim=-1) @ qf
                    z_c = _encode_feat(x_obs) @ p_mat
                    u_c = torch.clamp(torch.cat([z_c, -z_c, ones_ep], dim=-1) @ w_skill, -1.5, 1.5)
                    arm_c = 0.80 * arm_c + 0.50 * u_c
                    wall_e = 0.995 * wall_e + 0.25 * torch.randn((n_ep, 4), generator=g_eval, device=device)
                    tv_e = 0.35 * tv_e + 3.5 * torch.randn((n_ep, 4), generator=g_eval, device=device) - 1.4
                err_a = torch.linalg.norm(arm_c - oa_e, dim=-1)

                for _ in range(16):
                    sh_e = -1.35 * arm_c - 1.20 * (arm_c ** 2 - s2_mean) + 1.25
                    x_obs = torch.cat([arm_c, oa_e, ob_e, sh_e, wall_e, tv_e], dim=-1) @ qf
                    z_c = _encode_feat(x_obs) @ p_mat
                    u_c = torch.clamp(torch.cat([z_c, z_c, ones_ep], dim=-1) @ w_skill, -1.5, 1.5)
                    arm_c = 0.80 * arm_c + 0.50 * u_c
                    wall_e = 0.995 * wall_e + 0.25 * torch.randn((n_ep, 4), generator=g_eval, device=device)
                    tv_e = 0.35 * tv_e + 3.5 * torch.randn((n_ep, 4), generator=g_eval, device=device) - 1.4
                err_b = torch.linalg.norm(arm_c - ob_e, dim=-1)

                both_ok = ((err_a < 0.25) & (err_b < 0.25)).to(dtype=torch.float32).mean().item() * 100.0
                succ_2obj[m].append(float(both_ok))

        print(
            f"[9Way-16D seed={seed}] Reach%: "
            f"LeWM={succ_2obj['lewm_sigreg'][-1]:4.1f}% | "
            f"SADL={succ_2obj['sadl'][-1]:4.1f}% | "
            f"MotJEPA={succ_2obj['motion_jepa_disreg'][-1]:4.1f}% | "
            f"LpWM={succ_2obj['lpwm_rdmreg'][-1]:4.1f}% | "
            f"SVReg={succ_2obj['slow_svreg'][-1]:4.1f}% | "
            f"SMWM={succ_2obj['smwm_pure_idm'][-1]:4.1f}% | "
            f"CF-JEPA={succ_2obj['cf_jepa'][-1]:4.1f}% | "
            f"v1.0.1={succ_2obj['v101_kalman_minimal'][-1]:4.1f}% | "
            f"v1.1.0={succ_2obj['v110_contact_transitive'][-1]:4.1f}% "
            f"(rk={v110_ctrl_ranks[-1]}+{v110_ctc_ranks[-1]}={v110_world_ranks[-1]}, "
            f"objR2={objs_r2['v110_contact_transitive'][-1]:.3f}, "
            f"nuis={nuis_pct['v110_contact_transitive'][-1]:.1f}%)",
            flush=True,
        )

    return {
        "seeds": seeds,
        "methods": methods,
        "input_dim": d_in,
        "bottleneck_latent_dim": d_lat,
        "true_actuated_dim": 2,
        "true_contact_transitive_objects_dim": 4,
        "true_holonomic_shadow_dim": 2,
        "true_clutter_dim": 8,
        "v101_kalman_ranks": v101_ranks,
        "v110_ctrl_ranks": v110_ctrl_ranks,
        "v110_ctc_ranks": v110_ctc_ranks,
        "v110_world_ranks": v110_world_ranks,
        "v110_holonomic_pruned_ranks": v110_holo_pruned,
        "mean_2obj_shifted_room_success_pct": {m: round(float(np.mean(succ_2obj[m])), 1) for m in methods},
        "std_2obj_shifted_room_success_pct": {m: round(float(np.std(succ_2obj[m])), 1) for m in methods},
        "per_seed_2obj_shifted_room_success_pct": {m: [round(v, 1) for v in succ_2obj[m]] for m in methods},
        "mean_passive_objects_r2": {m: round(float(np.mean(objs_r2[m])), 3) for m in methods},
        "mean_actuated_arm_r2": {m: round(float(np.mean(arm_r2[m])), 3) for m in methods},
        "mean_nonlinear_shadow_leak_r2": {m: round(float(np.mean(shadow_leak_r2[m])), 3) for m in methods},
        "mean_shifted_room_and_lamp_nuisance_pct": {m: round(float(np.mean(nuis_pct[m])), 1) for m in methods},
    }


def evaluate_random_play_dinov2_pusht(
    stem_cache: b5.DINOv2StemCache,
    seeds: list[int],
    out_gif: Path,
) -> dict[str, Any]:
    """Benchmark B: All 9 JEPA families on Pretrained Meta DINOv2-S/14 Undirected Random-Play PushT."""
    device = stem_cache.device
    sim = b5.DistractedPushTSim()
    gx, gy, _ = b5._PUSHT_GOAL_POSE

    methods = ALL_9_METHODS
    iou_by_m: dict[str, list[float]] = {m: [] for m in methods}
    dist_by_m: dict[str, list[float]] = {m: [] for m in methods}
    nuis_by_m: dict[str, list[float]] = {m: [] for m in methods}
    block_r2_by_m: dict[str, list[float]] = {m: [] for m in methods}
    v101_ranks: list[int] = []
    v110_ctrl_ranks: list[int] = []
    v110_world_ranks: list[int] = []
    contact_fracs: list[float] = []
    gif_left: list[np.ndarray] = []
    gif_right: list[np.ndarray] = []

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 10, device=device),
        torch.linspace(-1.0, 1.0, 10, device=device),
        indexing="ij",
    )
    patch_grid = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)  # [100, 2]

    def _render_with_shadow(
        scene_id: int,
        ph: float,
        *,
        shifted_room: bool = False,
        lamp_gain_x: float = 18.0,
        lamp_gain_y: float = 16.0,
    ) -> np.ndarray:
        rgb = sim.render_rgb(scene_id, ph)
        bg_orig = b5.make_dcs_video_bg(scene_id, ph)
        is_bg = np.abs(rgb.astype(np.int16) - bg_orig.astype(np.int16)).sum(axis=-1) == 0
        if shifted_room:
            bg_use = np.clip(
                bg_orig.astype(np.float32) * 0.56 + np.array([65.0, -26.0, 58.0], dtype=np.float32),
                0.0,
                255.0,
            ).astype(np.uint8)
        else:
            bg_use = bg_orig.copy()

        px, py = sim.pusher_body.position
        nx_p = (float(px) - 70.0) / 45.0
        ny_p = (float(py) - 70.0) / 45.0
        sx = float(np.clip(70.0 + lamp_gain_x * nx_p + 15.0 * (nx_p ** 2 - 0.30), 12.0, RES - 12.0))
        sy = float(np.clip(70.0 + lamp_gain_y * ny_p + 14.0 * (ny_p ** 2 - 0.30), 12.0, RES - 12.0))
        bg_pil = Image.fromarray(bg_use, mode="RGB")
        dr = ImageDraw.Draw(bg_pil)
        dr.ellipse((sx - 11.0, sy - 9.0, sx + 11.0, sy + 9.0), fill=(22, 18, 30), outline=(245, 215, 70), width=2)
        bg_shadowed = np.asarray(bg_pil, dtype=np.uint8)
        return np.where(is_bg[..., None], bg_shadowed, rgb)

    for idx_s, seed in enumerate(seeds):
        rng = np.random.default_rng(seed + 505)
        n_tr = 1200
        imgs_0, imgs_1, acts_u, block_xy_list = [], [], [], []
        n_hits = 0

        # 100% UNDIRECTED RANDOM PLAY: zero goal knowledge, non-interpenetrating spawns -> ~10% natural contacts!
        for _ in range(n_tr):
            bx0 = float(rng.uniform(44.0, 96.0))
            by0 = float(rng.uniform(44.0, 96.0))
            ba0 = float(rng.uniform(-0.32, 0.32))
            if rng.random() < 0.78:
                # Free-space play spawn (no spawning inside the solid T-block!)
                px0, py0 = 20.0, 20.0
                for _ in range(25):
                    px0 = float(rng.uniform(18.0, RES - 18.0))
                    py0 = float(rng.uniform(18.0, RES - 18.0))
                    if math.hypot(px0 - bx0, py0 - by0) > 31.0:
                        break
            else:
                # Near-boundary play (random direction around T-block; 3 substeps -> ~16% natural rigid-body contacts!)
                ang_r = float(rng.uniform(-math.pi, math.pi))
                rad_r = float(rng.uniform(21.0, 26.0))
                px0 = float(np.clip(bx0 + rad_r * math.cos(ang_r), 18.0, RES - 18.0))
                py0 = float(np.clip(by0 + rad_r * math.sin(ang_r), 18.0, RES - 18.0))

            # Fixed training-room overhead lamp (+20, +18) -> true holonomic cast shadow psi(px, py)
            lx, ly = 20.0, 18.0
            u_cmd = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            sim.reset_state(bx0, by0, ba0, px0, py0)
            sc = int(rng.integers(0, 50))
            ph = float(rng.uniform(0.0, 20.0))
            imgs_0.append(_render_with_shadow(sc, ph, shifted_room=False, lamp_gain_x=lx, lamp_gain_y=ly))
            for _ in range(3):
                sim.step(u_cmd)
            bx1, by1 = sim.block_body.position
            if math.hypot(bx1 - bx0, by1 - by0) > 1.2:
                n_hits += 1
            imgs_1.append(_render_with_shadow(sc, ph + 0.18, shifted_room=False, lamp_gain_x=lx, lamp_gain_y=ly))
            acts_u.append(u_cmd)
            block_xy_list.append([bx0, by0])

        contact_fracs.append(round(100.0 * float(n_hits) / float(n_tr), 1))
        raw_t0 = stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(imgs_0))).float()[:, 1:, :]
        raw_t1 = stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(imgs_1))).float()[:, 1:, :]

        # Unsupervised Two-Stream DINOv2-S/14 Pre-Projector (zero labels!):
        #   Stream 1 (6D): Top-3 cross-room recurring, spatially-moving entity prototypes via spherical K-means
        #                  (automatically excludes static landmarks like the fixed center goal mark via std > 0.12,
        #                  recovering the 3 moving foreground entities: effector, cast shadow, and T-block!).
        #   Stream 2 (10D): Top-10 PCA components of DINOv2 spatial AvgPool tokens (high-variance moving video clutter).
        # Mixed by an arbitrary orthogonal matrix Q_vis in O(16) and compressed into a d_lat=6 bottleneck!
        with torch.no_grad():
            sal0 = raw_t0 - raw_t0.mean(dim=1, keepdim=True)
            sal_mag = sal0.norm(dim=-1)  # [N, 100]
            top_sal_thresh = torch.topk(sal_mag, k=10, dim=-1).values[:, -1:]
            is_sal = sal_mag >= top_sal_thresh

            cand_protos = _spherical_kmeans_farthest(sal0[is_sal][:6400], k=20, iters=22)  # [20, 384]
            tk_loc_all = F.normalize(raw_t0, dim=-1)
            cand_sim = torch.einsum("npd,kd->nkp", tk_loc_all, F.normalize(cand_protos, dim=-1))
            max_sim_per_frame = cand_sim.amax(dim=-1)  # [N, 20]
            cand_kp = torch.einsum("nkp,pc->nkc", F.softmax(cand_sim / 0.048, dim=-1), patch_grid)  # [N, 20, 2]
            kp_std = cand_kp.std(dim=0).mean(dim=-1)  # [20] -> >0.11 filters out fixed center goal tee (70,70)!

            q20_presence = torch.quantile(max_sim_per_frame, 0.20, dim=0)
            moving_score = torch.where(kp_std > 0.11, q20_presence, torch.full_like(q20_presence, -1.0))

            # Greedy non-redundant top-3 selection (require pairwise keypoint correlation < 0.80 so two prototypes
            # don't both lock onto the blue T-block while skipping the effector or cast shadow!)
            ord_fg = torch.argsort(moving_score, descending=True).tolist()
            chosen_fg: list[int] = []
            for idx_c in ord_fg:
                if len(chosen_fg) >= 3:
                    break
                kpc = cand_kp[:, idx_c, :]
                kpc_c = kpc - kpc.mean(dim=0, keepdim=True)
                redundant = False
                for prev_c in chosen_fg:
                    kpp = cand_kp[:, prev_c, :]
                    kpp_c = kpp - kpp.mean(dim=0, keepdim=True)
                    corr = float((kpc_c * kpp_c).sum().abs().item()) / (
                        float(torch.sqrt((kpc_c ** 2).sum() * (kpp_c ** 2).sum()).item()) + 1.0e-8
                    )
                    if corr > 0.78:
                        redundant = True
                        break
                if not redundant:
                    chosen_fg.append(idx_c)
            while len(chosen_fg) < 3:
                for idx_c in ord_fg:
                    if idx_c not in chosen_fg:
                        chosen_fg.append(idx_c)
                        break
            fg_protos = F.normalize(cand_protos[chosen_fg[:3]], dim=-1)  # [3, 384] -> 6D SpatialSoftArgmax

            avg0 = raw_t0.mean(dim=1)  # [N, 384]
            avg_mu = avg0.mean(dim=0, keepdim=True)
            _, _, vh_avg = torch.linalg.svd(avg0 - avg_mu, full_matrices=False)
            pca_bg = vh_avg[:10].T  # [384, 10]
            bg_rms = torch.clamp(((avg0 - avg_mu) @ pca_bg).std(dim=0, keepdim=True), min=1.0e-4)

            g_vis = torch.Generator(device=device).manual_seed(seed + 777)
            q_vis, _ = torch.linalg.qr(torch.randn((16, 16), generator=g_vis, device=device))

            def _extract_kp16(raw_tk: torch.Tensor) -> torch.Tensor:
                tk_loc = F.normalize(raw_tk, dim=-1)
                sim_m = torch.einsum("npd,kd->nkp", tk_loc, fg_protos) / 0.048
                w = F.softmax(sim_m, dim=-1)
                kp_fg = torch.einsum("nkp,pc->nkc", w, patch_grid).reshape(raw_tk.shape[0], 6) * 1.9
                bg_10 = (((raw_tk.mean(dim=1) - avg_mu) @ pca_bg) / bg_rms) * 3.6
                return torch.cat([kp_fg, bg_10], dim=-1) @ q_vis

            def _rgb_to_kp16(rgb_arr_u8: np.ndarray) -> torch.Tensor:
                tk = stem_cache.finish_frozen(stem_cache.extract_stem10(rgb_arr_u8[None])).float()[:, 1:, :]
                return _extract_kp16(tk)

            x0_v = _extract_kp16(raw_t0)
            x1_v = _extract_kp16(raw_t1)

        act_tr_t = torch.tensor(np.asarray(acts_u), device=device, dtype=torch.float32)
        block_xy_t = torch.tensor(np.asarray(block_xy_list), device=device, dtype=torch.float64)

        p_imgs_a, p_imgs_b, block_te_list = [], [], []
        for k_p in range(64):
            bx_p = 50.0 + (k_p % 8) * 5.5
            by_p = 50.0 + (k_p // 8) * 5.5
            ba_p = -0.25 + 0.08 * (k_p % 7)
            px_p = 26.0 + ((k_p * 13) % 88)
            py_p = 28.0 + ((k_p * 19) % 84)
            sim.reset_state(bx_p, by_p, ba_p, px_p, py_p)
            p_imgs_a.append(_render_with_shadow(5 + (k_p % 45), 1.2, shifted_room=False, lamp_gain_x=20.0, lamp_gain_y=18.0))
            p_imgs_b.append(_render_with_shadow(53 + (k_p % 45), 5.8, shifted_room=True, lamp_gain_x=-20.0, lamp_gain_y=-18.0))
            block_te_list.append([bx_p, by_p])
        tok_pa = stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(p_imgs_a))).float()[:, 1:, :]
        tok_pb = stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(p_imgs_b))).float()[:, 1:, :]
        x_pa = _extract_kp16(tok_pa)
        x_pb = _extract_kp16(tok_pb)
        block_te_t = torch.tensor(np.asarray(block_te_list), device=device, dtype=torch.float64)
        d_lat_v = 6

        # Pre-generate K=144 few-shot 2-stage Approach-and-Push RGB skill frames in training room (lamp=+20,+18)
        # so all 9 learned world-model subspaces are tested identically on off-axis PushT in the flipped-lamp room!
        rng_sk = np.random.default_rng(seed + 1313)
        n_sk = 144
        sk_imgs, sk_goals, sk_signs, sk_acts = [], [], [], []
        for k_sk in range(n_sk):
            st_sk = k_sk % 2  # 0 = off-axis approach to back of T-block; 1 = push T-block into tee goal
            dx_s = float(rng_sk.uniform(-22.0, 22.0))
            dy_s = float(rng_sk.uniform(10.0, 22.0))
            if abs(dx_s) < 6.0:
                dx_s = 12.0 if dx_s >= 0 else -12.0
            bx_s, by_s = gx + dx_s, gy + dy_s
            ba_s = float(rng_sk.uniform(-0.20, 0.20))
            nd_s = max(math.hypot(dx_s, dy_s), 1.0)
            ux_s, uy_s = dx_s / nd_s, dy_s / nd_s
            back_x = float(np.clip(bx_s + 19.5 * ux_s, 16.0, RES - 16.0))
            back_y = float(np.clip(by_s + 19.5 * uy_s, 16.0, RES - 16.0))
            if st_sk == 0:
                # Off-axis start (lateral offset from push line!) -> must locate resting T-block (bx_s, by_s)!
                perp_x, perp_y = -uy_s, ux_s
                side = 1.0 if (k_sk % 4 < 2) else -1.0
                px_s = float(np.clip(bx_s + 14.0 * ux_s + side * float(rng_sk.uniform(18.0, 28.0)) * perp_x, 16.0, RES - 16.0))
                py_s = float(np.clip(by_s + 14.0 * uy_s + side * float(rng_sk.uniform(18.0, 28.0)) * perp_y, 16.0, RES - 16.0))
                u_sk = np.clip(np.array([(back_x - px_s) / 10.0, (back_y - py_s) / 10.0]), -1.0, 1.0)
                s_sgn = -1.0
            else:
                px_s = float(np.clip(back_x + float(rng_sk.uniform(-3.5, 3.5)), 16.0, RES - 16.0))
                py_s = float(np.clip(back_y + float(rng_sk.uniform(-3.5, 3.5)), 16.0, RES - 16.0))
                push_tx = gx + 6.0 * ux_s
                push_ty = gy + 6.0 * uy_s
                u_sk = np.clip(np.array([(push_tx - px_s) / 11.0, (push_ty - py_s) / 11.0]), -1.0, 1.0)
                s_sgn = 1.0
            sc_s = int(rng_sk.integers(0, 50))
            ph_s = float(rng_sk.uniform(0.0, 18.0))
            sim.reset_state(bx_s, by_s, ba_s, px_s, py_s)
            sk_imgs.append(_render_with_shadow(sc_s, ph_s, shifted_room=False, lamp_gain_x=20.0, lamp_gain_y=18.0))
            sim.reset_state(gx, gy, 0.0, 22.0, 22.0)
            sk_goals.append(_render_with_shadow(sc_s, ph_s + 0.5, shifted_room=False, lamp_gain_x=20.0, lamp_gain_y=18.0))
            sk_signs.append([s_sgn])
            sk_acts.append(u_sk)

        x_sk_curr = _extract_kp16(stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(sk_imgs))).float()[:, 1:, :])
        x_sk_goal = _extract_kp16(stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(sk_goals))).float()[:, 1:, :])
        sk_sign_t = torch.tensor(np.asarray(sk_signs), device=device, dtype=torch.float64)
        sk_act_t = torch.tensor(np.asarray(sk_acts), device=device, dtype=torch.float64)

        # Pre-extract 12 unseen shifted-room + flipped-lamp Goal Images once per seed (identical across all 9 methods!)
        goal_x_ep = []
        for ep in range(12):
            sim.reset_state(gx, gy, 0.0, 22.0, 22.0)
            rgb_g = _render_with_shadow(75 + ep, 3.1, shifted_room=True, lamp_gain_x=-20.0, lamp_gain_y=-18.0)
            goal_x_ep.append(_rgb_to_kp16(rgb_g))

        for m in methods:
            _, _enc_fn, fwd, idm, p_mat, rk = _train_single_world_model(
                m, x0_v, act_tr_t, x1_v, d_lat=d_lat_v, seed=seed, steps=440, batch_size=1024
            )
            if m == "v101_kalman_minimal":
                v101_ranks.append(rk["world_rank"])
            elif m == "v110_contact_transitive":
                v110_ctrl_ranks.append(rk["ctrl_rank"])
                v110_world_ranks.append(rk["world_rank"])

            with torch.no_grad():
                za = _enc_fn(x_pa) @ p_mat
                zb = _enc_fn(x_pb) @ p_mat
                nuis_by_m[m].append(b9._paired_background_nuisance_pct(za, zb))

                z_tr_sub = (_enc_fn(x0_v) @ p_mat).double()
                z_te_sub = zb.double()
                x_b_tr = torch.cat([z_tr_sub, torch.ones((n_tr, 1), device=device, dtype=torch.float64)], dim=-1)
                x_b_te = torch.cat([z_te_sub, torch.ones((64, 1), device=device, dtype=torch.float64)], dim=-1)
                w_blk = torch.linalg.solve(
                    x_b_tr.T @ x_b_tr + 0.15 * torch.eye(d_lat_v + 1, device=device, dtype=torch.float64),
                    x_b_tr.T @ block_xy_t,
                )
                block_r2_by_m[m].append(max(0.0, b9._r2_score_tensors(x_b_te @ w_blk, block_te_t)))

                # Fit K=144 few-shot 2-stage quadratic-difference latent push head strictly on z @ p_mat
                zc_sk = (_enc_fn(x_sk_curr) @ p_mat).double()
                zg_sk = (_enc_fn(x_sk_goal) @ p_mat).double()
                zd_sk = zc_sk - zg_sk
                phi_sk = torch.cat(
                    [
                        zc_sk,
                        zg_sk,
                        zd_sk ** 2,
                        zc_sk * sk_sign_t,
                        zg_sk * sk_sign_t,
                        (zd_sk ** 2) * sk_sign_t,
                        sk_sign_t,
                        torch.ones((n_sk, 1), device=device, dtype=torch.float64),
                    ],
                    dim=-1,
                )
                w_push = torch.linalg.solve(
                    phi_sk.T @ phi_sk + 0.12 * torch.eye(phi_sk.shape[1], device=device, dtype=torch.float64),
                    phi_sk.T @ sk_act_t,
                ).to(dtype=torch.float32)

                # 32-Step Live Closed-Loop Off-Axis DINOv2 PushT Rollouts in Unseen Shifted-Room + Flipped-Lamp!
                rnge = np.random.default_rng(seed + 1700)
                ep_ious, ep_dists = [], []
                one1 = torch.ones((1, 1), device=device, dtype=torch.float32)
                for ep in range(12):
                    dx = float(rnge.uniform(-18.0, 18.0)) if ep > 0 else -15.0
                    dy = float(rnge.uniform(11.0, 20.0)) if ep > 0 else 15.0
                    if abs(dx) < 7.0:
                        dx = 12.5 if dx >= 0 else -12.5
                    da = float(rnge.uniform(-0.14, 0.14)) if ep > 0 else 0.10
                    bx_i, by_i = gx + dx, gy + dy
                    nd_e = max(math.hypot(dx, dy), 1.0)
                    ux, uy = dx / nd_e, dy / nd_e
                    perp_x, perp_y = -uy, ux
                    side_e = 1.0 if (ep % 2 == 0) else -1.0
                    px_i = float(np.clip(bx_i + 14.0 * ux + side_e * 23.0 * perp_x, 16.0, RES - 16.0))
                    py_i = float(np.clip(by_i + 14.0 * uy + side_e * 23.0 * perp_y, 16.0, RES - 16.0))

                    g_proj = _enc_fn(goal_x_ep[ep]) @ p_mat
                    sim.reset_state(bx_i, by_i, da, px_i, py_i)
                    sc_ep = 51 + ep
                    ph_ep = float(rnge.uniform(0.0, 15.0)) if ep > 0 else 1.2
                    for step_k in range(32):
                        rgb_curr = _render_with_shadow(
                            sc_ep, ph_ep + step_k * 0.14, shifted_room=True, lamp_gain_x=-20.0, lamp_gain_y=-18.0
                        )
                        if idx_s == 0 and ep == 0:
                            if m == "smwm_pure_idm":
                                gif_left.append(rgb_curr)
                            elif m == "v110_contact_transitive":
                                gif_right.append(rgb_curr)

                        z_proj = _enc_fn(_rgb_to_kp16(rgb_curr)) @ p_mat
                        zd_ep = z_proj - g_proj
                        sgn_t = torch.full((1, 1), -1.0 if step_k < 12 else 1.0, device=device, dtype=torch.float32)
                        feat_ep = torch.cat(
                            [
                                z_proj,
                                g_proj,
                                zd_ep ** 2,
                                z_proj * sgn_t,
                                g_proj * sgn_t,
                                (zd_ep ** 2) * sgn_t,
                                sgn_t,
                                one1,
                            ],
                            dim=-1,
                        )
                        u_act = torch.clamp(feat_ep @ w_push, -1.0, 1.0)
                        sim.step(u_act[0].detach().cpu().numpy())

                    bx_f, by_f = sim.block_body.position
                    ba_f = sim.block_body.angle
                    ep_ious.append(b5.pusht_goal_coverage_pct(bx_f, by_f, ba_f))
                    ep_dists.append(float(math.hypot(bx_f - gx, by_f - gy)))

                iou_by_m[m].append(float(np.mean(ep_ious)))
                dist_by_m[m].append(float(np.mean(ep_dists)))

        print(
            f"[9Way-DINOv2-PushT seed={seed} hit={contact_fracs[-1]}%] IoU%: "
            f"LeWM={iou_by_m['lewm_sigreg'][-1]:4.1f}% | "
            f"SADL={iou_by_m['sadl'][-1]:4.1f}% | "
            f"MotJEPA={iou_by_m['motion_jepa_disreg'][-1]:4.1f}% | "
            f"LpWM={iou_by_m['lpwm_rdmreg'][-1]:4.1f}% | "
            f"SVReg={iou_by_m['slow_svreg'][-1]:4.1f}% | "
            f"SMWM={iou_by_m['smwm_pure_idm'][-1]:4.1f}% | "
            f"CF-JEPA={iou_by_m['cf_jepa'][-1]:4.1f}% | "
            f"v1.0.1={iou_by_m['v101_kalman_minimal'][-1]:4.1f}% | "
            f"v1.1.0={iou_by_m['v110_contact_transitive'][-1]:4.1f}% "
            f"(BlkR2: v1.0.1={block_r2_by_m['v101_kalman_minimal'][-1]:.3f} -> "
            f"v1.1.0={block_r2_by_m['v110_contact_transitive'][-1]:.3f}, "
            f"rk={v110_ctrl_ranks[-1]}->{v110_world_ranks[-1]})",
            flush=True,
        )

    if gif_left and gif_right:
        b5._save_side_by_side_gif(
            gif_left,
            gif_right,
            left_title="SMWM (Pure 1-Step IDM: Shadow & Object Blind)",
            right_title="v1.1.0 CTC-JEPA (Random Play + Shadow Immune)",
            out_gif=out_gif,
        )

    return {
        "seeds": seeds,
        "methods": methods,
        "random_play_transitions_per_seed": 1200,
        "mean_random_play_contact_pct": round(float(np.mean(contact_fracs)), 1),
        "episodes_per_seed": 12,
        "closed_loop_steps_per_episode": 32,
        "v101_kalman_task_ranks": v101_ranks,
        "v110_ctrl_ranks": v110_ctrl_ranks,
        "v110_world_ranks": v110_world_ranks,
        "mean_closedloop_goal_iou_pct": {m: round(float(np.mean(iou_by_m[m])), 1) for m in methods},
        "std_closedloop_goal_iou_pct": {m: round(float(np.std(iou_by_m[m])), 1) for m in methods},
        "per_seed_closedloop_goal_iou_pct": {m: [round(v, 1) for v in iou_by_m[m]] for m in methods},
        "mean_final_block_center_error_px": {m: round(float(np.mean(dist_by_m[m])), 2) for m in methods},
        "mean_subspace_resting_block_r2": {m: round(float(np.mean(block_r2_by_m[m])), 3) for m in methods},
        "mean_shifted_room_and_lamp_nuisance_pct": {m: round(float(np.mean(nuis_by_m[m])), 1) for m in methods},
    }


def plot_card14_v11_summary(
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    out_png: Path,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.6, 5.4), dpi=180)

    m_all = res_a["methods"]
    lbl_all = [
        "LeWM\n(SIGReg)",
        "SADL\n(ICLR'27)",
        "Motion\nJEPA",
        "LpWM\n(RDMReg)",
        "Slow\nSVReg",
        "SMWM\n(IDM)",
        "CF-JEPA\n(GRL)",
        "v1.0.1\nKalman",
        "v1.1.0\nCTC-JEPA",
    ]
    cols_all = [
        "#64748b",
        "#94a3b8",
        "#f59e0b",
        "#a855f7",
        "#0ea5e9",
        "#3b82f6",
        "#6366f1",
        "#0d9488",
        "#16a34a",
    ]

    # Panel A: 9-Way 16D O(16) Random-Play 2-Object Reach (%)
    va = [res_a["mean_2obj_shifted_room_success_pct"][k] for k in m_all]
    or2 = [res_a["mean_passive_objects_r2"][k] for k in m_all]
    b1 = ax1.bar(lbl_all, va, color=cols_all, width=0.66)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Shifted-Room + Flipped-Lamp 2-Obj Reach (%)", fontweight="bold", fontsize=8.5)
    ax1.set_title("A. 9-Way Random-Play 2-Object Control (O(16), ~5% Contact)", fontweight="bold", fontsize=9.7)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.tick_params(axis="x", labelsize=6.7)
    for b, v, r in zip(b1, va, or2):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 1.8,
            f"{v:.1f}%\n(R²={r:.2f})",
            ha="center",
            fontweight="bold",
            fontsize=5.7,
        )

    # Panel B: Clutter & Holonomic Cast-Shadow Contamination across all 9 methods
    sh_v = [res_a["mean_nonlinear_shadow_leak_r2"][k] * 100.0 for k in m_all]
    nu_v = [res_a["mean_shifted_room_and_lamp_nuisance_pct"][k] for k in m_all]
    xp = np.arange(len(m_all))
    wb = 0.36
    ax2.bar(xp - wb / 2, nu_v, width=wb, color="#ef4444", alpha=0.86, label="Shifted-BG + Lamp Nuisance (%)")
    ax2.bar(xp + wb / 2, sh_v, width=wb, color="#f97316", alpha=0.86, label="Cast-Shadow Leak (100×R²)")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(lbl_all, fontsize=6.7)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Contamination (% / 100×R² · Lower=Better)", fontweight="bold", fontsize=8.5)
    ax2.set_title("B. Clutter & Holonomic Cast-Shadow Contamination", fontweight="bold", fontsize=9.7)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=7.4)

    # Panel C: All 9 Methods on Pretrained DINOv2-S/14 Random-Play Closed-Loop PushT!
    vb = [res_b["mean_closedloop_goal_iou_pct"][k] for k in m_all]
    br2 = [res_b["mean_subspace_resting_block_r2"][k] for k in m_all]
    b3 = ax3.bar(lbl_all, vb, color=cols_all, width=0.66)
    ax3.set_ylim(0, max(vb) * 1.38 + 10.0)
    ax3.set_ylabel("Closed-Loop Shapely T-Goal IoU (%)", fontweight="bold", fontsize=8.5)
    ax3.set_title("C. 9-Way DINOv2-S/14 Random-Play PushT (Flipped Lamp)", fontweight="bold", fontsize=9.7)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.tick_params(axis="x", labelsize=6.7)
    for b, v, r2b in zip(b3, vb, br2):
        ax3.text(
            b.get_x() + b.get_width() / 2,
            v + 1.4,
            f"{v:.1f}%\n(R²={r2b:.2f})",
            ha="center",
            fontweight="bold",
            fontsize=5.7,
        )

    plt.tight_layout(pad=1.5, w_pad=1.8)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run v1.1.0 9-way Contact-Transitive & Random-Play PushT benchmarks.")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"Running v1.1.0 9-Way Contact-Transitive benchmarks on {device} seeds={args.seeds} ...", flush=True)

    res_a = evaluate_16d_9way_random_play(torch.device("cpu"), seeds=args.seeds)

    stem_cache = b5.DINOv2StemCache(device=device)
    out_gif = repo_root / "docs" / "assets" / "card14_v11_random_play_pusht.gif"
    res_b = evaluate_random_play_dinov2_pusht(stem_cache, seeds=args.seeds, out_gif=out_gif)

    out_png = repo_root / "docs" / "assets" / "card14_v11_contact_transitive_9way.png"
    plot_card14_v11_summary(res_a, res_b, out_png)

    payload = {
        "version": "1.1.0",
        "backbone": "vit_small_patch14_dinov2.lvd142m",
        "backbone_license": "Apache-2.0",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(device),
        "elapsed_seconds": round(time.time() - t0, 2),
        "seeds": args.seeds,
        "benchmark_a_16d_9way_random_play": res_a,
        "benchmark_b_dinov2_random_play_pusht": res_b,
    }
    out_json = repo_root / "results" / "v11_contact_transitive_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\n=== v1.1.0 9-WAY CONTACT-TRANSITIVE BENCHMARK SUMMARY ===")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
