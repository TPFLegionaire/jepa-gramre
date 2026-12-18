"""v0.4.0 RTX 3090 Multi-Seed Benchmark Suite & Card 7 Generator.

Executes three reproducible 5-seed benchmarks (`SEEDS = [11, 23, 37, 53, 71]`):
  1. Benchmark A (Persistent Slow-Background `10,000` + Fast Distractor Escape at D_lat = 16):
     Clean-room empirical verification of Lean Theorems 7 & 8 against Tianhao Chen's
     `arXiv:2612.26987` (`10,000` persistent backgrounds, alpha = 199/200 > beta = 98/99)
     augmented with an 8D fast-oscillating uncontrollable distractor, comparing:
       - `LeWorldModel (Pred + SIGReg)` (arXiv:2603.19312 / Chen Thm 9)
       - `SADL (Pred + SIGReg + Action-Blind Supply)` (arXiv:2611.21596 / Chen Thm 10)
       - `Frame-Diff / DCT High-Pass (MotionJEPA-style)` (arXiv:2609.23881 / 2611.41351)
       - `A^2-JEPA (Pred + SIGReg + IDM)` (arXiv:2612.28528 — keeps isotropic SIGReg in D=16)
       - `jepa-gramreg v0.4 (SupplyCoupledBalancedGramReg + IDM)`
  2. Benchmark B (5-Seed 64x64 RGB 180-deg Pendulum Swing-Up + 3 Moving Distractors):
     Apples-to-apples comparison on the exact `v0.3.0` `SiameseRotaryEncoder` backbone, physics,
     and 5 seeds `[11, 23, 37, 53, 71]`, isolating BN-Free Controllable Supply-Demand Coupling +
     `GatedResidualPredictor` to eliminate the `v0.3.0` 2-of-5 seed pre-projector collapse.
  3. Benchmark C (Breaking the Frozen `1x1 AvgPool` R^2 ~ 0.50 Spatial-Pooling DPI Ceiling):
     Compares frozen `1x1 AvgPool` + `NullspaceGramianAdapter` against `PretrainedViTGramRegAdapter`
     (`1x1 token_filter` + contrast-invariant `SpatialSoftmaxPool2d` + `context_weight=0.50`
     visible-patch anchoring + `encoder_lr = 2e-6` in `bfloat16`, zero extra inference overhead)
     on a 256-token (`16x16` patch grid) ViT under nominal and OOD shifted lighting.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_gramreg import (
    AtlasGramReg,
    GatedResidualPredictor,
    NullspaceGramianAdapter,
    PretrainedViTGramRegAdapter,
    SupplyCoupledBalancedGramReg,
    bn_free_logdet_capacity,
    compute_gramian_spectrum_fast,
    conditional_action_variance_diagnostic,
    estimate_linear_dynamics_ridge,
    fit_affine_dynamics_ridge,
    solve_discrete_lqr_guarded,
    temporal_variance_fraction,
)

SEEDS = [11, 23, 37, 53, 71]


def _make_grid(res: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    lin = torch.linspace(-1.0, 1.0, steps=res, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    return xx.unsqueeze(0), yy.unsqueeze(0)


def _fit_controllable_subspace_lqr(
    z0: torch.Tensor,
    u0: torch.Tensor,
    z1: torch.Tensor,
    *,
    ctrl_dim: int = 2,
    q_w: float = 2.2,
    r_w: float = 0.06,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project onto top-`ctrl_dim` Controllability Gramian modes before DARE."""
    a_full, b_full, _ = estimate_linear_dynamics_ridge(z0, u0, z1, ridge=1.0e-2)
    _, u_g = compute_gramian_spectrum_fast(a_full, b_full, horizon=5)
    u_top = u_g[:, -ctrl_dim:].to(dtype=z0.dtype)
    mu = z0.mean(dim=0, keepdim=True)
    z0_p = (z0 - mu) @ u_top
    z1_p = (z1 - mu) @ u_top
    ac, bc, _ = fit_affine_dynamics_ridge(z0_p, u0, z1_p, ridge=1.0e-3)
    klqr = solve_discrete_lqr_guarded(ac, bc, q_weight=q_w, r_weight=r_w).gain_k.float()
    return mu.float(), u_top.float(), klqr


# =============================================================================
# BENCHMARK A: PERSISTENT SLOW-BACKGROUND (M=10,000) + FAST DISTRACTOR (D=16)
# =============================================================================
def run_chen_slow_fast_escape_benchmark(device: torch.device) -> dict[str, Any]:
    """Clean-room empirical verification of Lean Theorems 7 & 8 at D_lat = 16."""
    m_backgrounds = 10_000
    alpha_bg = 199.0 / 200.0  # 0.995 persistent background retention (Chen Thm 1 / Thm 9)
    beta_ctrl = 98.0 / 99.0   # 0.9899 controllable dynamics branch probability
    d_obs = 64
    d_lat = 16

    methods = [
        "lewm_sigreg",
        "sadl_action_blind",
        "frame_diff_highpass",
        "a2_jepa_sigreg_idm",
        "gramreg_v04_supply_idm",
    ]
    acc_by_method: dict[str, list[float]] = {m: [] for m in methods}
    null_energy_ratio: dict[str, list[float]] = {m: [] for m in methods}

    for seed in SEEDS:
        g = torch.Generator(device=device).manual_seed(seed)
        q_raw = torch.randn((d_obs, d_obs), generator=g, device=device)
        q_orth, _ = torch.linalg.qr(q_raw)

        bg_table = torch.randn((m_backgrounds, 14), generator=g, device=device)
        bg_table = bg_table / torch.clamp(bg_table.std(dim=0, keepdim=True), min=1.0e-5)

        def _render_obs(a_idx: torch.Tensor, f_vec: torch.Tensor, s_vec: torch.Tensor) -> torch.Tensor:
            n_s = a_idx.shape[0]
            bg_v = 3.2 * bg_table[a_idx]      # [N, 14] persistent slow background (alpha = 0.995)
            fast_v = 2.6 * f_vec              # [N, 8]  fast oscillating distractor
            ctrl_v = 1.0 * s_vec              # [N, 2]  controllable plant state
            pad = 0.02 * torch.randn((n_s, d_obs - 24), generator=g, device=device)
            return torch.cat([bg_v, fast_v, ctrl_v, pad], dim=-1) @ q_orth.T

        n_tr = 6000
        a_t_idx = torch.randint(0, m_backgrounds, (n_tr,), generator=g, device=device)
        keep_bg = torch.rand((n_tr,), generator=g, device=device) < alpha_bg
        a_n_idx = torch.where(
            keep_bg,
            a_t_idx,
            torch.randint(0, m_backgrounds, (n_tr,), generator=g, device=device),
        )

        f_t = torch.randn((n_tr, 8), generator=g, device=device)
        f_n = -0.85 * f_t + 0.95 * torch.randn((n_tr, 8), generator=g, device=device)

        s_t = (torch.rand((n_tr, 2), generator=g, device=device) * 2.0) - 1.0
        u_t = ((torch.rand((n_tr, 2), generator=g, device=device) * 2.0) - 1.0) * 0.60
        hit_ctrl = torch.rand((n_tr, 1), generator=g, device=device) < beta_ctrl
        s_n = torch.where(
            hit_ctrl,
            torch.clamp(0.88 * s_t + 0.65 * u_t, -1.25, 1.25),
            (torch.rand((n_tr, 2), generator=g, device=device) * 2.0) - 1.0,
        )

        obs_t = _render_obs(a_t_idx, f_t, s_t)
        obs_n = _render_obs(a_n_idx, f_n, s_n)

        exc_diag = conditional_action_variance_diagnostic(obs_t, u_t)
        r_temp_obs = temporal_variance_fraction(torch.stack([obs_t, obs_n], dim=1))

        for method in methods:
            torch.manual_seed(seed + 300)
            enc_backbone = nn.Sequential(
                nn.Linear(d_obs, 96),
                nn.SiLU(),
                nn.Linear(96, 48),
                nn.SiLU(),
            ).to(device)
            proj_head = nn.Linear(48, d_lat).to(device)
            pred_net = nn.Sequential(
                nn.Linear(d_lat + 2, 128),
                nn.SiLU(),
                nn.Linear(128, d_lat),
            ).to(device)
            idm_net = nn.Sequential(
                nn.Linear(2 * d_lat, 64),
                nn.SiLU(),
                nn.Linear(64, 2),
            ).to(device)
            diff_enc = nn.Sequential(
                nn.Linear(d_obs, 64),
                nn.SiLU(),
                nn.Linear(64, d_lat),
            ).to(device)
            diff_pred = nn.Sequential(
                nn.Linear(2 * d_lat, 64),
                nn.SiLU(),
                nn.Linear(64, d_lat),
            ).to(device)

            gram_supply = SupplyCoupledBalancedGramReg(
                horizon=4,
                temper_alpha=0.25,
                nullspace_weight=1.50,
                supply_weight=0.35,
                min_supply_floor=0.20,
            )

            params = [
                *enc_backbone.parameters(),
                *proj_head.parameters(),
                *pred_net.parameters(),
                *idm_net.parameters(),
                *diff_enc.parameters(),
                *diff_pred.parameters(),
            ]
            opt = torch.optim.Adam(params, lr=3.0e-3)
            gb = torch.Generator(device=device).manual_seed(seed + 777)

            for _ in range(440):
                idx = torch.randint(0, n_tr, (512,), generator=gb, device=device)
                opt.zero_grad()

                h0 = enc_backbone(obs_t[idx])
                h1 = enc_backbone(obs_n[idx])
                z0 = proj_head(h0)
                z1 = proj_head(h1)
                u_b = u_t[idx]

                z1_hat = pred_net(torch.cat([z0, u_b], dim=-1))
                l_pred = F.mse_loss(z1_hat, z1.detach())

                z0c = z0 - z0.mean(dim=0, keepdim=True)
                cov_z = (z0c.T @ z0c) / float(z0c.shape[0] - 1)
                eye_d = torch.eye(d_lat, device=device)
                l_iso = F.mse_loss(cov_z, eye_d)
                l_idm = F.mse_loss(idm_net(torch.cat([z0, z1], dim=-1)), u_b)

                if method == "lewm_sigreg":
                    loss = l_pred + 2.5 * l_iso
                elif method == "sadl_action_blind":
                    sup_k, dec_h = bn_free_logdet_capacity(h0)
                    l_sup_blind = F.relu(torch.log(0.85 / (sup_k + 1.0e-2))) ** 2 + 0.15 * dec_h
                    loss = l_pred + 2.5 * l_iso + 1.0 * l_sup_blind
                elif method == "frame_diff_highpass":
                    d_tok = diff_enc(obs_n[idx] - obs_t[idx])
                    dc = d_tok - d_tok.mean(dim=0, keepdim=True)
                    cov_d = (dc.T @ dc) / float(dc.shape[0] - 1)
                    d_hat = diff_pred(torch.cat([z0, z1], dim=-1))
                    loss = (
                        l_pred
                        + 1.5 * l_iso
                        + 2.0 * F.mse_loss(cov_d, eye_d)
                        + 1.5 * F.mse_loss(d_hat, d_tok.detach())
                    )
                elif method == "a2_jepa_sigreg_idm":
                    loss = l_pred + 2.5 * l_iso + 2.0 * l_idm
                else:
                    l_gram = gram_supply(z0, u_b, z1, h_t=h0)
                    loss = l_pred + 2.5 * l_gram + 2.0 * l_idm

                loss.backward()
                opt.step()

            enc_backbone.eval()
            proj_head.eval()

            with torch.no_grad():
                z0_all = proj_head(enc_backbone(obs_t))
                z1_all = proj_head(enc_backbone(obs_n))
                mu, u_top, klqr = _fit_controllable_subspace_lqr(z0_all, u_t, z1_all, ctrl_dim=2, q_w=2.4, r_w=0.05)

                # Closed-loop 18-step origin stabilization from [-1, 1]^2 into ||s_T|| < 0.18 (~2.5% area = 1/40)
                # when the goal image `o_goal` is captured under a DIFFERENT persistent background A_goal != A_ep!
                gev = torch.Generator(device=device).manual_seed(seed + 900)
                n_ev = 500
                a_ep = torch.randint(0, m_backgrounds, (n_ev,), generator=gev, device=device)
                a_gl = (a_ep + torch.randint(1, m_backgrounds - 1, (n_ev,), generator=gev, device=device)) % m_backgrounds
                s_cur = (torch.rand((n_ev, 2), generator=gev, device=device) * 2.0) - 1.0
                s_goal = torch.zeros((n_ev, 2), device=device)
                f_cur = torch.randn((n_ev, 8), generator=gev, device=device)
                z_goal_full = proj_head(
                    enc_backbone(_render_obs(a_gl, torch.randn((n_ev, 8), generator=gev, device=device), s_goal))
                )
                z_goal_p = (z_goal_full - mu) @ u_top

                for _ in range(18):
                    z_cp = (proj_head(enc_backbone(_render_obs(a_ep, f_cur, s_cur))) - mu) @ u_top
                    u_cmd = torch.clamp(-((z_cp - z_goal_p) @ klqr.T), -0.60, 0.60)
                    s_cur = torch.clamp(0.88 * s_cur + 0.65 * u_cmd, -1.25, 1.25)
                    f_cur = -0.85 * f_cur + 0.95 * torch.randn((n_ev, 8), generator=gev, device=device)

                acc = float((torch.linalg.norm(s_cur - s_goal, dim=-1) < 0.18).float().mean().item()) * 100.0
                acc_by_method[method].append(acc)

                obs_nuis = _render_obs(
                    torch.randint(0, m_backgrounds, (512,), generator=gev, device=device),
                    torch.randn((512, 8), generator=gev, device=device),
                    torch.zeros((512, 2), device=device),
                )
                z_nuis_var = float(proj_head(enc_backbone(obs_nuis)).var(dim=0).sum().item())
                z_tot_var = float(z0_all.var(dim=0).sum().item())
                nuis_share = min(1.0, z_nuis_var / max(z_tot_var, 1.0e-8)) * 100.0
                null_energy_ratio[method].append(nuis_share)
                print(
                    f"[Bench A seed={seed} {method:23s}] Shifted-BG Stab={acc:5.1f}% | Nuisance Var={nuis_share:5.1f}%",
                    flush=True,
                )

    return {
        "setup": {
            "m_backgrounds": m_backgrounds,
            "alpha_bg": alpha_bg,
            "beta_ctrl": beta_ctrl,
            "latent_dim": d_lat,
            "action_excitation_ratio": round(exc_diag.excitation_ratio, 3),
            "obs_temporal_variance_fraction": round(r_temp_obs, 3),
        },
        "mean_shifted_bg_acc_pct": {m: round(float(np.mean(acc_by_method[m])), 2) for m in methods},
        "std_shifted_bg_acc_pct": {m: round(float(np.std(acc_by_method[m])), 2) for m in methods},
        "mean_nuisance_variance_pct": {m: round(float(np.mean(null_energy_ratio[m])), 1) for m in methods},
        "per_seed_acc_pct": {m: [round(x, 1) for x in acc_by_method[m]] for m in methods},
    }


# =============================================================================
# BENCHMARK B: 5-SEED 180-DEG RGB SWING-UP (ELIMINATING v0.3.0 2/5 SEED COLLAPSE)
# =============================================================================
def render_pendulum_360_rgb(
    theta: torch.Tensor,
    sprites: torch.Tensor,
    xx: torch.Tensor,
    yy: torch.Tensor,
    *,
    contrast: float = 1.0,
    brightness_bias: float = 0.0,
) -> torch.Tensor:
    n_b = theta.shape[0]
    h_px, w_px = xx.shape[1], xx.shape[2]
    bg = torch.full((n_b, 3, h_px, w_px), 0.08, device=theta.device, dtype=torch.float32)
    colors = torch.tensor(
        [[0.92, 0.32, 0.18], [0.15, 0.82, 0.88], [0.85, 0.25, 0.82]],
        device=theta.device,
        dtype=torch.float32,
    )
    radii_sq = [0.040, 0.035, 0.030]
    for k in range(3):
        sx = sprites[:, k, 0].view(n_b, 1, 1)
        sy = sprites[:, k, 1].view(n_b, 1, 1)
        dist_sq = (xx - sx) ** 2 + (yy - sy) ** 2
        mask = torch.sigmoid((radii_sq[k] - dist_sq) * 95.0).unsqueeze(1)
        bg = bg * (1.0 - 0.85 * mask) + colors[k].view(1, 3, 1, 1) * (0.85 * mask)

    length = 0.65
    tx = length * torch.sin(theta).view(n_b, 1, 1)
    ty = -length * torch.cos(theta).view(n_b, 1, 1)
    seg_len_sq = tx * tx + ty * ty + 1.0e-8
    proj = torch.clamp((xx * tx + yy * ty) / seg_len_sq, 0.0, 1.0)
    rod_d2 = (xx - proj * tx) ** 2 + (yy - proj * ty) ** 2
    rod_mask = torch.sigmoid((0.0042 - rod_d2) * 600.0).unsqueeze(1)
    tip_mask = torch.sigmoid((0.0095 - ((xx - tx) ** 2 + (yy - ty) ** 2)) * 450.0).unsqueeze(1)

    white = torch.tensor([0.98, 0.98, 0.96], device=theta.device).view(1, 3, 1, 1)
    gold = torch.tensor([1.0, 0.86, 0.22], device=theta.device).view(1, 3, 1, 1)
    img = bg * (1.0 - rod_mask) + white * rod_mask
    img = img * (1.0 - tip_mask) + gold * tip_mask
    if contrast != 1.0 or brightness_bias != 0.0:
        img = (img - 0.5) * contrast + 0.5 + brightness_bias
    return torch.clamp(img, 0.0, 1.0)


def step_pendulum_360(state: torch.Tensor, u: torch.Tensor, g_rng: torch.Generator) -> torch.Tensor:
    s = state
    u_c = torch.clamp(u.squeeze(-1), -1.0, 1.0)
    for _ in range(2):
        dt = 0.045
        th, thd = s[:, 0], s[:, 1]
        acc = 8.5 * torch.sin(th) - 0.24 * thd + 12.5 * u_c
        thd_n = thd + dt * acc + torch.randn(th.shape, generator=g_rng, device=s.device) * 0.008
        th_n = th + dt * thd_n
        th_n = torch.atan2(torch.sin(th_n), torch.cos(th_n))
        s = torch.stack([th_n, thd_n], dim=-1)
    return s


class SiameseRotaryEncoderWithTap(nn.Module):
    """Exact parameter-matched `SiameseRotaryEncoder` from `v0.3.0`, exposing pre-projector `H_t`."""

    def __init__(self, frame_feat: int = 4) -> None:
        super().__init__()
        lin = torch.linspace(-1.0, 1.0, 64)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("coords", torch.stack([xx, yy], dim=0).unsqueeze(0), persistent=False)
        self.backbone = nn.Sequential(
            nn.Conv2d(5, 24, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(48 * 16, 64),
            nn.GELU(),
        )
        self.proj = nn.Linear(64, frame_feat)

    def encode_frame_with_tap(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.coords.expand(img.shape[0], -1, -1, -1)
        h_pre = self.backbone(torch.cat([img, c], dim=1))
        z_pos = self.proj(h_pre)
        return z_pos, h_pre

    def forward_with_tap(self, pair6: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z0, h0 = self.encode_frame_with_tap(pair6[:, :3])
        z1, h1 = self.encode_frame_with_tap(pair6[:, 3:])
        z_full = torch.cat([z1, (z1 - z0) * 4.0], dim=-1)
        h_delta = h1 - h0
        return z_full, torch.cat([h1[:, :16], h_delta[:, :16] * 3.0], dim=-1)

    def forward(self, pair6: torch.Tensor) -> torch.Tensor:
        z_full, _ = self.forward_with_tap(pair6)
        return z_full


def run_v04_supply_atlas_swingup_benchmark(device: torch.device) -> dict[str, Any]:
    """Run exact 5-seed `[11, 23, 37, 53, 71]` 180-deg RGB Swing-Up with v0.4 BN-free supply."""
    xx, yy = _make_grid(64, device)
    v04_rates: list[float] = []
    v04_cos_r2: list[float] = []
    v04_sin_r2: list[float] = []

    v03_atlas_rates = [96.9, 26.6, 7.8, 100.0, 100.0]
    v03_sigreg_rates = [15.6, 20.3, 10.9, 18.8, 15.6]

    for seed in SEEDS:
        g = torch.Generator(device=device).manual_seed(seed)
        n_tr = 2800
        th0 = (torch.rand((n_tr,), generator=g, device=device) * 2.0 - 1.0) * math.pi
        thd0 = (torch.rand((n_tr,), generator=g, device=device) * 2.0 - 1.0) * 2.4
        sm1 = torch.stack([th0, thd0], dim=-1)
        sp = (torch.rand((n_tr, 3, 2), generator=g, device=device) * 1.5) - 0.75
        sv = (torch.rand((n_tr, 3, 2), generator=g, device=device) * 2.0 - 1.0) * 0.24

        f_m1 = render_pendulum_360_rgb(sm1[:, 0], sp, xx, yy)
        s0_all = step_pendulum_360(sm1, (torch.rand((n_tr, 1), generator=g, device=device) * 2.0 - 1.0), g)
        sp0 = torch.clamp(sp + sv, -0.80, 0.80)
        f_0 = render_pendulum_360_rgb(s0_all[:, 0], sp0, xx, yy)

        a0 = (torch.rand((n_tr, 1), generator=g, device=device) * 2.0 - 1.0)
        s1 = step_pendulum_360(s0_all, a0, g)
        sp1 = torch.clamp(sp0 + sv, -0.80, 0.80)
        f_1 = render_pendulum_360_rgb(s1[:, 0], sp1, xx, yy)

        a1 = (torch.rand((n_tr, 1), generator=g, device=device) * 2.0 - 1.0)
        s2 = step_pendulum_360(s1, a1, g)
        sp2 = torch.clamp(sp1 + sv, -0.80, 0.80)
        f_2 = render_pendulum_360_rgb(s2[:, 0], sp2, xx, yy)

        x0 = torch.cat([f_m1, f_0], dim=1)
        x1 = torch.cat([f_0, f_1], dim=1)
        x2 = torch.cat([f_1, f_2], dim=1)

        torch.manual_seed(seed + 100)
        enc = SiameseRotaryEncoderWithTap(frame_feat=4).to(device)
        fwd = GatedResidualPredictor(latent_dim=8, action_dim=1, hidden_dim=96, init_gate=0.15).to(device)
        inv2 = nn.Sequential(
            nn.Linear(24, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 2)
        ).to(device)
        inv_2step_sum = nn.Sequential(
            nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 1)
        ).to(device)

        atlas_gram = AtlasGramReg(
            num_charts=8,
            chart_coord_dim=4,
            horizon=5,
            temper_alpha=0.25,
            nullspace_weight=0.50,
            global_spread_weight=0.40,
            supply_weight=0.55,
            min_supply_floor=0.45,
            decorr_weight=0.25,
        )

        opt = torch.optim.Adam(
            [*enc.parameters(), *fwd.parameters(), *inv2.parameters(), *inv_2step_sum.parameters()],
            lr=3.0e-3,
        )
        gb = torch.Generator(device=device).manual_seed(seed + 500)

        for st in range(380):
            idx = torch.randint(0, x0.shape[0], (512,), generator=gb, device=device)
            opt.zero_grad()
            z0, h0 = enc.forward_with_tap(x0[idx])
            z1, _ = enc.forward_with_tap(x1[idx])
            z2, _ = enc.forward_with_tap(x2[idx])

            p1 = fwd(z0, a0[idx])
            p2 = fwd(p1, a1[idx])
            l_roll = F.mse_loss(p1, z1) + F.mse_loss(p2, z2)

            l_idm2 = F.mse_loss(
                inv2(torch.cat([z0, z1 - z0, z2 - z1], dim=-1)),
                torch.cat([a0[idx], a1[idx]], dim=-1),
            )
            l_blk = F.mse_loss(inv_2step_sum(torch.cat([z0, z2 - z0], dim=-1)), a0[idx] + a1[idx])

            k_pos, dec_pos = bn_free_logdet_capacity(z0[:, :4], alpha=4.0)
            l_pos_cap = F.relu(torch.log(0.72 / (k_pos + 1.0e-2))) ** 2 + 0.35 * dec_pos

            if st < 140 or st % 2 == 1:
                k_h, dec_h = bn_free_logdet_capacity(h0, alpha=4.0)
                l_h_sup = F.relu(torch.log(0.45 / (k_h + 1.0e-2))) ** 2 + 0.20 * dec_h
                loss = 2.0 * l_idm2 + 0.6 * l_blk + 1.1 * l_roll + 0.8 * l_pos_cap + 0.45 * l_h_sup
            else:
                l_atlas = atlas_gram(z0, a0[idx], z1, h_t=h0)
                loss = 1.8 * l_idm2 + 0.5 * l_blk + 1.0 * l_roll + 1.15 * l_atlas + 0.65 * l_pos_cap

            loss.backward()
            opt.step()

        enc.eval()
        with torch.no_grad():
            za0, za1 = enc(x0), enc(x1)
            zc_d = torch.cat([za0.double(), torch.ones((za0.shape[0], 1), device=device, dtype=torch.float64)], dim=-1)

            y_cos = torch.cos(s0_all[:, 0]).double().unsqueeze(-1)
            pred_cos = zc_d @ torch.linalg.lstsq(zc_d, y_cos).solution
            r2_cos = float((1.0 - ((y_cos - pred_cos) ** 2).sum() / ((y_cos - y_cos.mean()) ** 2).sum()).item())

            y_sin = torch.sin(s0_all[:, 0]).double().unsqueeze(-1)
            pred_sin = zc_d @ torch.linalg.lstsq(zc_d, y_sin).solution
            r2_sin = float((1.0 - ((y_sin - pred_sin) ** 2).sum() / ((y_sin - y_sin.mean()) ** 2).sum()).item())

            v04_cos_r2.append(r2_cos)
            v04_sin_r2.append(r2_sin)

            g_ev = torch.Generator(device=device).manual_seed(seed + 900)
            wp_angles = [2.4, 1.8, 1.2, 0.6, 0.0]
            wp_zs: list[torch.Tensor] = []
            wp_ks: list[torch.Tensor] = []
            wp_uffs: list[float] = []

            for ang in wp_angles:
                z_acc = torch.zeros((1, 8), device=device)
                for _ in range(8):
                    spr = (torch.rand((1, 3, 2), generator=g_ev, device=device) * 1.5) - 0.75
                    fim = render_pendulum_360_rgb(torch.full((1,), ang, device=device), spr, xx, yy)
                    z_acc = z_acc + enc(torch.cat([fim, fim], dim=1))
                z_wp = (z_acc / 8.0)[0]
                wp_zs.append(z_wp)

                d2 = torch.sum((za0[:, :4] - z_wp[:4].unsqueeze(0)) ** 2, dim=-1)
                knn = torch.topk(d2, k=260, largest=False).indices
                ac, bc, dc = fit_affine_dynamics_ridge(za0[knn], a0[knn], za1[knn])
                kc = solve_discrete_lqr_guarded(ac, bc, q_weight=2.2, r_weight=0.08).gain_k.float()
                rhs = (z_wp.double() - ac @ z_wp.double() - dc).unsqueeze(-1)
                uff = float(torch.linalg.lstsq(bc, rhs).solution.item())
                wp_ks.append(kc)
                wp_uffs.append(0.0 if ang == 0.0 else uff)

            n_ep = 64
            th_init = math.pi - (torch.rand((n_ep,), generator=g_ev, device=device) * 0.20 + 0.04)
            signs = torch.where(torch.rand((n_ep,), generator=g_ev, device=device) > 0.5, 1.0, -1.0)
            sprev = torch.stack([th_init * signs, torch.randn((n_ep,), generator=g_ev, device=device) * 0.15], dim=-1)

            sp_e = (torch.rand((n_ep, 3, 2), generator=g_ev, device=device) * 1.5) - 0.75
            sv_e = (torch.rand((n_ep, 3, 2), generator=g_ev, device=device) * 2.0 - 1.0) * 0.24
            fp_e = render_pendulum_360_rgb(sprev[:, 0], sp_e, xx, yy)
            sc_e = step_pendulum_360(sprev, torch.zeros((n_ep, 1), device=device), g_ev)

            cursor = torch.zeros(n_ep, dtype=torch.long, device=device)
            wp_stack = torch.stack(wp_zs, dim=0)
            rad_step = 0.28 * float(torch.linalg.norm(wp_stack[0, :4] - wp_stack[4, :4]).item())

            for _ in range(46):
                sp_e = torch.clamp(sp_e + sv_e, -0.80, 0.80)
                fc_e = render_pendulum_360_rgb(sc_e[:, 0], sp_e, xx, yy)
                z_cur = enc(torch.cat([fp_e, fc_e], dim=1))
                tgt = wp_stack[cursor]
                dist = torch.linalg.norm(z_cur[:, :4] - tgt[:, :4], dim=-1)
                cursor = torch.where((dist <= rad_step) & (cursor < 4), cursor + 1, cursor)
                tgt = wp_stack[cursor]

                u_cmd = torch.zeros((n_ep, 1), device=device)
                for ci in range(5):
                    mc = cursor == ci
                    if mc.any():
                        u_cmd[mc] = torch.clamp(wp_uffs[ci] - ((z_cur[mc] - tgt[mc]) @ wp_ks[ci].T), -1.0, 1.0)
                sc_e = step_pendulum_360(sc_e, u_cmd, g_ev)
                fp_e = fc_e

            succ = float((torch.abs(sc_e[:, 0]) < 0.35).float().mean().item()) * 100.0
            v04_rates.append(succ)
            print(
                f"[Bench B v0.4 SwingUp seed={seed}] succ={succ:5.1f}% (v0.3 was {v03_atlas_rates[len(v04_rates)-1]:5.1f}%) "
                f"| cos_R2={r2_cos:.3f} sin_R2={r2_sin:.3f}",
                flush=True,
            )

    return {
        "seeds": SEEDS,
        "v03_sigreg_mean_pct": round(float(np.mean(v03_sigreg_rates)), 1),
        "v03_atlas_mean_pct": 66.2,
        "v03_atlas_per_seed_pct": v03_atlas_rates,
        "v04_supply_atlas_mean_pct": round(float(np.mean(v04_rates)), 1),
        "v04_supply_atlas_min_seed_pct": round(float(np.min(v04_rates)), 1),
        "v04_supply_atlas_per_seed_pct": [round(x, 1) for x in v04_rates],
        "v04_cos_theta_r2_mean": round(float(np.mean(v04_cos_r2)), 3),
        "v04_sin_theta_r2_mean": round(float(np.mean(v04_sin_r2)), 3),
    }


# =============================================================================
# BENCHMARK C: PRETRAINED 16x16 PATCH-ViT (encoder_lr=2e-6 + VisPatch + SpatialSoftmax)
# =============================================================================
class PatchTokenViTBackbone(nn.Module):
    """16x16=256 patch-token Vision Transformer (64x64 RGB -> 256 tokens x 48D, ViT-B/16 grid scale)."""

    def __init__(self, patch_size: int = 4, embed_dim: int = 48, depth: int = 2, heads: int = 4) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, (64 // patch_size) ** 2, embed_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        tok = self.patch_embed(img).flatten(2).transpose(1, 2)
        tok = tok + self.pos_embed.to(dtype=tok.dtype)
        return self.norm(self.blocks(tok))


def run_v04_pretrained_vit_adapter_benchmark(device: torch.device) -> dict[str, Any]:
    """Compare frozen `1x1 AvgPool` vs `PretrainedViTGramRegAdapter` (`encoder_lr=2e-6`, `0.5` VisPatch)."""
    xx, yy = _make_grid(64, device)
    avgpool_r2_list: list[float] = []
    avgpool_ctrl_list: list[float] = []
    v04_vit_r2_list: list[float] = []
    v04_vit_ctrl_nom_list: list[float] = []
    v04_vit_ctrl_ood_list: list[float] = []

    for seed in SEEDS:
        g = torch.Generator(device=device).manual_seed(seed + 40)
        n_tr = 2200
        th0 = (torch.rand((n_tr,), generator=g, device=device) * 2.0 - 1.0) * 0.55
        thd0 = (torch.rand((n_tr,), generator=g, device=device) * 2.0 - 1.0) * 1.2
        sm1 = torch.stack([th0, thd0], dim=-1)
        sp = (torch.rand((n_tr, 3, 2), generator=g, device=device) * 1.5) - 0.75
        sv = (torch.rand((n_tr, 3, 2), generator=g, device=device) * 2.0 - 1.0) * 0.24

        f_m1 = render_pendulum_360_rgb(sm1[:, 0], sp, xx, yy)
        s0 = step_pendulum_360(sm1, (torch.rand((n_tr, 1), generator=g, device=device) * 2.0 - 1.0), g)
        sp0 = torch.clamp(sp + sv, -0.80, 0.80)
        f_0 = render_pendulum_360_rgb(s0[:, 0], sp0, xx, yy)

        a0 = (torch.rand((n_tr, 1), generator=g, device=device) * 2.0 - 1.0)
        s1 = step_pendulum_360(s0, a0, g)
        sp1 = torch.clamp(sp0 + sv, -0.80, 0.80)
        f_1 = render_pendulum_360_rgb(s1[:, 0], sp1, xx, yy)

        a1 = (torch.rand((n_tr, 1), generator=g, device=device) * 2.0 - 1.0)
        s2 = step_pendulum_360(s1, a1, g)
        sp2 = torch.clamp(sp1 + sv, -0.80, 0.80)
        f_2 = render_pendulum_360_rgb(s2[:, 0], sp2, xx, yy)

        # Stage 1: Dense patch-token self-supervised ViT + 1x1 AvgPool SIGReg projector
        torch.manual_seed(seed + 200)
        vit_pre = PatchTokenViTBackbone(patch_size=4, embed_dim=48, depth=2, heads=4).to(device)
        patch_dec = nn.Linear(48, 3 * 16).to(device)
        avg_proj = nn.Linear(48, 8).to(device)
        avg_pred = nn.Linear(17, 16).to(device)
        opt_pre = torch.optim.Adam(
            [*vit_pre.parameters(), *patch_dec.parameters(), *avg_proj.parameters(), *avg_pred.parameters()],
            lr=3.0e-3,
        )
        gb = torch.Generator(device=device).manual_seed(seed + 333)

        for _ in range(200):
            idx = torch.randint(0, n_tr, (256,), generator=gb, device=device)
            opt_pre.zero_grad()
            t0 = vit_pre(f_0[idx])
            t1 = vit_pre(f_1[idx])
            tm1 = vit_pre(f_m1[idx])
            patches_gt = f_0[idx].unfold(2, 4, 4).unfold(3, 4, 4).permute(0, 2, 3, 1, 4, 5).reshape(256, 256, 48)
            l_dense = F.mse_loss(patch_dec(t0), patches_gt)
            p0, pm1, p1 = avg_proj(t0.mean(dim=1)), avg_proj(tm1.mean(dim=1)), avg_proj(t1.mean(dim=1))
            z_avg0 = torch.cat([p0, (p0 - pm1) * 4.0], dim=-1)
            z_avg1 = torch.cat([p1, (p1 - p0) * 4.0], dim=-1)
            zc = z_avg0 - z_avg0.mean(dim=0, keepdim=True)
            cov = (zc.T @ zc) / float(zc.shape[0] - 1)
            l_fw = F.mse_loss(avg_pred(torch.cat([z_avg0, a0[idx]], dim=-1)), z_avg1.detach())
            (l_dense + l_fw + 6.0 * F.mse_loss(cov, torch.eye(16, device=device))).backward()
            opt_pre.step()

        vit_pre.eval()
        avg_proj.eval()
        y_th = torch.sin(s0[:, 0]).double().unsqueeze(-1)

        with torch.no_grad():
            pm1 = avg_proj(vit_pre(f_m1).mean(dim=1))
            p0 = avg_proj(vit_pre(f_0).mean(dim=1))
            p1 = avg_proj(vit_pre(f_1).mean(dim=1))
            zf_0 = torch.cat([p0, (p0 - pm1) * 4.0], dim=-1)
            zf_1 = torch.cat([p1, (p1 - p0) * 4.0], dim=-1)

            X_avg = torch.cat([zf_0.double(), torch.ones((n_tr, 1), device=device, dtype=torch.float64)], dim=-1)
            pred_avg = X_avg @ torch.linalg.lstsq(X_avg, y_th).solution
            r2_avg = float((1.0 - ((y_th - pred_avg) ** 2).sum() / ((y_th - y_th.mean()) ** 2).sum()).item())
            avgpool_r2_list.append(r2_avg)

            null_ad = NullspaceGramianAdapter(in_dim=16, out_dim=4, horizon=5).to(device)
            null_ad.fit_closed_form(zf_0, a0, zf_1, q_weight=2.0, r_weight=0.12)

            g_ev1 = torch.Generator(device=device).manual_seed(seed + 1200)
            fim_goal = render_pendulum_360_rgb(
                torch.zeros((16,), device=device),
                (torch.rand((16, 3, 2), generator=g_ev1, device=device) * 1.5) - 0.75,
                xx,
                yy,
            )
            pg = avg_proj(vit_pre(fim_goal).mean(dim=1))
            zg_avg = null_ad(torch.cat([pg, torch.zeros_like(pg)], dim=-1)).mean(dim=0, keepdim=True)

            n_ep = 64
            th_st = (torch.rand((n_ep,), generator=g_ev1, device=device) * 2.0 - 1.0) * 0.32
            s_prev = torch.stack([th_st, torch.randn((n_ep,), generator=g_ev1, device=device) * 0.18], dim=-1)
            sp_e = (torch.rand((n_ep, 3, 2), generator=g_ev1, device=device) * 1.5) - 0.75
            sv_e = (torch.rand((n_ep, 3, 2), generator=g_ev1, device=device) * 2.0 - 1.0) * 0.24
            p_prev = avg_proj(vit_pre(render_pendulum_360_rgb(s_prev[:, 0], sp_e, xx, yy)).mean(dim=1))
            s_cur = step_pendulum_360(s_prev, torch.zeros((n_ep, 1), device=device), g_ev1)

            for _ in range(26):
                sp_e = torch.clamp(sp_e + sv_e, -0.80, 0.80)
                p_cur = avg_proj(vit_pre(render_pendulum_360_rgb(s_cur[:, 0], sp_e, xx, yy)).mean(dim=1))
                z_c = null_ad(torch.cat([p_cur, (p_cur - p_prev) * 4.0], dim=-1))
                u_c = torch.clamp(-((z_c - zg_avg) @ null_ad.lqr_gain.T), -1.0, 1.0)
                s_cur = step_pendulum_360(s_cur, u_c, g_ev1)
                p_prev = p_cur
            succ_avg = float((torch.abs(s_cur[:, 0]) < 0.35).float().mean().item()) * 100.0
            avgpool_ctrl_list.append(succ_avg)

        # Method 2 (v0.4.0): PretrainedViTGramRegAdapter (`encoder_lr=2e-6`, `0.5` visible-patch, bf16)
        vit_student = copy.deepcopy(vit_pre).train()
        vit_teacher = copy.deepcopy(vit_pre).eval()
        for p in vit_teacher.parameters():
            p.requires_grad_(False)

        adapter = PretrainedViTGramRegAdapter(
            token_dim=48,
            latent_dim=2,
            spatial_channels=16,
            grid_hw=(16, 16),
            softmax_temp=0.18,
            context_weight=0.50,
        ).to(device)
        fwd_v = GatedResidualPredictor(latent_dim=4, action_dim=1, hidden_dim=64, init_gate=0.15).to(device)
        idm2 = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 2)).to(device)
        gram_v = SupplyCoupledBalancedGramReg(
            horizon=5, temper_alpha=0.25, nullspace_weight=0.65, supply_weight=0.35, min_supply_floor=0.25
        )

        param_groups = adapter.parameter_groups(vit_student, encoder_lr=2.0e-6, adapter_lr=3.5e-3)
        param_groups.append({"params": [*fwd_v.parameters(), *idm2.parameters()], "lr": 3.5e-3})
        opt_ad = torch.optim.AdamW(param_groups)

        def _encode_pair_v04(im_prev: torch.Tensor, im_curr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            t_prev = vit_student(im_prev)
            t_curr = vit_student(im_curr)
            h_prev = adapter.encode_pre_projector(t_prev)
            h_curr = adapter.encode_pre_projector(t_curr)
            z_prev = adapter.projector(h_prev)
            z_curr = adapter.projector(h_curr)
            return torch.cat([z_curr, (z_curr - z_prev) * 4.0], dim=-1), h_curr, t_curr

        for st_v in range(340):
            idx = torch.randint(0, n_tr, (256,), generator=gb, device=device)
            opt_ad.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                z0_v, h0_v, stu_tok = _encode_pair_v04(f_m1[idx], f_0[idx])
                z1_v, _, _ = _encode_pair_v04(f_0[idx], f_1[idx])
                z2_v, _, _ = _encode_pair_v04(f_1[idx], f_2[idx])
                with torch.no_grad():
                    tea_tok = vit_teacher(f_0[idx])
                mask_b = torch.rand((256, 256), generator=gb, device=device) < 0.50
                l_patch, _ = adapter.compute_patch_anchor_loss(stu_tok, tea_tok, mask_b)

                p1_v = fwd_v(z0_v, a0[idx])
                p2_v = fwd_v(p1_v, a1[idx])
                l_fwd = F.mse_loss(p1_v, z1_v) + F.mse_loss(p2_v, z2_v)
                l_idm = F.mse_loss(
                    idm2(torch.cat([z0_v, z1_v - z0_v, z2_v - z1_v], dim=-1)),
                    torch.cat([a0[idx], a1[idx]], dim=-1),
                )
                if st_v >= 120 and st_v % 2 == 0:
                    l_g = gram_v(z0_v, a0[idx], z1_v, h_t=h0_v[:, :24])
                else:
                    l_g = 5.0e-3 * torch.mean(z0_v.float() ** 2)
                loss_v = 2.2 * l_idm + 0.8 * l_fwd + 1.2 * l_g + 0.15 * l_patch

            loss_v.backward()
            opt_ad.step()
            with torch.no_grad():
                for ps, pt in zip(vit_student.parameters(), vit_teacher.parameters()):
                    pt.data.lerp_(ps.data, 0.01)

        # Inference evaluation: teacher & token_predictor discarded (zero extra backbone FLOPs!)
        vit_student.eval()
        adapter.eval()
        with torch.no_grad():
            za0_v, _, _ = _encode_pair_v04(f_m1, f_0)
            za1_v, _, _ = _encode_pair_v04(f_0, f_1)

            X_v = torch.cat([za0_v.double(), torch.ones((n_tr, 1), device=device, dtype=torch.float64)], dim=-1)
            pred_v = X_v @ torch.linalg.lstsq(X_v, y_th).solution
            r2_v = float((1.0 - ((y_th - pred_v) ** 2).sum() / ((y_th - y_th.mean()) ** 2).sum()).item())
            v04_vit_r2_list.append(r2_v)

            ac_v, bc_v, _ = fit_affine_dynamics_ridge(za0_v, a0, za1_v)
            k_lqr = solve_discrete_lqr_guarded(ac_v, bc_v, q_weight=2.2, r_weight=0.08).gain_k.float()

            for cond, (c_mult, b_bias) in (("nom", (1.0, 0.0)), ("ood", (0.55, 0.22))):
                g_ev2 = torch.Generator(device=device).manual_seed(seed + 1200)
                fim_g = render_pendulum_360_rgb(
                    torch.zeros((16,), device=device),
                    (torch.rand((16, 3, 2), generator=g_ev2, device=device) * 1.5) - 0.75,
                    xx,
                    yy,
                    contrast=c_mult,
                    brightness_bias=b_bias,
                )
                zg_v, _, _ = _encode_pair_v04(fim_g, fim_g)
                zg_mean = zg_v.mean(dim=0, keepdim=True)

                n_ep = 64
                th_st = (torch.rand((n_ep,), generator=g_ev2, device=device) * 2.0 - 1.0) * 0.32
                s_prev = torch.stack([th_st, torch.randn((n_ep,), generator=g_ev2, device=device) * 0.18], dim=-1)
                sp_e = (torch.rand((n_ep, 3, 2), generator=g_ev2, device=device) * 1.5) - 0.75
                sv_e = (torch.rand((n_ep, 3, 2), generator=g_ev2, device=device) * 2.0 - 1.0) * 0.24
                im_prev = render_pendulum_360_rgb(
                    s_prev[:, 0], sp_e, xx, yy, contrast=c_mult, brightness_bias=b_bias
                )
                s_cur = step_pendulum_360(s_prev, torch.zeros((n_ep, 1), device=device), g_ev2)

                for _ in range(26):
                    sp_e = torch.clamp(sp_e + sv_e, -0.80, 0.80)
                    im_cur = render_pendulum_360_rgb(
                        s_cur[:, 0], sp_e, xx, yy, contrast=c_mult, brightness_bias=b_bias
                    )
                    zc_v, _, _ = _encode_pair_v04(im_prev, im_cur)
                    u_c = torch.clamp(-((zc_v - zg_mean) @ k_lqr.T), -1.0, 1.0)
                    s_cur = step_pendulum_360(s_cur, u_c, g_ev2)
                    im_prev = im_cur

                succ_v = float((torch.abs(s_cur[:, 0]) < 0.35).float().mean().item()) * 100.0
                if cond == "nom":
                    v04_vit_ctrl_nom_list.append(succ_v)
                else:
                    v04_vit_ctrl_ood_list.append(succ_v)

        print(
            f"[Bench C ViT seed={seed}] AvgPool R2={r2_avg:.3f} (Ctrl={succ_avg:4.1f}%) -> "
            f"v0.4 ViT Adapter R2={r2_v:.3f} (Ctrl Nom={v04_vit_ctrl_nom_list[-1]:4.1f}%, OOD={v04_vit_ctrl_ood_list[-1]:4.1f}%)",
            flush=True,
        )

    return {
        "seeds": SEEDS,
        "frozen_avgpool_angle_r2_mean": round(float(np.mean(avgpool_r2_list)), 3),
        "frozen_avgpool_control_pct_mean": round(float(np.mean(avgpool_ctrl_list)), 1),
        "v04_vit_adapter_angle_r2_mean": round(float(np.mean(v04_vit_r2_list)), 3),
        "v04_vit_adapter_control_nominal_pct_mean": round(float(np.mean(v04_vit_ctrl_nom_list)), 1),
        "v04_vit_adapter_control_ood_lighting_pct_mean": round(float(np.mean(v04_vit_ctrl_ood_list)), 1),
        "per_seed": {
            "frozen_avgpool_r2": [round(x, 3) for x in avgpool_r2_list],
            "v04_vit_adapter_r2": [round(x, 3) for x in v04_vit_r2_list],
            "frozen_avgpool_ctrl_pct": [round(x, 1) for x in avgpool_ctrl_list],
            "v04_vit_adapter_ctrl_nom_pct": [round(x, 1) for x in v04_vit_ctrl_nom_list],
            "v04_vit_adapter_ctrl_ood_pct": [round(x, 1) for x in v04_vit_ctrl_ood_list],
        },
    }


def plot_card7_v04_summary(
    bench_a: dict[str, Any],
    bench_b: dict[str, Any],
    bench_c: dict[str, Any],
    out_png: Path,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 5.0), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Chen 10,000-Background Slow + Fast Distractor Escape (D=16)
    labels_a = [
        "LeWM\n(SIGReg)",
        "SADL\n(Blind Sup.)",
        "Frame-Diff\n(Motion)",
        "A²-JEPA\n(SIG+IDM)",
        "jepa-gramreg\nv0.4 (Ours)",
    ]
    keys_a = [
        "lewm_sigreg",
        "sadl_action_blind",
        "frame_diff_highpass",
        "a2_jepa_sigreg_idm",
        "gramreg_v04_supply_idm",
    ]
    vals_a = [bench_a["mean_shifted_bg_acc_pct"][k] for k in keys_a]
    nuis_a = [bench_a["mean_nuisance_variance_pct"][k] for k in keys_a]
    cols_a = ["#ef4444", "#f97316", "#eab308", "#3b82f6", "#16a34a"]
    bars1 = ax1.bar(labels_a, vals_a, color=cols_a, width=0.58)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Shifted-BG Stabilization (%)", fontweight="bold")
    ax1.set_title("A. Chen 10k-BG Slow+Fast Trap (D=16)", fontweight="bold", fontsize=10.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.tick_params(axis="x", labelsize=8.4)
    for b, v, nv in zip(bars1, vals_a, nuis_a):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 2.2,
            f"{v:.1f}%\n({nv:.0f}% nuis)",
            ha="center",
            fontweight="bold",
            fontsize=7.6,
        )

    # Panel B: 5-Seed 180-deg RGB Swing-Up Seed-by-Seed Collapse Elimination
    x_seeds = np.arange(len(SEEDS))
    w = 0.37
    v03_s = bench_b["v03_atlas_per_seed_pct"]
    v04_s = bench_b["v04_supply_atlas_per_seed_pct"]
    b_v03 = ax2.bar(
        x_seeds - w / 2,
        v03_s,
        width=w,
        color="#94a3b8",
        label=f"v0.3 Atlas ({bench_b['v03_atlas_mean_pct']:.1f}% mean)",
    )
    b_v04 = ax2.bar(
        x_seeds + w / 2,
        v04_s,
        width=w,
        color="#16a34a",
        label=f"v0.4 BN-Free Supply+Atlas ({bench_b['v04_supply_atlas_mean_pct']:.1f}% mean)",
    )
    ax2.set_xticks(x_seeds)
    ax2.set_xticklabels([f"Seed {s}" for s in SEEDS], fontsize=8.8)
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("180° Swing-Up Success (%)", fontweight="bold")
    ax2.set_title("B. 180° RGB Swing-Up Across All 5 Seeds", fontweight="bold", fontsize=10.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper center", ncol=1, fontsize=7.8, framealpha=0.94)
    for b, v in zip(b_v03, v03_s):
        ax2.text(b.get_x() + b.get_width() / 2 - 0.02, v + 1.8, f"{v:.0f}%", ha="center", fontsize=7.4, color="#475569")
    for b, v in zip(b_v04, v04_s):
        ax2.text(b.get_x() + b.get_width() / 2 + 0.02, v + 1.8, f"{v:.0f}%", ha="center", fontweight="bold", fontsize=7.5, color="#15803d")

    # Panel C: Pretrained 16x16 ViT AvgPool DPI Ceiling vs v0.4 SpatialSoftmax + 0.5 Visible-Patch
    labels_c = [
        "Frozen\nAvgPool R²",
        "v0.4 ViT\nAdapter R²",
        "Frozen\nControl",
        "v0.4 Ctrl\n(Nominal)",
        "v0.4 Ctrl\n(OOD Light)",
    ]
    vals_c = [
        bench_c["frozen_avgpool_angle_r2_mean"] * 100.0,
        bench_c["v04_vit_adapter_angle_r2_mean"] * 100.0,
        bench_c["frozen_avgpool_control_pct_mean"],
        bench_c["v04_vit_adapter_control_nominal_pct_mean"],
        bench_c["v04_vit_adapter_control_ood_lighting_pct_mean"],
    ]
    cols_c = ["#94a3b8", "#2563eb", "#ef4444", "#16a34a", "#0d9488"]
    bars3 = ax3.bar(labels_c, vals_c, color=cols_c, width=0.54)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Score (R²×100) / Control (%)", fontweight="bold")
    ax3.set_title("C. 16×16 ViT Micro-Adapter (2e-6 LR + VisPatch)", fontweight="bold", fontsize=10.5)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.tick_params(axis="x", labelsize=8.3)
    for idx_b, (b, v) in enumerate(zip(bars3, vals_c)):
        lbl = f"R²={v/100.0:.3f}" if idx_b < 2 else f"{v:.1f}%"
        ax3.text(b.get_x() + b.get_width() / 2, v + 2.5, lbl, ha="center", fontweight="bold", fontsize=8.2)

    plt.tight_layout(pad=1.6, w_pad=2.2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png))
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    repo_root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running v0.4.0 benchmark suite on device={device} ...", flush=True)

    bench_a = run_chen_slow_fast_escape_benchmark(device)
    bench_b = run_v04_supply_atlas_swingup_benchmark(device)
    bench_c = run_v04_pretrained_vit_adapter_benchmark(device)

    card7_path = repo_root / "docs" / "assets" / "card7_v04_chen_escape_and_5seed_atlas.png"
    plot_card7_v04_summary(bench_a, bench_b, bench_c, card7_path)

    payload = {
        "version": "0.4.0",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_seconds": round(time.time() - t0, 2),
        "benchmark_a_chen_slow_fast_escape_d16": bench_a,
        "benchmark_b_5seed_180_rgb_swingup": bench_b,
        "benchmark_c_pretrained_vit_micro_adapter": bench_c,
    }
    out_json = repo_root / "results" / "v04_benchmark_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== v0.4.0 BENCHMARK SUMMARY ===")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
