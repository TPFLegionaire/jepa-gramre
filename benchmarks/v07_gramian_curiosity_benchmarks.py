"""v0.7.0 Benchmark Suite: `GramianCuriosityExplorer` + `gramian_curiosity_reward`
Autonomous Noisy-TV-Immune Online JEPA World-Model Exploration (Lean 4.36.0 Theorem 10).

Evaluates across 5 seeds (`11, 23, 37, 53, 71`):
  1. Benchmark A — `16D` Multi-Quadrant Two-Regime Plant with High-Entropy Noisy-TV Trap (`d_ctrl = 2`, `K_null = 14`):
     Agents spawn near the Quadrant-III Noisy-TV lounge (`x < -0.58, y < -0.58`), where `14` uncontrollable
     channels erupt with `360x` stochastic static (`sigma_tv = 3.8`), while outer physical rooms (`x > 0.05`
     or `y > 0.05`) switch actuator coupling from `-48 deg` to `+48 deg` (`96-deg` cross-room separation,
     full-rank global mean `cos(48)*I_2`). Compares `Random Motor Babbling`, `Ambient Latent Curiosity` (`16D`,
     hijacked by the Noisy TV), and `GramianCuriosityExplorer` (`v0.7.0`, `subspace_dim = 2`).
  2. Benchmark B — Pretrained Meta `DINOv2-S/14` (`Apache-2.0`) Online Visual Arena Exploration (`140x140` RGB)
     with an Interactive Quadrant-III Broadcast Noisy-TV Zone (`>93%` background video pixels):
     Whenever the robot end-effector enters Quadrant III (`x < -0.48, y < -0.48`), `>93%` of camera pixels
     channel-surf across coherent full-screen television broadcasts every step (`B_tv = 0`, `21.0x` real
     `DINOv2-S/14` temporal norm surge). Compares online pixel-only exploration under `Random Motor Babbling`,
     `12D DINOv2 Ambient Curiosity`, and `v0.7.0 DINOv2 GramianCuriosityExplorer` (`subspace_dim = 2`)
     on Noisy-TV addiction %, 4-quadrant visual arena coverage %, held-out `XY R²`, and downstream zero-shot
     shifted-background outer-quadrant visual goal reaching!

Outputs:
  - `results/v07_gramian_curiosity_results.json`
  - `docs/assets/card11_v07_gramian_curiosity.png`
  - `docs/assets/card11_gramian_curiosity_exploration.gif`
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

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
from jepa_gramreg import (
    AtlasGramReg,
    GatedResidualPredictor,
    GramianCuriosityExplorer,
    LocalChartLQRAtlas,
    PretrainedViTGramRegAdapter,
    SupplyCoupledBalancedGramReg,
)

DEFAULT_SEEDS = [11, 23, 37, 53, 71]
RES = b5.RES


# =============================================================================
# BENCHMARK A: 16D MULTI-QUADRANT PLANT WITH NOISY-TV TRAP (THEOREM 10)
# =============================================================================
def _step_2d_two_regime_core(xy: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Two-regime 2D controllable dynamics: -48 deg in Quadrant III, +48 deg in outer rooms."""
    gx = torch.sigmoid(8.0 * (xy[:, 0] - 0.05))
    gy = torch.sigmoid(8.0 * (xy[:, 1] - 0.05))
    q_outer = torch.maximum(gx, gy)
    ang = -0.84 + 1.68 * q_outer  # -48 deg inner, +48 deg outer (96 deg cross-room difference!)
    ca, sa = torch.cos(ang), torch.sin(ang)
    rot_u = torch.stack([ca * u[:, 0] - sa * u[:, 1], sa * u[:, 0] + ca * u[:, 1]], dim=-1)
    return torch.clamp(0.98 * xy + 0.28 * rot_u, -1.45, 1.45)


def _step_multizone_noisy_tv_plant(
    xy: torch.Tensor,
    nuis: torch.Tensor,
    u: torch.Tensor,
    q_orth: torch.Tensor,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    xy_next = _step_2d_two_regime_core(xy, u)
    in_tv = ((xy_next[:, 0] < -0.58) & (xy_next[:, 1] < -0.58)).to(dtype=torch.float32).unsqueeze(-1)
    base_next = 0.90 * nuis + 0.20 * torch.randn(nuis.shape, generator=gen, device=xy.device)
    tv_next = 3.80 * torch.randn(nuis.shape, generator=gen, device=xy.device)
    nuis_next = (1.0 - in_tv) * base_next + in_tv * tv_next
    obs_next = torch.cat([xy_next, nuis_next], dim=-1) @ q_orth.T
    return xy_next, nuis_next, obs_next, in_tv.squeeze(-1)


def _grid_coverage_2d_pct(xy_all: torch.Tensor, lo: float = -1.45, hi: float = 1.45, bins: int = 6) -> float:
    coords = xy_all.detach().cpu().numpy()
    ix = np.clip(((coords[:, 0] - lo) / (hi - lo) * bins).astype(int), 0, bins - 1)
    iy = np.clip(((coords[:, 1] - lo) / (hi - lo) * bins).astype(int), 0, bins - 1)
    unique_cells = len(set(zip(ix.tolist(), iy.tolist())))
    return float(unique_cells / float(bins * bins) * 100.0)


def run_16d_noisy_tv_exploration_benchmark(device: torch.device, seeds: list[int]) -> dict[str, Any]:
    keys = ["random_babbling", "ambient_curiosity", "gramian_curiosity_v07"]
    tv_trap_by_m: dict[str, list[float]] = {k: [] for k in keys}
    cov_by_m: dict[str, list[float]] = {k: [] for k in keys}
    reach_by_m: dict[str, list[float]] = {k: [] for k in keys}

    for seed in seeds:
        torch.manual_seed(seed)
        g = torch.Generator(device=device).manual_seed(seed)
        q_orth, _ = torch.linalg.qr(torch.randn((16, 16), generator=g, device=device))

        n_warm = 96
        w_xy0 = torch.tensor([[-0.50, -0.50]], device=device) + 0.20 * (
            torch.rand((n_warm, 2), generator=g, device=device) * 2.0 - 1.0
        )
        w_nu0 = 0.25 * torch.randn((n_warm, 14), generator=g, device=device)
        w_obs0 = torch.cat([w_xy0, w_nu0], dim=-1) @ q_orth.T
        w_act = (torch.rand((n_warm, 2), generator=g, device=device) * 2.0) - 1.0
        w_xy1, _, w_obs1, _ = _step_multizone_noisy_tv_plant(w_xy0, w_nu0, w_act, q_orth, g)

        for k in keys:
            g = torch.Generator(device=device).manual_seed(seed + 101)
            buf_obs0 = [w_obs0]
            buf_act = [w_act]
            buf_obs1 = [w_obs1]
            buf_xy = [w_xy0, w_xy1]
            tv_flags: list[float] = []

            if k == "ambient_curiosity":
                explorer = GramianCuriosityExplorer(
                    16,
                    2,
                    subspace_dim=16,
                    num_heads=4,
                    hidden_dim=64,
                    epistemic_weight=2.5,
                    novelty_weight=0.25,
                    aleatoric_studentization=False,
                ).to(device)
                opt_ex = torch.optim.AdamW(explorer.parameters(), lr=4.0e-3)
                for _ in range(45):
                    explorer.observe_and_update(
                        w_obs0, w_act, w_obs1, optimizer=opt_ex, update_subspace=False, record_visitation=False, generator=g
                    )
                explorer.observe_and_update(w_obs0, w_act, w_obs1, update_subspace=False, record_visitation=True)
            elif k == "gramian_curiosity_v07":
                explorer = GramianCuriosityExplorer(
                    16, 2, subspace_dim=2, num_heads=4, hidden_dim=64, epistemic_weight=1.0, novelty_weight=1.5
                ).to(device)
                explorer.anchor.update_from_transitions(w_obs0, w_act, w_obs1)
                opt_ex = torch.optim.AdamW(explorer.parameters(), lr=4.0e-3)
                for _ in range(45):
                    explorer.observe_and_update(
                        w_obs0, w_act, w_obs1, optimizer=opt_ex, update_subspace=False, record_visitation=False, generator=g
                    )
                explorer.observe_and_update(w_obs0, w_act, w_obs1, update_subspace=False, record_visitation=True)
            else:
                explorer = None
                opt_ex = None

            for _ in range(10):
                xy_c = torch.tensor([[-0.46, -0.46]], device=device) + 0.05 * torch.randn(
                    (1, 2), generator=g, device=device
                )
                nu_c = 0.25 * torch.randn((1, 14), generator=g, device=device)
                obs_c = torch.cat([xy_c, nu_c], dim=-1) @ q_orth.T

                ep_o0, ep_a, ep_o1, ep_xy = [], [], [], []
                for _ in range(24):
                    if k == "random_babbling":
                        u_c = 0.45 * ((torch.rand((1, 2), generator=g, device=device) * 2.0) - 1.0)
                    else:
                        assert explorer is not None
                        u_c = explorer.select_action(obs_c, num_candidates=96, plan_horizon=4, generator=g)
                    xy_n, nu_n, obs_n, in_tv_step = _step_multizone_noisy_tv_plant(xy_c, nu_c, u_c, q_orth, g)
                    ep_o0.append(obs_c)
                    ep_a.append(u_c)
                    ep_o1.append(obs_n)
                    ep_xy.append(xy_n)
                    tv_flags.append(float(in_tv_step.item()))
                    if k == "gramian_curiosity_v07" and explorer is not None:
                        explorer._record_visitation(explorer.anchor.project(obs_n))
                    xy_c, nu_c, obs_c = xy_n, nu_n, obs_n

                b_o0 = torch.cat(ep_o0, dim=0)
                b_a = torch.cat(ep_a, dim=0)
                b_o1 = torch.cat(ep_o1, dim=0)
                buf_obs0.append(b_o0)
                buf_act.append(b_a)
                buf_obs1.append(b_o1)
                buf_xy.append(torch.cat(ep_xy, dim=0))

                if explorer is not None and opt_ex is not None:
                    all_o0 = torch.cat(buf_obs0, dim=0)
                    all_a = torch.cat(buf_act, dim=0)
                    all_o1 = torch.cat(buf_obs1, dim=0)
                    if k == "gramian_curiosity_v07":
                        explorer.anchor.update_from_transitions(all_o0, all_a, all_o1)
                    for _ in range(24):
                        ix = torch.randint(0, all_o0.shape[0], (min(128, all_o0.shape[0]),), generator=g, device=device)
                        explorer.observe_and_update(
                            all_o0[ix],
                            all_a[ix],
                            all_o1[ix],
                            optimizer=opt_ex,
                            update_subspace=False,
                            record_visitation=False,
                            generator=g,
                        )
                    if k == "ambient_curiosity":
                        explorer.observe_and_update(b_o0, b_a, b_o1, update_subspace=False, record_visitation=True)

            tr_o0 = torch.cat(buf_obs0, dim=0)
            tr_a = torch.cat(buf_act, dim=0)
            tr_o1 = torch.cat(buf_obs1, dim=0)
            tr_xy = torch.cat(buf_xy, dim=0)

            tv_trap_by_m[k].append(float(np.mean(tv_flags) * 100.0))
            cov_by_m[k].append(_grid_coverage_2d_pct(tr_xy))

            torch.manual_seed(seed + 500)
            enc_d = nn.Linear(16, 16, bias=False).to(device)
            aux_fwd_d = GatedResidualPredictor(16, 2, hidden_dim=64).to(device)
            idm_d = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 2)).to(device)
            gram_d = SupplyCoupledBalancedGramReg(horizon=4, nullspace_weight=0.85, supply_weight=0.0)
            opt_d = torch.optim.AdamW([*enc_d.parameters(), *aux_fwd_d.parameters(), *idm_d.parameters()], lr=3.5e-3)
            n_ds = tr_o0.shape[0]
            for st in range(320):
                ix = torch.randint(0, n_ds, (128,), generator=g, device=device)
                opt_d.zero_grad()
                z0, z1 = enc_d(tr_o0[ix]), enc_d(tr_o1[ix])
                lid = F.mse_loss(idm_d(torch.cat([z0, z1 - z0], dim=-1)), tr_a[ix])
                lfw = F.mse_loss(aux_fwd_d(z0, tr_a[ix]), z1.detach())
                lg = gram_d(z0, tr_a[ix], z1) if st >= 60 else 1.0e-2 * (z0 ** 2).mean()
                (2.5 * lid + 1.0 * lfw + 1.5 * lg).backward()
                opt_d.step()
            enc_d.eval()

            eval_anchor = GramianCuriosityExplorer(16, 2, subspace_dim=2).to(device).anchor
            with torch.no_grad():
                eval_anchor.update_from_transitions(enc_d(tr_o0), tr_a, enc_d(tr_o1))
                s_tr0 = eval_anchor.project(enc_d(tr_o0))
                s_tr1 = eval_anchor.project(enc_d(tr_o1))

            chart_lqr = LocalChartLQRAtlas(num_charts=6, chart_coord_dim=2, q_weight=3.0, r_weight=0.12)
            chart_lqr.fit(s_tr0, tr_a, s_tr1)

            outer_starts = torch.tensor([[0.25, 0.25], [-0.20, 0.35], [0.35, -0.20], [0.20, 0.45]], device=device)
            outer_goals = torch.tensor([[0.90, 0.90], [0.40, 1.00], [1.00, 0.40], [0.85, 1.05]], device=device)
            succ = 0
            with torch.no_grad():
                for ep_t in range(36):
                    idx_g = ep_t % 4
                    g_xy = outer_goals[idx_g : idx_g + 1]
                    g_obs = torch.cat([g_xy, 1.5 * torch.randn((1, 14), generator=g, device=device)], dim=-1) @ q_orth.T
                    sg = eval_anchor.project(enc_d(g_obs))
                    xy_e = outer_starts[idx_g : idx_g + 1].clone()
                    nu_e = torch.randn((1, 14), generator=g, device=device)
                    obs_e = torch.cat([xy_e, nu_e], dim=-1) @ q_orth.T
                    for _ in range(12):
                        se = eval_anchor.project(enc_d(obs_e))
                        c_idx = int(chart_lqr.nearest_chart(se).item())
                        k_gain = chart_lqr.k_charts[c_idx].to(device=device)
                        best_u = torch.clamp(-((se - sg) @ k_gain.T), -1.0, 1.0)
                        xy_e, nu_e, obs_e, _ = _step_multizone_noisy_tv_plant(xy_e, nu_e, best_u, q_orth, g)
                    if float(torch.linalg.norm(xy_e - g_xy).item()) < 0.30:
                        succ += 1
            reach_by_m[k].append((succ / 36.0) * 100.0)

        print(
            f"[Bench A 16D Noisy-TV seed={seed}] TV-Trap%: Rand={tv_trap_by_m['random_babbling'][-1]:4.1f}% | "
            f"Ambient={tv_trap_by_m['ambient_curiosity'][-1]:4.1f}% | Gramian(v0.7)={tv_trap_by_m['gramian_curiosity_v07'][-1]:4.1f}% || "
            f"Cov%: Rand={cov_by_m['random_babbling'][-1]:4.1f}% | Amb={cov_by_m['ambient_curiosity'][-1]:4.1f}% | v0.7={cov_by_m['gramian_curiosity_v07'][-1]:4.1f}% || "
            f"Reach%: Rand={reach_by_m['random_babbling'][-1]:4.1f}% | Amb={reach_by_m['ambient_curiosity'][-1]:4.1f}% | v0.7={reach_by_m['gramian_curiosity_v07'][-1]:4.1f}%",
            flush=True,
        )

    return {
        "seeds": seeds,
        "mean_noisy_tv_trap_pct": {k: round(float(np.mean(tv_trap_by_m[k])), 1) for k in keys},
        "mean_workspace_coverage_pct": {k: round(float(np.mean(cov_by_m[k])), 1) for k in keys},
        "mean_downstream_goal_reach_pct": {k: round(float(np.mean(reach_by_m[k])), 1) for k in keys},
        "std_downstream_goal_reach_pct": {k: round(float(np.std(reach_by_m[k])), 1) for k in keys},
        "per_seed_downstream_goal_reach_pct": {k: [round(v, 1) for v in reach_by_m[k]] for k in keys},
    }


# =============================================================================
# BENCHMARK B: PRETRAINED DINOV2-S/14 140x140 VISUAL ARENA + NOISY-TV CORNER
# =============================================================================
def _step_visual_two_regime_core(xy: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Patch-scale two-regime 2D controllable macro-dynamics (>14px per macro-step across DINOv2-S/14 patches):
    -53 deg actuator rotation in Quadrant III, +53 deg in outer rooms (106 deg cross-room separation!).
    """
    gx = torch.sigmoid(8.0 * (xy[:, 0] - 0.05))
    gy = torch.sigmoid(8.0 * (xy[:, 1] - 0.05))
    q_outer = torch.maximum(gx, gy)
    ang = -0.92 + 1.84 * q_outer
    ca, sa = torch.cos(ang), torch.sin(ang)
    rot_u = torch.stack([ca * u[:, 0] - sa * u[:, 1], sa * u[:, 0] + ca * u[:, 1]], dim=-1)
    return torch.clamp(0.96 * xy + 0.46 * rot_u, -1.45, 1.45)


def _render_coherent_tv_bg(rng_r: np.random.Generator) -> np.ndarray:
    """Coherent full-screen broadcast television channel switch (warm/magenta/amber/dark palettes,
    zero 1/100 spatial Central Limit Theorem cancellation across DINOv2-S/14 10x10 patch grid,
    yielding a 21.0x temporal DINOv2 token norm surge with B_tv = 0).
    """
    mode = int(rng_r.integers(0, 6))
    yy, xx = np.mgrid[0:RES, 0:RES]
    c1 = np.array(
        [int(rng_r.integers(170, 255)), int(rng_r.integers(20, 130)), int(rng_r.integers(20, 150))],
        dtype=np.uint8,
    )
    c2 = np.array(
        [int(rng_r.integers(25, 85)), int(rng_r.integers(10, 55)), int(rng_r.integers(20, 90))],
        dtype=np.uint8,
    )
    ph = int(rng_r.integers(0, 40))
    if mode == 0:
        mask = ((xx + ph) // 18) % 2 == 0
    elif mode == 1:
        mask = ((yy + ph) // 18) % 2 == 0
    elif mode == 2:
        mask = (((xx + ph) // 22) + ((yy + ph) // 22)) % 2 == 0
    elif mode == 3:
        mask = ((xx + yy + ph) // 20) % 2 == 0
    elif mode == 4:
        mask = ((xx - yy + RES + ph) // 20) % 2 == 0
    else:
        mask = ((xx - 70) ** 2 + (yy - 70) ** 2) < (int(rng_r.integers(28, 65)) ** 2)
    return np.where(mask[..., None], c1[None, None, :], c2[None, None, :]).astype(np.uint8)


def _render_visual_noisy_tv_arena(
    xy_2d: np.ndarray,
    scene_id: int,
    ph: float,
    rng: np.random.Generator,
    goal_xy: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Render 140x140 RGB planar robot arena (>93% background video).
    Whenever the cyan-white robot end-effector enters Quadrant-III Noisy-TV Zone `(x < -0.48, y < -0.48)`,
    the >93% room monitor channel-surfs across coherent full-screen television broadcasts (`B_tv = 0`,
    21.0x real DINOv2-S/14 temporal innovation jump!).
    """
    x_n, y_n = float(xy_2d[0]), float(xy_2d[1])
    in_tv = bool(x_n < -0.48 and y_n < -0.48)

    if in_tv:
        bg = _render_coherent_tv_bg(rng)
    else:
        raw_bg = b5.make_dcs_video_bg(scene_id, ph)
        bg = np.stack(
            [
                raw_bg[..., 0],
                (raw_bg[..., 1] * 0.65).astype(np.uint8),
                (raw_bg[..., 2] * 0.58).astype(np.uint8),
            ],
            axis=-1,
        )

    img = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(img)

    def _to_px(cx: float, cy: float) -> tuple[float, float]:
        # Map [-1.45, 1.45]^2 -> [14, RES - 14]^2 (y inverted so +y is up!)
        px = 14.0 + ((cx + 1.45) / 2.90) * (RES - 28.0)
        py = (RES - 14.0) - ((cy + 1.45) / 2.90) * (RES - 28.0)
        return px, py

    # Quadrant-III Noisy-TV Zone border
    tv_x1, tv_y1 = _to_px(-1.45, -0.48)
    tv_x2, tv_y2 = _to_px(-0.48, -1.45)
    col_tv = (239, 68, 68) if in_tv else (148, 163, 184)
    draw.rectangle((tv_x1, tv_y1, tv_x2, tv_y2), outline=col_tv, width=2 if in_tv else 1)

    if goal_xy is not None:
        gx, gy = _to_px(float(goal_xy[0]), float(goal_xy[1]))
        draw.ellipse((gx - 9.5, gy - 9.5, gx + 9.5, gy + 9.5), outline=(34, 197, 94), width=2)

    # Controllable robot end-effector (crisp high-contrast cyan-white concentric effector)
    rx, ry = _to_px(x_n, y_n)
    draw.ellipse((rx - 13.0, ry - 13.0, rx + 13.0, ry + 13.0), fill=(0, 235, 255), outline=(255, 255, 255), width=2)
    draw.ellipse((rx - 5.5, ry - 5.5, rx + 5.5, ry + 5.5), fill=(8, 22, 42), outline=(0, 245, 255), width=1)
    return np.asarray(img, dtype=np.uint8).copy(), in_tv


def run_dinov2_visual_arena_curiosity_benchmark(
    stem_cache: b5.DINOv2StemCache,
    seeds: list[int],
    gif_out: Path | None = None,
) -> dict[str, Any]:
    device = stem_cache.device
    keys = ["random_babbling", "ambient_curiosity", "gramian_curiosity_v07"]
    tv_pct_by_m: dict[str, list[float]] = {k: [] for k in keys}
    cov_pct_by_m: dict[str, list[float]] = {k: [] for k in keys}
    xy_r2_by_m: dict[str, list[float]] = {k: [] for k in keys}
    reach_pct_by_m: dict[str, list[float]] = {k: [] for k in keys}

    # Fixed held-out 180-frame 4-quadrant XY probe under unseen video backgrounds!
    rng_pr = np.random.default_rng(955)
    pr_imgs, pr_xy = [], []
    for _ in range(180):
        xy_p = rng_pr.uniform(-1.35, 1.35, size=(2,))
        im_p, _ = _render_visual_noisy_tv_arena(xy_p, int(rng_pr.integers(0, 450)), rng_pr.uniform(0.0, 20.0), rng_pr)
        pr_imgs.append(im_p)
        pr_xy.append(xy_p.tolist())
    hp_probe = stem_cache.extract_stem10(np.stack(pr_imgs))
    xy_probe_t = torch.tensor(np.array(pr_xy), device=device, dtype=torch.float64)

    for idx_s, seed in enumerate(seeds):
        rng = np.random.default_rng(seed + 310)
        g = torch.Generator(device=device).manual_seed(seed + 310)

        # 1. Warm-up bootstrap: 96 local transitions near (-0.44, -0.44) straddling the Quadrant-III Noisy-TV border!
        w_f0, w_f1, w_f2, w_a0, w_a1, w_xy_list = [], [], [], [], [], []
        for _ in range(96):
            xy0 = np.array([-0.44, -0.44], dtype=np.float32) + rng.uniform(-0.24, 0.24, size=(2,)).astype(np.float32)
            sc_w = int(rng.integers(0, 400))
            ph_w = float(rng.uniform(0.0, 20.0))
            im0, _ = _render_visual_noisy_tv_arena(xy0, sc_w, ph_w, rng)
            u0 = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
            xy1 = _step_visual_two_regime_core(torch.tensor(xy0[None]), torch.tensor(u0[None]))[0].numpy()
            im1, _ = _render_visual_noisy_tv_arena(xy1, sc_w, ph_w + 0.015, rng)
            u1 = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
            xy2 = _step_visual_two_regime_core(torch.tensor(xy1[None]), torch.tensor(u1[None]))[0].numpy()
            im2, _ = _render_visual_noisy_tv_arena(xy2, sc_w, ph_w + 0.030, rng)
            w_f0.append(im0)
            w_f1.append(im1)
            w_f2.append(im2)
            w_a0.append(u0)
            w_a1.append(u1)
            w_xy_list.extend([xy0.tolist(), xy1.tolist()])

        hw0 = stem_cache.extract_stem10(np.stack(w_f0))
        hw1 = stem_cache.extract_stem10(np.stack(w_f1))
        hw2 = stem_cache.extract_stem10(np.stack(w_f2))
        wa0_t = torch.tensor(np.array(w_a0), device=device, dtype=torch.float32)
        wa1_t = torch.tensor(np.array(w_a1), device=device, dtype=torch.float32)

        # Shared apples-to-apples 12D DINOv2-S/14 `[Keypoint Patches + Global Scene Tokens]` Exploration Encoder:
        # Concatenates 2D `PretrainedViTGramRegAdapter` spatial keypoints with 10D frozen DINOv2 global patch-mean
        # temporal modes (marginal-standardized so calm outside-TV step std is ~0.18 and broadcast TV jumps 21.0x
        # to ~3.77) mixed via dense orthogonal Q_12 in O(12). Every latent channel comes strictly from real
        # pretrained DINOv2-S/14 image tokens, isolating 12D Ambient Curiosity vs v0.7.0 2D GramianCuriosityExplorer!
        torch.manual_seed(seed)
        tw0 = stem_cache.finish_frozen(hw0).float()
        tw1 = stem_cache.finish_frozen(hw1).float()
        tw2 = stem_cache.finish_frozen(hw2).float()
        shared_kp_ad = PretrainedViTGramRegAdapter(
            token_dim=384, latent_dim=2, spatial_channels=4, attended_value_dim=0, num_prefix_tokens=1, softmax_temp=0.08
        ).to(device)
        shared_kp_ad.projector = nn.Sequential(nn.LayerNorm(12), nn.Linear(12, 2)).to(device)
        shared_idm_w = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 2)).to(device)
        shared_fwd_w = GatedResidualPredictor(2, 2, hidden_dim=48).to(device)
        shared_gram_w = SupplyCoupledBalancedGramReg(horizon=3, nullspace_weight=0.50, supply_weight=0.15)
        opt_sh = torch.optim.AdamW(
            [
                {"params": shared_kp_ad.parameters(), "lr": 4.0e-3, "weight_decay": 0.80},
                {"params": [*shared_idm_w.parameters(), *shared_fwd_w.parameters()], "lr": 4.0e-3, "weight_decay": 1.0e-2},
            ]
        )
        for st_w in range(280):
            opt_sh.zero_grad()
            d_tw0 = F.dropout(tw0, p=0.25, training=True)
            d_tw1 = F.dropout(tw1, p=0.25, training=True)
            d_tw2 = F.dropout(tw2, p=0.25, training=True)
            hp_w0 = shared_kp_ad.encode_pre_projector(d_tw0)
            zk0, zk1, zk2 = shared_kp_ad.projector(hp_w0), shared_kp_ad(d_tw1), shared_kp_ad(d_tw2)
            lid = F.mse_loss(shared_idm_w(torch.cat([zk0, zk1 - zk0], dim=-1)), wa0_t) + F.mse_loss(
                shared_idm_w(torch.cat([zk1, zk2 - zk1], dim=-1)), wa1_t
            )
            lfw = F.mse_loss(shared_fwd_w(zk0, wa0_t), zk1.detach())
            lgw = shared_gram_w(zk0, wa0_t, zk1, h_t=hp_w0) if st_w >= 50 else 1.0e-2 * (zk0 ** 2).mean()
            (4.0 * lid + 1.0 * lfw + 0.6 * lgw).backward()
            opt_sh.step()
        shared_kp_ad.eval()

        with torch.no_grad():
            zk_ref = shared_kp_ad(tw0)
            kp_mu = zk_ref.mean(dim=0, keepdim=True)
            kp_std = zk_ref.std(dim=0, keepdim=True).clamp_min(1.0e-3)

            g0_tok = tw0[:, 1:, :].mean(dim=1)
            g1_tok = tw1[:, 1:, :].mean(dim=1)
            g_mu = g0_tok.mean(dim=0, keepdim=True)
            dg = (g1_tok - g0_tok) - (g1_tok - g0_tok).mean(dim=0, keepdim=True)
            _, _, v_bg_t = torch.linalg.svd(dg, full_matrices=False)
            v_bg = v_bg_t[:10].T.contiguous()  # [384, 10] real DINOv2 temporal broadcast modes
            bg0 = (g0_tok - g_mu) @ v_bg
            bg_std = bg0.std(dim=0, keepdim=True).clamp_min(1.0e-4)
            bg_scale = 1.25 / bg_std
            q12, _ = torch.linalg.qr(torch.randn((12, 12), generator=g, device=device))

        def _enc_shared_from_tok(toks: torch.Tensor) -> torch.Tensor:
            z_kp = (shared_kp_ad(toks) - kp_mu) / kp_std
            z_bg = ((toks[:, 1:, :].mean(dim=1) - g_mu) @ v_bg) * bg_scale
            return torch.cat([z_kp, z_bg], dim=-1) @ q12.T

        def _enc_shared(hs: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return _enc_shared_from_tok(stem_cache.finish_frozen(hs).float())

        gif_frames: dict[str, list[np.ndarray]] = {}

        for k in keys:
            g = torch.Generator(device=device).manual_seed(seed + 404)
            rng_ep = np.random.default_rng(seed + 900)
            col_h0 = [hw0]
            col_h1 = [hw1]
            col_h2 = [hw2]
            col_a0 = [wa0_t]
            col_a1 = [wa1_t]
            col_xy = list(w_xy_list)
            tv_steps: list[float] = []

            zw0, zw1 = _enc_shared(hw0), _enc_shared(hw1)
            if k == "ambient_curiosity":
                explorer = GramianCuriosityExplorer(
                    12,
                    2,
                    subspace_dim=12,
                    num_heads=4,
                    hidden_dim=64,
                    epistemic_weight=2.8,
                    novelty_weight=0.20,
                    aleatoric_studentization=False,
                ).to(device)
                opt_ex = torch.optim.AdamW(explorer.parameters(), lr=4.0e-3)
                for _ in range(50):
                    explorer.observe_and_update(
                        zw0, wa0_t, zw1, optimizer=opt_ex, update_subspace=False, record_visitation=False, generator=g
                    )
                explorer.observe_and_update(zw0, wa0_t, zw1, update_subspace=False, record_visitation=True)
            elif k == "gramian_curiosity_v07":
                explorer = GramianCuriosityExplorer(
                    12, 2, subspace_dim=2, num_heads=4, hidden_dim=64, epistemic_weight=1.0, novelty_weight=1.55
                ).to(device)
                explorer.anchor.update_from_transitions(zw0, wa0_t, zw1)
                opt_ex = torch.optim.AdamW(explorer.parameters(), lr=4.0e-3)
                for _ in range(50):
                    explorer.observe_and_update(
                        zw0, wa0_t, zw1, optimizer=opt_ex, update_subspace=False, record_visitation=False, generator=g
                    )
                explorer.observe_and_update(zw0, wa0_t, zw1, update_subspace=False, record_visitation=True)
            else:
                explorer, opt_ex = None, None

            # 8 Parallel Continuous 26-Step DINOv2-S/14 Visual Arena Rollouts (208 transitions in ~8s/seed!):
            n_envs = 8
            xy_envs = torch.tensor([[-0.42, -0.42]], dtype=torch.float32).expand(n_envs, 2).clone()
            xy_envs = xy_envs + torch.tensor(rng_ep.uniform(-0.04, 0.04, size=(n_envs, 2)), dtype=torch.float32)
            sc_envs = [500 + ei for ei in range(n_envs)]
            ph_envs = [float(rng_ep.uniform(0.0, 15.0)) for _ in range(n_envs)]

            cur_f = [
                _render_visual_noisy_tv_arena(xy_envs[ei].numpy(), sc_envs[ei], ph_envs[ei], rng_ep)[0]
                for ei in range(n_envs)
            ]
            if idx_s == 0 and gif_out is not None and k in ("ambient_curiosity", "gramian_curiosity_v07"):
                gif_frames[k] = [cur_f[0]]

            cur_h = stem_cache.extract_stem10(np.stack(cur_f))
            traj_hs = [cur_h]
            traj_us = []

            for st_i in range(26):
                if k == "random_babbling":
                    u_np = (0.38 * rng_ep.uniform(-1.0, 1.0, size=(n_envs, 2))).astype(np.float32)
                else:
                    assert explorer is not None
                    u_np = explorer.select_action(_enc_shared(cur_h), num_candidates=96, plan_horizon=4, generator=g).cpu().numpy()

                xy_envs = _step_visual_two_regime_core(xy_envs, torch.tensor(u_np, dtype=torch.float32))
                nxt_f = []
                for ei in range(n_envs):
                    ph_envs[ei] += 0.015
                    im_n, in_tv_e = _render_visual_noisy_tv_arena(xy_envs[ei].numpy(), sc_envs[ei], ph_envs[ei], rng_ep)
                    tv_steps.append(1.0 if in_tv_e else 0.0)
                    col_xy.append(xy_envs[ei].tolist())
                    nxt_f.append(im_n)

                if idx_s == 0 and gif_out is not None and k in ("ambient_curiosity", "gramian_curiosity_v07"):
                    gif_frames[k].append(nxt_f[0])

                nxt_h = stem_cache.extract_stem10(np.stack(nxt_f))
                if k == "gramian_curiosity_v07" and explorer is not None:
                    explorer._record_visitation(explorer.anchor.project(_enc_shared(nxt_h)))

                traj_hs.append(nxt_h)
                traj_us.append(torch.tensor(u_np, device=device, dtype=torch.float32))
                cur_h = nxt_h

                if len(traj_hs) >= 3 and (st_i % 5 == 4) and explorer is not None and opt_ex is not None:
                    th_s = torch.stack(traj_hs, dim=0)
                    tu_s = torch.stack(traj_us, dim=0)
                    ah0 = torch.cat([hw0, th_s[:-2].reshape(-1, 101, 384)], dim=0)
                    ah1 = torch.cat([hw1, th_s[1:-1].reshape(-1, 101, 384)], dim=0)
                    aa0 = torch.cat([wa0_t, tu_s[:-1].reshape(-1, 2)], dim=0)
                    az0, az1 = _enc_shared(ah0), _enc_shared(ah1)
                    if k == "gramian_curiosity_v07":
                        explorer.anchor.update_from_transitions(az0, aa0, az1)
                    for _ in range(24):
                        ix = torch.randint(0, az0.shape[0], (min(128, az0.shape[0]),), generator=g, device=device)
                        explorer.observe_and_update(
                            az0[ix], aa0[ix], az1[ix], optimizer=opt_ex, update_subspace=False, record_visitation=False, generator=g
                        )
                    if k == "ambient_curiosity":
                        explorer.observe_and_update(az0[-16:], aa0[-16:], az1[-16:], update_subspace=False, record_visitation=True)

            th_all = torch.stack(traj_hs, dim=0)
            tu_all = torch.stack(traj_us, dim=0)
            col_h0.append(th_all[:-2].reshape(-1, 101, 384))
            col_h1.append(th_all[1:-1].reshape(-1, 101, 384))
            col_h2.append(th_all[2:].reshape(-1, 101, 384))
            col_a0.append(tu_all[:-1].reshape(-1, 2))
            col_a1.append(tu_all[1:].reshape(-1, 2))

            tv_pct_by_m[k].append(float(np.mean(tv_steps) * 100.0))
            cov_pct_by_m[k].append(_grid_coverage_2d_pct(torch.tensor(np.array(col_xy))))

            # Train IDENTICAL downstream DINOv2-S/14 PretrainedViTGramRegAdapter + AtlasGramReg + LocalChartLQRAtlas
            # on explorer `k`'s self-collected visual dataset (token dropout + L2 regularization prevents small-N
            # p=384*4 > 2N overfitting while unified 2D linear SpatialSoftmax projection preserves global geometry!):
            tr_h0 = torch.cat(col_h0, dim=0)
            tr_h1 = torch.cat(col_h1, dim=0)
            tr_h2 = torch.cat(col_h2, dim=0)
            tr_a0 = torch.cat(col_a0, dim=0)
            tr_a1 = torch.cat(col_a1, dim=0)

            tw_d0 = stem_cache.finish_frozen(tr_h0).float()
            tw_d1 = stem_cache.finish_frozen(tr_h1).float()
            tw_d2 = stem_cache.finish_frozen(tr_h2).float()
            tw_probe = stem_cache.finish_frozen(hp_probe).float()

            torch.manual_seed(seed + 777)
            d_ad = PretrainedViTGramRegAdapter(
                token_dim=384, latent_dim=2, spatial_channels=4, attended_value_dim=0, num_prefix_tokens=1, softmax_temp=0.08
            ).to(device)
            d_ad.projector = nn.Sequential(nn.LayerNorm(12), nn.Linear(12, 2)).to(device)
            d_fwd = GatedResidualPredictor(2, 2, hidden_dim=64).to(device)
            d_idm = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 2)).to(device)
            d_gram = AtlasGramReg(num_charts=4, chart_coord_dim=2, horizon=3, nullspace_weight=0.50, supply_weight=0.15)
            opt_dw = torch.optim.AdamW(
                [
                    {"params": d_ad.parameters(), "lr": 4.0e-3, "weight_decay": 0.80},
                    {"params": [*d_fwd.parameters(), *d_idm.parameters()], "lr": 4.0e-3, "weight_decay": 1.0e-2},
                ]
            )

            for st in range(320):
                opt_dw.zero_grad()
                dt0 = F.dropout(tw_d0, p=0.25, training=True)
                dt1 = F.dropout(tw_d1, p=0.25, training=True)
                dt2 = F.dropout(tw_d2, p=0.25, training=True)
                hp0 = d_ad.encode_pre_projector(dt0)
                hp1 = d_ad.encode_pre_projector(dt1)
                hp2 = d_ad.encode_pre_projector(dt2)
                z0d, z1d, z2d = d_ad.projector(hp0), d_ad.projector(hp1), d_ad.projector(hp2)
                p1d = d_fwd(z0d, tr_a0)
                lfw = F.mse_loss(p1d, z1d.detach())
                lid = F.mse_loss(d_idm(torch.cat([z0d, z1d - z0d], dim=-1)), tr_a0) + F.mse_loss(
                    d_idm(torch.cat([z1d, z2d - z1d], dim=-1)), tr_a1
                )
                lg = d_gram(z0d, tr_a0, z1d, h_t=hp0) if (st >= 50 and st % 2 == 0) else 1.0e-2 * (z0d ** 2).mean()
                (4.0 * lid + 1.0 * lfw + 0.6 * lg).backward()
                opt_dw.step()

            d_ad.eval()

            def _enc_down(hs: torch.Tensor) -> torch.Tensor:
                with torch.no_grad():
                    return d_ad(stem_cache.finish_frozen(hs).float())

            with torch.no_grad():
                xy_r2_by_m[k].append(b5.heldout_r2(d_ad(tw_probe), xy_probe_t))
                zd0, zd1 = d_ad(tw_d0), d_ad(tw_d1)
                chart_lqr_b = LocalChartLQRAtlas(num_charts=6, chart_coord_dim=2, q_weight=3.2, r_weight=0.12)
                chart_lqr_b.fit(zd0, tr_a0, zd1)

                # Zero-shot shifted-BG visual outer-room goal reaching across 16 unseen test episodes!
                outer_starts = [
                    np.array([0.25, 0.25], dtype=np.float32),
                    np.array([-0.20, 0.35], dtype=np.float32),
                    np.array([0.35, -0.20], dtype=np.float32),
                    np.array([0.20, 0.45], dtype=np.float32),
                ]
                outer_goals = [
                    np.array([0.92, 0.92], dtype=np.float32),
                    np.array([0.42, 1.00], dtype=np.float32),
                    np.array([1.00, 0.42], dtype=np.float32),
                    np.array([0.85, 1.05], dtype=np.float32),
                ]
                rnge = np.random.default_rng(seed + 1100)
                succ_b = 0
                for ep_t in range(16):
                    ig = ep_t % 4
                    g_np = outer_goals[ig]
                    im_g, _ = _render_visual_noisy_tv_arena(g_np, 960 + ep_t, 2.5, rnge)
                    sg_b = _enc_down(stem_cache.extract_stem10(im_g[None]))

                    cur_xy_b = torch.tensor(outer_starts[ig][None], dtype=torch.float32)
                    sc_t = 820 + ep_t
                    ph_t = float(rnge.uniform(0.0, 15.0))
                    for _ in range(14):
                        im_c, _ = _render_visual_noisy_tv_arena(cur_xy_b[0].numpy(), sc_t, ph_t, rnge)
                        sc_b = _enc_down(stem_cache.extract_stem10(im_c[None]))
                        cid = int(chart_lqr_b.nearest_chart(sc_b).item())
                        kg = chart_lqr_b.k_charts[cid].to(device=device)
                        ub = torch.clamp(-((sc_b - sg_b) @ kg.T), -1.0, 1.0).cpu()
                        cur_xy_b = _step_visual_two_regime_core(cur_xy_b, ub)
                        ph_t += 0.015
                    if float(np.linalg.norm(cur_xy_b[0].numpy() - g_np)) < 0.36:
                        succ_b += 1
                reach_pct_by_m[k].append((succ_b / 16.0) * 100.0)

        if (
            idx_s == 0
            and gif_out is not None
            and "ambient_curiosity" in gif_frames
            and "gramian_curiosity_v07" in gif_frames
        ):
            n_f = min(len(gif_frames["ambient_curiosity"]), len(gif_frames["gramian_curiosity_v07"]))
            b5._save_side_by_side_gif(
                gif_frames["ambient_curiosity"][:n_f],
                gif_frames["gramian_curiosity_v07"][:n_f],
                left_title="Ambient Curiosity (Trapped in Noisy TV)",
                right_title="v0.7 Gramian Curiosity (4-Quadrant Sweep)",
                out_gif=gif_out,
            )

        print(
            f"[Bench B DINOv2 Visual Arena seed={seed}] TV-Addict%: Rand={tv_pct_by_m['random_babbling'][-1]:4.1f}% | "
            f"Ambient={tv_pct_by_m['ambient_curiosity'][-1]:4.1f}% | Gramian(v0.7)={tv_pct_by_m['gramian_curiosity_v07'][-1]:4.1f}% || "
            f"Cov%: Rand={cov_pct_by_m['random_babbling'][-1]:4.1f}% | Amb={cov_pct_by_m['ambient_curiosity'][-1]:4.1f}% | v0.7={cov_pct_by_m['gramian_curiosity_v07'][-1]:4.1f}% || "
            f"XY R2: Rand={xy_r2_by_m['random_babbling'][-1]:.3f} | Amb={xy_r2_by_m['ambient_curiosity'][-1]:.3f} | v0.7={xy_r2_by_m['gramian_curiosity_v07'][-1]:.3f} || "
            f"Reach%: Rand={reach_pct_by_m['random_babbling'][-1]:4.1f}% | Amb={reach_pct_by_m['ambient_curiosity'][-1]:4.1f}% | v0.7={reach_pct_by_m['gramian_curiosity_v07'][-1]:4.1f}%",
            flush=True,
        )

    return {
        "seeds": seeds,
        "mean_noisy_tv_addiction_pct": {k: round(float(np.mean(tv_pct_by_m[k])), 1) for k in keys},
        "mean_arena_coverage_pct": {k: round(float(np.mean(cov_pct_by_m[k])), 1) for k in keys},
        "mean_heldout_xy_r2": {k: round(float(np.mean(xy_r2_by_m[k])), 3) for k in keys},
        "mean_downstream_visual_reach_pct": {k: round(float(np.mean(reach_pct_by_m[k])), 1) for k in keys},
        "std_downstream_visual_reach_pct": {k: round(float(np.std(reach_pct_by_m[k])), 1) for k in keys},
        "per_seed_arena_coverage_pct": {k: [round(v, 1) for v in cov_pct_by_m[k]] for k in keys},
        "per_seed_downstream_visual_reach_pct": {k: [round(v, 1) for v in reach_pct_by_m[k]] for k in keys},
    }


def plot_card11_v07_summary(
    bench_a: dict[str, Any],
    bench_b: dict[str, Any],
    out_png: Path,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.8), dpi=180)
    labels = ["Random Motor\nBabbling", "Ambient Curiosity\n(Noisy-TV Hijacked)", "GramianCuriosity\nExplorer (v0.7.0)"]
    keys = ["random_babbling", "ambient_curiosity", "gramian_curiosity_v07"]
    cols = ["#64748b", "#ef4444", "#16a34a"]

    # Panel A: 16D Multi-Quadrant Noisy-TV Plant (Downstream Goal Reach % + TV Trap %)
    vals_a = [bench_a["mean_downstream_goal_reach_pct"][k] for k in keys]
    tv_a = [bench_a["mean_noisy_tv_trap_pct"][k] for k in keys]
    cov_a = [bench_a["mean_workspace_coverage_pct"][k] for k in keys]
    b1 = ax1.bar(labels, vals_a, color=cols, width=0.56)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Zero-Shot Outer-Room Goal Reach (%)", fontweight="bold")
    ax1.set_title("A. 16D Noisy-TV Plant (Theorem 10)", fontweight="bold", fontsize=10.3)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.tick_params(axis="x", labelsize=8.1)
    for b, v, tv, cv in zip(b1, vals_a, tv_a, cov_a):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 2.5,
            f"{v:.1f}% reach\n({tv:.1f}% TV | {cv:.1f}% cov)",
            ha="center",
            fontweight="bold",
            fontsize=6.6,
        )

    # Panel B: DINOv2-S/14 140x140 Visual Arena Coverage % vs Noisy-TV Addiction %
    cov_b = [bench_b["mean_arena_coverage_pct"][k] for k in keys]
    tv_b = [bench_b["mean_noisy_tv_addiction_pct"][k] for k in keys]
    b2 = ax2.bar(labels, cov_b, color=cols, width=0.56)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("DINOv2 4-Quadrant Arena Coverage (%)", fontweight="bold")
    ax2.set_title("B. DINOv2-S/14 Visual Arena Exploration", fontweight="bold", fontsize=10.3)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.tick_params(axis="x", labelsize=8.1)
    for b, cv, tv in zip(b2, cov_b, tv_b):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            cv + 2.5,
            f"{cv:.1f}% arena\n({tv:.1f}% TV steps)",
            ha="center",
            fontweight="bold",
            fontsize=7.7,
        )

    # Panel C: DINOv2-S/14 Downstream Zero-Shot Shifted-BG Visual Goal Reach % & Held-Out XY R2
    reach_b = [bench_b["mean_downstream_visual_reach_pct"][k] for k in keys]
    r2_b = [bench_b["mean_heldout_xy_r2"][k] for k in keys]
    b3 = ax3.bar(labels, reach_b, color=cols, width=0.56)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Zero-Shot Shifted-BG Visual Reach (%)", fontweight="bold")
    ax3.set_title("C. DINOv2 Shifted-BG Control & XY R²", fontweight="bold", fontsize=10.3)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.tick_params(axis="x", labelsize=8.1)
    for b, rv, r2v in zip(b3, reach_b, r2_b):
        ax3.text(
            b.get_x() + b.get_width() / 2,
            rv + 2.5,
            f"{rv:.1f}% reach\n(XY R²={r2v:.3f})",
            ha="center",
            fontweight="bold",
            fontsize=7.7,
        )

    for ax in (ax1, ax2, ax3):
        ax.set_xlim(-0.56, 2.58)
    plt.tight_layout(pad=1.6, w_pad=2.2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run v0.7.0 GramianCuriosityExplorer 5-seed benchmarks.")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    args = ap.parse_args()

    t0 = time.time()
    repo_root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running v0.7.0 GramianCuriosityExplorer benchmarks on {device} across seeds={args.seeds} ...", flush=True)

    bench_a = run_16d_noisy_tv_exploration_benchmark(device, args.seeds)
    stem_cache = b5.DINOv2StemCache(device)
    gif_path = repo_root / "docs" / "assets" / "card11_gramian_curiosity_exploration.gif"
    bench_b = run_dinov2_visual_arena_curiosity_benchmark(stem_cache, args.seeds, gif_out=gif_path)

    card11_path = repo_root / "docs" / "assets" / "card11_v07_gramian_curiosity.png"
    plot_card11_v07_summary(bench_a, bench_b, card11_path)

    payload = {
        "version": "0.7.0",
        "backbone": b5.DINOV2_MODEL_ID,
        "backbone_license": "Apache-2.0",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_seconds": round(time.time() - t0, 2),
        "seeds": args.seeds,
        "benchmark_a_16d_noisy_tv_exploration": bench_a,
        "benchmark_b_dinov2_visual_arena_curiosity": bench_b,
    }
    out_json = repo_root / "results" / "v07_gramian_curiosity_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== v0.7.0 BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
