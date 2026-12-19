"""v0.6.0 Benchmark Suite: `GramianSubspaceFlowPredictor` + Procrustes Subspace Anchoring
Closing the `C04` Multimodal Symmetric Contact & Bifurcation Wall (Lean 4.36.0 Theorem 9).

Evaluates across 5 seeds (`11, 23, 37, 53, 71`):
  1. Benchmark A — `16D` Cluttered Symmetric Wedge-Bifurcation Corridor (`d_ctrl = 2`, `K_null = 14`):
     Pushing into the central wedge splitter deflects stochastically into upper/lower hazard traps (`+-0.52`).
     Deterministic L2 (`v0.5.0`) averages `+-0.52` to a phantom safe centerline `0.00` and crashes;
     Ambient `16D` Flow + `SIGReg` drowns in `14` distractor channels; `GramianSubspaceFlowPredictor` (`v0.6.0`)
     resolves both collision branches inside `2D` `U_ctrl` and detours safely to the goal.
  2. Benchmark B — Pretrained Meta `DINOv2-S/14` (`Apache-2.0`) Cluttered Dual-Dock Rigid-Body `PushT`:
     `pymunk` + `shapely` rigid-body T-block manipulation under >88% moving video background + 2 bouncing
     distractor pucks with symmetric `50% / 50%` Left/Right T-Goal docking demonstrations. Compares
     `DINOv2 AvgPool + SIGReg + Ambient 8D Flow`, `v0.5.0 GramReg + Deterministic L2`, and
     `v0.6.0 GramReg + GramianSubspaceFlowPredictor` (`subspace_dim = 5`) using identical pixel-only CEM.

Outputs:
  - `results/v06_subspace_flow_results.json`
  - `docs/assets/card10_v06_subspace_flow.png`
  - `docs/assets/card10_pusht_bifurcation_flow.gif`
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
    GatedResidualPredictor,
    GramianSubspaceFlowPredictor,
    PretrainedViTGramRegAdapter,
    SupplyCoupledBalancedGramReg,
)

DEFAULT_SEEDS = [11, 23, 37, 53, 71]
RES = b5.RES


# =============================================================================
# BENCHMARK A: 16D CLUTTERED SYMMETRIC WEDGE-BIFURCATION CORRIDOR (THEOREM 9)
# =============================================================================
def _step_wedge_corridor(xy: torch.Tensor, u: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    step_delta = torch.stack([0.50 * u[:, 0], 0.98 * u[:, 1]], dim=-1)
    nxt = xy + step_delta
    in_wedge = (xy[:, 0] > -0.45) & (xy[:, 0] < 0.22) & (xy[:, 1].abs() < 0.26) & (u[:, 0] > 0.20)
    signs = torch.where(torch.rand((xy.shape[0],), generator=gen, device=xy.device) > 0.5, 1.0, -1.0)
    y_split = signs * (0.36 + 0.015 * torch.randn((xy.shape[0],), generator=gen, device=xy.device))
    x_split = torch.clamp(xy[:, 0] + 0.50, -1.1, 1.1)
    out_x = torch.where(in_wedge, x_split, torch.clamp(nxt[:, 0], -1.1, 1.1))
    out_y = torch.where(in_wedge, y_split, torch.clamp(nxt[:, 1], -1.15, 1.15))
    return torch.stack([out_x, out_y], dim=-1)


def run_wedge_bifurcation_corridor_benchmark(device: torch.device, seeds: list[int]) -> dict[str, Any]:
    keys = ["ambient_flow_sigreg", "det_l2_gramreg_v05", "subspace_flow_gramreg_v06"]
    safe_goal_by_m: dict[str, list[float]] = {k: [] for k in keys}
    crash_by_m: dict[str, list[float]] = {k: [] for k in keys}
    null_spread_by_m: dict[str, list[float]] = {"ambient_flow_sigreg": [], "subspace_flow_gramreg_v06": []}

    for seed in seeds:
        torch.manual_seed(seed)
        g = torch.Generator(device=device).manual_seed(seed)
        n_tr = 2400
        # 65% global workspace coverage + 35% central corridor interactions so all 3 models observe sharp wedge splits
        n_glob = 1560
        n_wed = n_tr - n_glob
        pos_g = (torch.rand((n_glob, 2), generator=g, device=device) * 2.0 - 1.0) * torch.tensor(
            [[1.05, 1.15]], device=device
        )
        pos_w = torch.stack(
            [
                -0.42 + 0.60 * torch.rand((n_wed,), generator=g, device=device),
                (torch.rand((n_wed,), generator=g, device=device) * 2.0 - 1.0) * 0.24,
            ],
            dim=-1,
        )
        pos = torch.cat([pos_g, pos_w], dim=0)
        nuis0 = torch.randn((n_tr, 14), generator=g, device=device)
        act_g = (torch.rand((n_glob, 2), generator=g, device=device) * 2.0) - 1.0
        act_w = torch.stack(
            [
                0.22 + 0.78 * torch.rand((n_wed,), generator=g, device=device),
                (torch.rand((n_wed,), generator=g, device=device) * 2.0 - 1.0),
            ],
            dim=-1,
        )
        act = torch.cat([act_g, act_w], dim=0)

        pos1 = _step_wedge_corridor(pos, act, g)
        nuis1 = 0.92 * nuis0 + 0.40 * torch.randn((n_tr, 14), generator=g, device=device)
        q_orth, _ = torch.linalg.qr(torch.randn((16, 16), generator=g, device=device))
        obs0 = torch.cat([pos, nuis0], dim=-1) @ q_orth.T
        obs1 = torch.cat([pos1, nuis1], dim=-1) @ q_orth.T

        # 1. Ambient 16D Flow + Isotropic SIGReg (train encoder on workspace play, then fit predictor on corridor)
        enc_amb = nn.Sequential(nn.Linear(16, 48), nn.SiLU(), nn.Linear(48, 16)).to(device)
        det_amb_aux = GatedResidualPredictor(16, 2, hidden_dim=64).to(device)
        opt_amb_e = torch.optim.AdamW([*enc_amb.parameters(), *det_amb_aux.parameters()], lr=3.0e-3)
        for _ in range(320):
            ix = torch.randint(0, n_glob, (256,), generator=g, device=device)
            opt_amb_e.zero_grad()
            z0, z1 = enc_amb(obs0[ix]), enc_amb(obs1[ix])
            zc = z0 - z0.mean(dim=0, keepdim=True)
            lsig = F.mse_loss((zc.T @ zc) / 255.0, torch.eye(16, device=device))
            lfw_a = F.mse_loss(det_amb_aux(z0, act[ix]), z1.detach())
            (lfw_a + 4.0 * lsig).backward()
            opt_amb_e.step()

        flow_amb = GramianSubspaceFlowPredictor(16, 2, subspace_dim=16, hidden_dim=128).to(device)
        opt_amb = torch.optim.AdamW(flow_amb.parameters(), lr=3.0e-3)
        for _ in range(520):
            ix = torch.randint(0, n_tr, (256,), generator=g, device=device)
            opt_amb.zero_grad()
            with torch.no_grad():
                z0, z1 = enc_amb(obs0[ix]), enc_amb(obs1[ix])
            flow_amb.flow_matching_loss(z0, act[ix], z1, update_subspace=False, generator=g).backward()
            opt_amb.step()

        # 2. v0.5.0 GramReg + Deterministic L2 & 3. v0.6.0 GramReg + GramianSubspaceFlow (2D U_ctrl)
        enc_gr = nn.Sequential(nn.Linear(16, 48), nn.SiLU(), nn.Linear(48, 16)).to(device)
        det_gr_aux = GatedResidualPredictor(16, 2, hidden_dim=64).to(device)
        idm_gr = nn.Linear(32, 2).to(device)
        gram = SupplyCoupledBalancedGramReg(horizon=4, nullspace_weight=0.75, supply_weight=0.0)
        opt_gr = torch.optim.AdamW([*enc_gr.parameters(), *det_gr_aux.parameters(), *idm_gr.parameters()], lr=3.0e-3)
        for st in range(320):
            ix = torch.randint(0, n_glob, (256,), generator=g, device=device)
            opt_gr.zero_grad()
            z0, z1 = enc_gr(obs0[ix]), enc_gr(obs1[ix])
            lid = F.mse_loss(idm_gr(torch.cat([z0, z1 - z0], dim=-1)), act[ix])
            lfw = F.mse_loss(det_gr_aux(z0, act[ix]), z1.detach())
            lg = gram(z0, act[ix], z1) if st >= 60 else 1.0e-2 * (z0 ** 2).mean()
            (2.5 * lid + 1.0 * lfw + 1.4 * lg).backward()
            opt_gr.step()

        # Fit both Deterministic L2 predictor (v0.5) and GramianSubspaceFlow (v0.6) on the exact same n_tr transitions!
        det_gr = GatedResidualPredictor(16, 2, hidden_dim=128).to(device)
        opt_det = torch.optim.AdamW(det_gr.parameters(), lr=3.0e-3)
        for _ in range(520):
            ix = torch.randint(0, n_tr, (256,), generator=g, device=device)
            opt_det.zero_grad()
            with torch.no_grad():
                z0, z1 = enc_gr(obs0[ix]), enc_gr(obs1[ix])
            F.mse_loss(det_gr(z0, act[ix]), z1).backward()
            opt_det.step()

        flow_sub = GramianSubspaceFlowPredictor(16, 2, subspace_dim=2, hidden_dim=128).to(device)
        with torch.no_grad():
            flow_sub.anchor.update_from_transitions(enc_gr(obs0[:n_glob]), act[:n_glob], enc_gr(obs1[:n_glob]))
        opt_fs = torch.optim.AdamW(flow_sub.parameters(), lr=3.0e-3)
        for _ in range(520):
            ix = torch.randint(0, n_tr, (256,), generator=g, device=device)
            opt_fs.zero_grad()
            with torch.no_grad():
                z0, z1 = enc_gr(obs0[ix]), enc_gr(obs1[ix])
            flow_sub.flow_matching_loss(z0, act[ix], z1, update_subspace=False, generator=g).backward()
            opt_fs.step()

        enc_amb.eval()
        flow_amb.eval()
        enc_gr.eval()
        det_gr.eval()
        flow_sub.eval()

        with torch.no_grad():
            # Measure generative spread across the 14 orthogonal nullspace directions (Theorem 9 Part 3)
            z_probe = enc_gr(obs0[:1])
            z_probe_amb = enc_amb(obs0[:1])
            a_probe = torch.tensor([[1.0, 0.0]], device=device)
            br_amb = flow_amb.sample_branches(z_probe_amb, a_probe, num_branches=16, num_steps=12, generator=g)[0]
            br_sub = flow_sub.sample_branches(z_probe, a_probe, num_branches=16, num_steps=12, generator=g)[0]
            # Project flow_sub samples onto the 14D orthogonal complement (I - U U^T)
            u_b = flow_sub.anchor.u_basis
            br_sub_perp = br_sub - (br_sub @ u_b) @ u_b.T
            null_spread_by_m["ambient_flow_sigreg"].append(float(br_amb.std(dim=0).mean().item()))
            null_spread_by_m["subspace_flow_gramreg_v06"].append(float(br_sub_perp.std(dim=0).mean().item()))

            haz_xy = torch.tensor(
                [[0.35, 0.36], [0.35, -0.36]],
                device=device,
            )
            haz_obs = torch.cat([haz_xy, torch.randn((haz_xy.shape[0], 14), generator=g, device=device)], dim=-1) @ q_orth.T
            goal_obs = torch.cat(
                [torch.tensor([[0.85, 0.0]], device=device), torch.randn((1, 14), generator=g, device=device)], dim=-1
            ) @ q_orth.T

            # 3-step candidate maneuvers from (-0.15, 0.0) toward (0.85, 0.0):
            # Plan 0 = direct 2-push shortcut [1, 0], [1, 0], [0, 0] (effort = 2.0, hits wedge -> deflects into (0.35, +-0.52)!)
            # Plan 1 = 3-step upper bypass [0, 1], [1, 0], [1, -1] (effort = 4.0, cruises y=+0.90 safely to (0.85, 0.0)!)
            # Plan 2 = 3-step lower bypass [0, -1], [1, 0], [1, 1] (effort = 4.0, cruises y=-0.90 safely to (0.85, 0.0)!)
            cand_plans = (torch.rand((80, 3, 2), generator=g, device=device) * 2.0) - 1.0
            cand_plans[0] = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]], device=device)
            cand_plans[1] = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, -1.0]], device=device)
            cand_plans[2] = torch.tensor([[0.0, -1.0], [1.0, 0.0], [1.0, 1.0]], device=device)

            # Standardize inside U_ctrl for GramReg models so shifted 14D background noise does not corrupt distances
            z0_all_gr = enc_gr(obs0)
            s_std_gr = flow_sub.anchor.project(z0_all_gr).std(dim=0, keepdim=True) + 1.0e-5

            def _proj_metric(z_val: torch.Tensor, mode_k: str) -> torch.Tensor:
                if mode_k == "amb":
                    return z_val
                return flow_sub.anchor.project(z_val) / s_std_gr

            for k, enc_m, mode in [
                ("ambient_flow_sigreg", enc_amb, "amb"),
                ("det_l2_gramreg_v05", enc_gr, "det"),
                ("subspace_flow_gramreg_v06", enc_gr, "sub"),
            ]:
                zg = _proj_metric(enc_m(goal_obs), mode)
                zh = _proj_metric(enc_m(haz_obs), mode)
                r_haz_sq = (0.28 * torch.linalg.norm(zh[0] - zh[1])) ** 2
                succ, crashed = 0, 0
                for ep in range(50):
                    cur_xy = torch.tensor([[-0.15, (ep % 5 - 2) * 0.02]], device=device)
                    cur_nuis = torch.randn((1, 14), generator=g, device=device)
                    z_cur = enc_m(torch.cat([cur_xy, cur_nuis], dim=-1) @ q_orth.T)
                    effort = 0.25 * (cand_plans ** 2).sum(dim=(1, 2))
                    if mode == "det":
                        zb = z_cur.expand(80, -1)
                        pen = torch.zeros(80, device=device)
                        for h_i in range(3):
                            zb = det_gr(zb, cand_plans[:, h_i, :])
                            sb = _proj_metric(zb, mode)
                            d_h = ((sb.unsqueeze(1) - zh.unsqueeze(0)) ** 2).sum(dim=-1).amin(dim=-1)
                            pen = pen + torch.where(d_h < r_haz_sq, 120.0, 0.0)
                        cost = 10.0 * ((_proj_metric(zb, mode) - zg) ** 2).sum(dim=-1) + pen + effort
                    else:
                        fl_m = flow_amb if mode == "amb" else flow_sub
                        m_br = 8
                        zb = z_cur.expand(80 * m_br, -1)
                        pen = torch.zeros(80 * m_br, device=device)
                        for h_i in range(3):
                            a_rep = cand_plans[:, h_i, :].unsqueeze(1).expand(80, m_br, 2).reshape(80 * m_br, 2)
                            zb = fl_m.sample_next(zb, a_rep, num_steps=12, generator=g)
                            sb = _proj_metric(zb, mode)
                            d_h = ((sb.unsqueeze(1) - zh.unsqueeze(0)) ** 2).sum(dim=-1).amin(dim=-1)
                            pen = pen + torch.where(d_h < r_haz_sq, 120.0, 0.0)
                        sb_end = _proj_metric(zb, mode)
                        cost_bm = (10.0 * ((sb_end - zg) ** 2).sum(dim=-1) + pen).view(80, m_br)
                        cost = cost_bm.mean(dim=-1) + effort
                    best_plan = cand_plans[int(torch.argmin(cost).item())]
                    ep_crash = False
                    for h_i in range(3):
                        cur_xy = _step_wedge_corridor(cur_xy, best_plan[h_i : h_i + 1], g)
                        if (0.15 < float(cur_xy[0, 0]) < 0.55) and (0.22 < abs(float(cur_xy[0, 1])) < 0.54):
                            ep_crash = True
                            break
                    if ep_crash:
                        crashed += 1
                    elif float(torch.linalg.norm(cur_xy - torch.tensor([[0.85, 0.0]], device=device))) < 0.30:
                        succ += 1
                safe_goal_by_m[k].append((succ / 50.0) * 100.0)
                crash_by_m[k].append((crashed / 50.0) * 100.0)

        print(
            f"[Bench A 16D Bifurcation seed={seed}] SafeGoal%: Ambient={safe_goal_by_m['ambient_flow_sigreg'][-1]:5.1f}% | "
            f"DetL2(v0.5)={safe_goal_by_m['det_l2_gramreg_v05'][-1]:5.1f}% | "
            f"SubspaceFlow(v0.6)={safe_goal_by_m['subspace_flow_gramreg_v06'][-1]:5.1f}% || "
            f"Crash%: DetL2={crash_by_m['det_l2_gramreg_v05'][-1]:5.1f}% vs v0.6={crash_by_m['subspace_flow_gramreg_v06'][-1]:5.1f}%",
            flush=True,
        )

    return {
        "seeds": seeds,
        "mean_safe_goal_pct": {k: round(float(np.mean(safe_goal_by_m[k])), 1) for k in keys},
        "std_safe_goal_pct": {k: round(float(np.std(safe_goal_by_m[k])), 1) for k in keys},
        "mean_crash_pct": {k: round(float(np.mean(crash_by_m[k])), 1) for k in keys},
        "mean_nullspace_generative_spread": {
            k: round(float(np.mean(v)), 5) for k, v in null_spread_by_m.items()
        },
        "per_seed_safe_goal_pct": {k: [round(v, 1) for v in safe_goal_by_m[k]] for k in keys},
    }


# =============================================================================
# BENCHMARK B: PRETRAINED DINOV2-S/14 SYMMETRIC DUAL-DOCK PUSHT (C04)
# =============================================================================
class DualDockPushTSim(b5.DistractedPushTSim):
    """2D rigid-body `pymunk` PushT with two symmetric green T-goal docks (Left & Right) and an
    empty dead-zone divider in the bottom center — testing pixel-only multimodal JEPA target flow.
    """

    # Symmetric docks matching 8-step 2-segment swing-and-push physical landing poses (midpoint (70,97) has 0.0% overlap!)
    LEFT_DOCK = (50.5, 97.2, -0.230)
    RIGHT_DOCK = (89.8, 97.4, +0.228)

    def render_dual_rgb(self, scene_id: int, ph: float) -> np.ndarray:
        bg = b5.make_dcs_video_bg(scene_id, ph)
        img = Image.fromarray(bg, mode="RGB")
        draw = ImageDraw.Draw(img)

        def _xf(verts: list[tuple[float, float]], ox: float, oy: float, ang: float) -> list[tuple[float, float]]:
            ca, sa = math.cos(ang), math.sin(ang)
            return [(ox + x * ca - y * sa, oy + x * sa + y * ca) for x, y in verts]

        # Render BOTH symmetric green T-Goal Docks + red dead-zone hazard hash in center (70, 92)
        for gx, gy, ga in (self.LEFT_DOCK, self.RIGHT_DOCK):
            draw.polygon(_xf(b5._T_BAR_VERTS, gx, gy, ga), outline=(34, 197, 94), width=2)
            draw.polygon(_xf(b5._T_STEM_VERTS, gx, gy, ga), outline=(34, 197, 94), width=2)
        draw.rectangle((65, 84, 75, 102), outline=(239, 68, 68), width=2)

        # Two autonomous bouncing distractor pucks (W_H = 0)
        for pk_i in range(2):
            dkx = 70.0 + 48.0 * math.sin((1.9 + pk_i * 0.8) * ph + scene_id * 0.7 + pk_i * 2.4)
            dky = 70.0 + 48.0 * math.cos((2.3 + pk_i * 0.6) * ph + scene_id * 1.1 + pk_i * 1.7)
            col_d = (250, 204, 21) if pk_i == 0 else (192, 132, 252)
            draw.ellipse((dkx - 6.5, dky - 6.5, dkx + 6.5, dky + 6.5), fill=col_d, outline=(30, 41, 59))

        bx, by = self.block_body.position
        ba = self.block_body.angle
        draw.polygon(_xf(b5._T_BAR_VERTS, bx, by, ba), fill=(37, 99, 235), outline=(255, 255, 255))
        draw.polygon(_xf(b5._T_STEM_VERTS, bx, by, ba), fill=(37, 99, 235), outline=(255, 255, 255))

        px, py = self.pusher_body.position
        draw.ellipse((px - 7.0, py - 7.0, px + 7.0, py + 7.0), fill=(239, 68, 68), outline=(255, 255, 255))
        return np.asarray(img, dtype=np.uint8).copy()


_LEFT_POLY = b5._t_shapely_poly(*DualDockPushTSim.LEFT_DOCK)
_RIGHT_POLY = b5._t_shapely_poly(*DualDockPushTSim.RIGHT_DOCK)


def dual_dock_coverage_pct(sim: DualDockPushTSim) -> float:
    p = b5._t_shapely_poly(sim.block_body.position.x, sim.block_body.position.y, sim.block_body.angle)
    best = max(p.intersection(_LEFT_POLY).area / _LEFT_POLY.area, p.intersection(_RIGHT_POLY).area / _RIGHT_POLY.area)
    return float(best * 100.0)


def _execute_expert_dock_demo(sim: DualDockPushTSim, branch: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Generate an 8-step 2-segment swing-and-push sequence to Left Dock (-1) or Right Dock (+1)."""
    if branch < 0:
        sw, ps = np.array([0.98, 0.50]), np.array([-0.95, 0.53])
    else:
        sw, ps = np.array([-0.98, 0.50]), np.array([0.95, 0.53])
    sw_n = np.clip(sw + rng.uniform(-0.03, 0.03, size=(2,)), -1.0, 1.0)
    ps_n = np.clip(ps + rng.uniform(-0.03, 0.03, size=(2,)), -1.0, 1.0)
    return [sw_n] * 2 + [ps_n] * 6


def run_dinov2_dualdock_pusht_benchmark(
    stem_cache: b5.DINOv2StemCache,
    seeds: list[int],
    gif_out: Path | None = None,
) -> dict[str, Any]:
    device = stem_cache.device
    keys = ["ambient_flow_sigreg", "det_l2_gramreg_v05", "subspace_flow_gramreg_v06"]
    dock_iou_by_m: dict[str, list[float]] = {k: [] for k in keys}
    chamfer_by_m: dict[str, list[float]] = {k: [] for k in keys}
    pose_r2_by_m: dict[str, list[float]] = {"sigreg": [], "gramreg": []}
    sim = DualDockPushTSim()

    for idx_s, seed in enumerate(seeds):
        rng = np.random.default_rng(seed + 77)
        g = torch.Generator(device=device).manual_seed(seed + 77)

        # 1. Collect 640 random play transitions (for self-supervised 1-step world model)
        #    + 240 symmetric bimodal goal demonstrations (50% Left Dock, 50% Right Dock, for terminal goal flow!)
        n_play = 640
        f0_l, f1_l, f2_l, a0_l, a1_l, st_l = [], [], [], [], [], []
        for _ in range(n_play):
            bx0 = rng.uniform(36.0, 104.0)
            by0 = rng.uniform(42.0, 102.0)
            ba0 = rng.uniform(-0.45, 0.45)
            ang = rng.uniform(0.0, 6.2831853)
            rad = rng.uniform(18.0, 23.5)
            px0 = float(np.clip(bx0 + rad * math.cos(ang), 16.0, RES - 16.0))
            py0 = float(np.clip(by0 + rad * math.sin(ang), 16.0, RES - 16.0))
            sim.reset_state(bx0, by0, ba0, px0, py0)
            sc = int(rng.integers(0, 500))
            ph = rng.uniform(0.0, 20.0)
            f0_l.append(sim.render_dual_rgb(sc, ph))
            st_l.append(
                [
                    sim.block_body.position.x,
                    sim.block_body.position.y,
                    sim.block_body.angle,
                    sim.pusher_body.position.x,
                    sim.pusher_body.position.y,
                ]
            )

            def _play_u() -> np.ndarray:
                dx = sim.block_body.position.x - sim.pusher_body.position.x
                dy = sim.block_body.position.y - sim.pusher_body.position.y
                nd = max(math.hypot(dx, dy), 1.0)
                return np.clip(0.58 * np.array([dx / nd, dy / nd]) + rng.uniform(-0.82, 0.82, size=(2,)), -1.0, 1.0)

            u0 = _play_u()
            sim.step(u0)
            ph += 0.14
            f1_l.append(sim.render_dual_rgb(sc, ph))
            u1 = _play_u()
            sim.step(u1)
            ph += 0.14
            f2_l.append(sim.render_dual_rgb(sc, ph))
            a0_l.append(u0)
            a1_l.append(u1)

        # Collect 360 continuous uniform flank-sweep macro transitions s ~ Uniform(-1.05, 1.05) (unimodal uniform sweep
        # across Left -> Center Dead-Zone -> Right, zero bimodal clustering!) for closed-form Linear Ridge IDM.
        n_macro = 360
        fm_s, fm_e, am_l = [], [], []
        for _ in range(n_macro):
            bx_m = 70.0 + rng.uniform(-2.5, 2.5)
            by_m = 56.0 + rng.uniform(-2.0, 2.0)
            ba_m = rng.uniform(-0.05, 0.05)
            sim.reset_state(bx_m, by_m, ba_m, bx_m, by_m - 20.5)
            sc_m = int(rng.integers(0, 500))
            ph_m = rng.uniform(0.0, 20.0)
            fm_s.append(sim.render_dual_rgb(sc_m, ph_m))
            s_sweep = rng.uniform(-1.05, 1.05)
            u_sw = np.array([np.clip(s_sweep + rng.uniform(-0.05, 0.05), -1.0, 1.0), rng.uniform(0.45, 0.55)])
            u_ps = np.array([np.clip(-0.97 * s_sweep + rng.uniform(-0.06, 0.06), -1.0, 1.0), rng.uniform(0.48, 0.58)])
            for _ in range(2):
                sim.step(u_sw)
                ph_m += 0.14
            for _ in range(6):
                sim.step(u_ps)
                ph_m += 0.14
            fm_e.append(sim.render_dual_rgb(sc_m, ph_m))
            am_l.append(np.concatenate([u_sw, u_ps]))

        n_demo = 240
        demo_start_imgs, demo_end_imgs = [], []
        for d_i in range(n_demo):
            bx_s = 70.0 + rng.uniform(-2.0, 2.0)
            by_s = 56.0 + rng.uniform(-1.5, 1.5)
            ba_s = rng.uniform(-0.04, 0.04)
            sim.reset_state(bx_s, by_s, ba_s, bx_s, by_s - 20.5)
            sc_d = int(rng.integers(0, 500))
            ph_d = rng.uniform(0.0, 20.0)
            demo_start_imgs.append(sim.render_dual_rgb(sc_d, ph_d))
            branch = -1 if (d_i % 2 == 0) else +1
            for a_step in _execute_expert_dock_demo(sim, branch, rng):
                sim.step(a_step)
                ph_d += 0.14
            demo_end_imgs.append(sim.render_dual_rgb(sc_d, ph_d))

        h0 = stem_cache.extract_stem10(np.stack(f0_l))
        h1 = stem_cache.extract_stem10(np.stack(f1_l))
        h2 = stem_cache.extract_stem10(np.stack(f2_l))
        hm_s = stem_cache.extract_stem10(np.stack(fm_s))
        hm_e = stem_cache.extract_stem10(np.stack(fm_e))
        hd_start = stem_cache.extract_stem10(np.stack(demo_start_imgs))
        hd_end = stem_cache.extract_stem10(np.stack(demo_end_imgs))
        a0t = torch.tensor(np.array(a0_l), device=device, dtype=torch.float32)
        a1t = torch.tensor(np.array(a1_l), device=device, dtype=torch.float32)
        amt = torch.tensor(np.array(am_l), device=device, dtype=torch.float32)
        stt = torch.tensor(np.array(st_l), device=device, dtype=torch.float64)

        # --- Model 1: DINOv2 AvgPool + Isotropic SIGReg + Ambient 8D Goal Flow ---
        p0 = stem_cache.finish_frozen(h0)[:, 1:].mean(dim=1).float()
        p1 = stem_cache.finish_frozen(h1)[:, 1:].mean(dim=1).float()
        pd_s = stem_cache.finish_frozen(hd_start)[:, 1:].mean(dim=1).float()
        pd_e = stem_cache.finish_frozen(hd_end)[:, 1:].mean(dim=1).float()

        torch.manual_seed(seed)
        s_proj = nn.Sequential(nn.Linear(384, 64), nn.SiLU(), nn.Linear(64, 8)).to(device)
        s_fwd = GatedResidualPredictor(8, 2, hidden_dim=64, init_gate=0.15).to(device)
        opt_s = torch.optim.AdamW([*s_proj.parameters(), *s_fwd.parameters()], lr=3.0e-3, weight_decay=1.0e-2)
        for _ in range(260):
            ix = torch.randint(0, n_play, (256,), generator=g, device=device)
            opt_s.zero_grad()
            z0, z1 = s_proj(p0[ix]), s_proj(p1[ix])
            zc = z0 - z0.mean(dim=0, keepdim=True)
            lsig = F.mse_loss((zc.T @ zc) / 255.0, torch.eye(8, device=device))
            lfw = F.mse_loss(s_fwd(z0, a0t[ix]), z1.detach())
            (lfw + 5.0 * lsig).backward()
            opt_s.step()

        s_proj.eval()
        s_fwd.eval()
        pm_s = stem_cache.finish_frozen(hm_s)[:, 1:].mean(dim=1).float()
        pm_e = stem_cache.finish_frozen(hm_e)[:, 1:].mean(dim=1).float()
        with torch.no_grad():
            zms_s, zme_s = s_proj(pm_s), s_proj(pm_e)
            xs_idm = torch.cat([zms_s, zme_s - zms_s, torch.ones((n_macro, 1), device=device)], dim=-1).double()
            reg_s = 1.0 * torch.eye(17, device=device, dtype=torch.float64)
            reg_s[-1, -1] = 1.0e-4
            w_idm_s = torch.linalg.solve(xs_idm.T @ xs_idm + reg_s, xs_idm.T @ amt.double()).float()

        amb_goal_flow = GramianSubspaceFlowPredictor(8, 1, subspace_dim=8, hidden_dim=96).to(device)
        opt_ag = torch.optim.AdamW(amb_goal_flow.parameters(), lr=3.0e-3)
        dummy_a = torch.zeros((n_demo, 1), device=device)
        with torch.no_grad():
            zds_s, zde_s = s_proj(pd_s), s_proj(pd_e)
        for _ in range(360):
            ix = torch.randint(0, n_demo, (128,), generator=g, device=device)
            opt_ag.zero_grad()
            amb_goal_flow.flow_matching_loss(
                zds_s[ix], dummy_a[ix], zde_s[ix], update_subspace=False, generator=g
            ).backward()
            opt_ag.step()
        amb_goal_flow.eval()

        # --- Shared Encoder for v0.5.0 & v0.6.0: DINOv2 top-2 blocks (2e-6) + PretrainedViTGramRegAdapter + SupplyCoupledBalancedGramReg ---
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
            latent_dim=8,
            spatial_channels=10,
            attended_value_dim=6,
            num_prefix_tokens=1,
            softmax_temp=0.14,
            context_weight=0.50,
        ).to(device)
        v_fwd = GatedResidualPredictor(8, 2, hidden_dim=64, init_gate=0.15).to(device)
        v_idm = nn.Linear(24, 4).to(device)
        v_gram = SupplyCoupledBalancedGramReg(
            horizon=4, temper_alpha=0.25, nullspace_weight=0.70, supply_weight=0.35, min_supply_floor=0.25
        )
        opt_v = torch.optim.AdamW(
            [
                {"params": [*top_stu.parameters(), *nrm_stu.parameters()], "lr": 2.0e-6, "weight_decay": 1.0e-4},
                {"params": [*v_ad.parameters(), *v_fwd.parameters(), *v_idm.parameters()], "lr": 3.0e-3, "weight_decay": 2.0e-2},
            ]
        )

        def _rtop(hs: torch.Tensor, blks: nn.ModuleList, nrm: nn.Module) -> torch.Tensor:
            x = hs
            for b in blks:
                x = b(x)
            return nrm(x)

        for st in range(280):
            ix = torch.randint(0, n_play, (256,), generator=g, device=device)
            opt_v.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                tc = _rtop(torch.cat([h0[ix], h1[ix], h2[ix]], dim=0), top_stu, nrm_stu)
                hpc = v_ad.encode_pre_projector(tc)
                zc = v_ad.projector(hpc)
                z0v, z1v, z2v = zc.chunk(3, dim=0)
                hp0, _, _ = hpc.chunk(3, dim=0)
                stk0, _, _ = tc.chunk(3, dim=0)
                with torch.no_grad():
                    teak = _rtop(h0[ix], top_tea, nrm_tea)
                lp, _ = v_ad.compute_patch_anchor_loss(
                    stk0, teak, torch.rand((256, 100), generator=g, device=device) < 0.50
                )
                p1v = v_fwd(z0v, a0t[ix])
                p2v = v_fwd(p1v, a1t[ix])
                lfw = F.mse_loss(p1v, z1v) + F.mse_loss(p2v, z2v)
                lid = F.mse_loss(
                    v_idm(torch.cat([z0v, z1v - z0v, z2v - z1v], dim=-1)),
                    torch.cat([a0t[ix], a1t[ix]], dim=-1),
                )
                lg = (
                    v_gram(z0v, a0t[ix], z1v, h_t=hp0[:, :30])
                    if (st >= 90 and st % 2 == 0)
                    else 5.0e-3 * (z0v.float() ** 2).mean()
                )
                (3.0 * lid + 0.8 * lfw + 1.2 * lg + 0.15 * lp).backward()
            opt_v.step()
            with torch.no_grad():
                for ps, pt in zip(
                    [*top_stu.parameters(), *nrm_stu.parameters()],
                    [*top_tea.parameters(), *nrm_tea.parameters()],
                ):
                    pt.data.lerp_(ps.data, 0.01)

        top_stu.eval()
        nrm_stu.eval()
        v_ad.eval()
        v_fwd.eval()

        def _enc_v(hs: torch.Tensor) -> torch.Tensor:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                return v_ad(_rtop(hs, top_stu, nrm_stu)).float()

        with torch.no_grad():
            zv0 = _enc_v(h0)
            zv1 = _enc_v(h1)
            zms_v = _enc_v(hm_s)
            zme_v = _enc_v(hm_e)
            zds_v = _enc_v(hd_start)
            zde_v = _enc_v(hd_end)
            pose_r2_by_m["sigreg"].append(b5.heldout_r2(s_proj(p0), stt[:, :3]))
            pose_r2_by_m["gramreg"].append(b5.heldout_r2(zv0, stt[:, :3]))

        sub_goal_flow = GramianSubspaceFlowPredictor(8, 1, subspace_dim=5, hidden_dim=128).to(device)
        sub_goal_flow.anchor.update_from_transitions(zv0, a0t, zv1, include_bilinear_actions=True)
        with torch.no_grad():
            sms_v = sub_goal_flow.anchor.project(zms_v)
            sme_v = sub_goal_flow.anchor.project(zme_v)
            xv_idm = torch.cat([sms_v, sme_v - sms_v, torch.ones((n_macro, 1), device=device)], dim=-1).double()
            reg_v = 0.5 * torch.eye(11, device=device, dtype=torch.float64)
            reg_v[-1, -1] = 1.0e-4
            w_idm_v = torch.linalg.solve(xv_idm.T @ xv_idm + reg_v, xv_idm.T @ amt.double()).float()

        # Model 2 (v0.5.0): Deterministic L2 Future-Goal Predictor (VL-JEPA / I-JEPA L2 regression z_0 -> z_T)
        det_goal_net = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 8)).to(device)
        opt_dg = torch.optim.AdamW(det_goal_net.parameters(), lr=3.0e-3)
        for _ in range(320):
            ix = torch.randint(0, n_demo, (128,), generator=g, device=device)
            opt_dg.zero_grad()
            F.mse_loss(det_goal_net(zds_v[ix]), zde_v[ix]).backward()
            opt_dg.step()
        det_goal_net.eval()

        opt_sg = torch.optim.AdamW(sub_goal_flow.parameters(), lr=3.0e-3)
        for _ in range(420):
            ix = torch.randint(0, n_demo, (128,), generator=g, device=device)
            opt_sg.zero_grad()
            sub_goal_flow.flow_matching_loss(
                zds_v[ix], dummy_a[ix], zde_v[ix], update_subspace=False, generator=g
            ).backward()
            opt_sg.step()
        sub_goal_flow.eval()

        # Closed-loop pixel-only evaluation across 14 unseen shifted-background test episodes!
        with torch.no_grad():
            # Reference ground-truth dock latents (for Chamfer branch-recall diagnostic only, never given to planner!)
            sim.reset_state(*DualDockPushTSim.LEFT_DOCK, 52.0, 82.0)
            hl_ref = stem_cache.extract_stem10(sim.render_dual_rgb(991, 1.8)[None])
            sim.reset_state(*DualDockPushTSim.RIGHT_DOCK, 88.0, 82.0)
            hr_ref = stem_cache.extract_stem10(sim.render_dual_rgb(991, 1.8)[None])
            zl_v, zr_v = _enc_v(hl_ref), _enc_v(hr_ref)
            zl_s = s_proj(stem_cache.finish_frozen(hl_ref)[:, 1:].mean(dim=1).float())
            zr_s = s_proj(stem_cache.finish_frozen(hr_ref)[:, 1:].mean(dim=1).float())

            # Evaluate bimodal branch Chamfer distance from canonical symmetric start
            sim.reset_state(70.0, 56.0, 0.0, 70.0, 35.5)
            h_can = stem_cache.extract_stem10(sim.render_dual_rgb(992, 2.2)[None])
            zc_v = _enc_v(h_can)
            zc_s = s_proj(stem_cache.finish_frozen(h_can)[:, 1:].mean(dim=1).float())
            da1 = torch.zeros((1, 1), device=device)

            br_amb_g = amb_goal_flow.sample_branches(zc_s, da1, num_branches=16, num_steps=12, generator=g)[0]
            z_det_g = det_goal_net(zc_v)
            br_sub_g = sub_goal_flow.sample_branches(zc_v, da1, num_branches=16, num_steps=12, generator=g)[0]

            chamfer_by_m["ambient_flow_sigreg"].append(
                float(0.5 * (torch.linalg.norm(br_amb_g - zl_s, dim=-1).min() + torch.linalg.norm(br_amb_g - zr_s, dim=-1).min()))
            )
            chamfer_by_m["det_l2_gramreg_v05"].append(
                float(0.5 * (torch.linalg.norm(z_det_g - zl_v) + torch.linalg.norm(z_det_g - zr_v)))
            )
            chamfer_by_m["subspace_flow_gramreg_v06"].append(
                float(0.5 * (torch.linalg.norm(br_sub_g - zl_v, dim=-1).min() + torch.linalg.norm(br_sub_g - zr_v, dim=-1).min()))
            )

            gif_traces: dict[str, list[np.ndarray]] = {}
            for k in keys:
                ious_ep = []
                rnge = np.random.default_rng(seed + 1300)
                for ep in range(14):
                    bx_i = 70.0 + (rnge.uniform(-2.0, 2.0) if ep > 0 else 0.0)
                    by_i = 56.0 + (rnge.uniform(-1.5, 1.5) if ep > 0 else 0.0)
                    ba_i = rnge.uniform(-0.04, 0.04) if ep > 0 else 0.0
                    sim.reset_state(bx_i, by_i, ba_i, bx_i, by_i - 20.5)
                    sc_e = 820 + ep
                    ph_e = rnge.uniform(0.0, 20.0) if ep > 0 else 1.4
                    im0 = sim.render_dual_rgb(sc_e, ph_e)
                    if idx_s == 0 and ep == 0 and k in ("det_l2_gramreg_v05", "subspace_flow_gramreg_v06"):
                        gif_traces[k] = [im0]
                    h_init = stem_cache.extract_stem10(im0[None])

                    # Sample ONE committed target goal embedding from I_0, then decode via exact affine Linear Ridge IDM!
                    if k == "ambient_flow_sigreg":
                        z_init = s_proj(stem_cache.finish_frozen(h_init)[:, 1:].mean(dim=1).float())
                        z_tgt = amb_goal_flow.sample_next(z_init, da1, num_steps=12, generator=g)
                        feat_u = torch.cat([z_init, z_tgt - z_init, torch.ones((1, 1), device=device)], dim=-1)
                        u_4d = torch.clamp(feat_u @ w_idm_s, -1.0, 1.0)[0].detach().cpu().numpy()
                    elif k == "det_l2_gramreg_v05":
                        z_init = _enc_v(h_init)
                        z_tgt = det_goal_net(z_init)
                        s_i, s_t = sub_goal_flow.anchor.project(z_init), sub_goal_flow.anchor.project(z_tgt)
                        feat_u = torch.cat([s_i, s_t - s_i, torch.ones((1, 1), device=device)], dim=-1)
                        u_4d = torch.clamp(feat_u @ w_idm_v, -1.0, 1.0)[0].detach().cpu().numpy()
                    else:
                        z_init = _enc_v(h_init)
                        z_tgt = sub_goal_flow.sample_next(z_init, da1, num_steps=12, generator=g)
                        s_i, s_t = sub_goal_flow.anchor.project(z_init), sub_goal_flow.anchor.project(z_tgt)
                        feat_u = torch.cat([s_i, s_t - s_i, torch.ones((1, 1), device=device)], dim=-1)
                        u_4d = torch.clamp(feat_u @ w_idm_v, -1.0, 1.0)[0].detach().cpu().numpy()

                    best_seq = [u_4d[:2]] * 2 + [u_4d[2:]] * 6
                    for step_t in range(8):
                        sim.step(best_seq[step_t])
                        ph_e += 0.14
                        if idx_s == 0 and ep == 0 and k in ("det_l2_gramreg_v05", "subspace_flow_gramreg_v06"):
                            gif_traces[k].append(sim.render_dual_rgb(sc_e, ph_e))

                    ious_ep.append(dual_dock_coverage_pct(sim))
                dock_iou_by_m[k].append(float(np.mean(ious_ep)))

            if (
                idx_s == 0
                and gif_out is not None
                and "det_l2_gramreg_v05" in gif_traces
                and "subspace_flow_gramreg_v06" in gif_traces
            ):
                b5._save_side_by_side_gif(
                    gif_traces["det_l2_gramreg_v05"],
                    gif_traces["subspace_flow_gramreg_v06"],
                    left_title="v0.5 Det-L2 (Averages into Dead-Zone)",
                    right_title="v0.6 SubspaceFlow (Commits to Dock)",
                    out_gif=gif_out,
                )

        print(
            f"[Bench B DINOv2 DualDock PushT seed={seed}] Dock IoU%: Ambient={dock_iou_by_m['ambient_flow_sigreg'][-1]:5.1f}% | "
            f"DetL2(v0.5)={dock_iou_by_m['det_l2_gramreg_v05'][-1]:5.1f}% | "
            f"SubspaceFlow(v0.6)={dock_iou_by_m['subspace_flow_gramreg_v06'][-1]:5.1f}% || "
            f"Chamfer: DetL2={chamfer_by_m['det_l2_gramreg_v05'][-1]:.3f} vs v0.6={chamfer_by_m['subspace_flow_gramreg_v06'][-1]:.3f}",
            flush=True,
        )

    return {
        "seeds": seeds,
        "mean_dual_dock_iou_pct": {k: round(float(np.mean(dock_iou_by_m[k])), 1) for k in keys},
        "std_dual_dock_iou_pct": {k: round(float(np.std(dock_iou_by_m[k])), 1) for k in keys},
        "mean_bimodal_chamfer_error": {k: round(float(np.mean(chamfer_by_m[k])), 3) for k in keys},
        "mean_pose_r2": {k: round(float(np.mean(v)), 3) for k, v in pose_r2_by_m.items()},
        "per_seed_dual_dock_iou_pct": {k: [round(v, 1) for v in dock_iou_by_m[k]] for k in keys},
    }


def plot_card10_v06_summary(
    bench_a: dict[str, Any],
    bench_b: dict[str, Any],
    out_png: Path,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.7), dpi=180)
    labels = ["Ambient Flow\n+ SIGReg", "Deterministic L2\n+ GramReg (v0.5)", "GramianSubspaceFlow\n+ GramReg (v0.6)"]
    keys = ["ambient_flow_sigreg", "det_l2_gramreg_v05", "subspace_flow_gramreg_v06"]
    cols = ["#f97316", "#3b82f6", "#16a34a"]

    # Panel A: 16D Cluttered Symmetric Bifurcation Corridor (Safe Goal Reach % vs Crash %)
    vals_a = [bench_a["mean_safe_goal_pct"][k] for k in keys]
    cr_a = [bench_a["mean_crash_pct"][k] for k in keys]
    b1 = ax1.bar(labels, vals_a, color=cols, width=0.56)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Safe Corridor Goal Reach (%)", fontweight="bold")
    ax1.set_title("A. 16D Bifurcation Corridor (Thm 9)", fontweight="bold", fontsize=10.3)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.tick_params(axis="x", labelsize=8.2)
    for b, v, cr in zip(b1, vals_a, cr_a):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 2.5,
            f"{v:.1f}%\n({cr:.0f}% crash)",
            ha="center",
            fontweight="bold",
            fontsize=7.8,
        )

    # Panel B: DINOv2-S/14 Symmetric Dual-Dock Rigid-Body PushT (Shapely Dock IoU %)
    vals_b = [bench_b["mean_dual_dock_iou_pct"][k] for k in keys]
    ch_b = [bench_b["mean_bimodal_chamfer_error"][k] for k in keys]
    b2 = ax2.bar(labels, vals_b, color=cols, width=0.56)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Shapely Dual-Dock T-Goal IoU (%)", fontweight="bold")
    ax2.set_title("B. DINOv2-S/14 Symmetric Dual-Dock PushT", fontweight="bold", fontsize=10.3)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.tick_params(axis="x", labelsize=8.2)
    for b, v, ch in zip(b2, vals_b, ch_b):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + 2.5,
            f"{v:.1f}%\n(Chamf={ch:.2f})",
            ha="center",
            fontweight="bold",
            fontsize=7.8,
        )

    # Panel C: Seed-by-Seed Dual-Dock PushT IoU (v0.5 Det-L2 Dead-Zone vs v0.6 SubspaceFlow)
    seeds = bench_b["seeds"]
    xs = np.arange(len(seeds))
    w = 0.37
    v05_s = bench_b["per_seed_dual_dock_iou_pct"]["det_l2_gramreg_v05"]
    v06_s = bench_b["per_seed_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]
    m05 = bench_b["mean_dual_dock_iou_pct"]["det_l2_gramreg_v05"]
    m06 = bench_b["mean_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]
    b_05 = ax3.bar(xs - w / 2, v05_s, width=w, color="#3b82f6", label=f"v0.5 Det-L2 ({m05:.1f}% mean)")
    b_06 = ax3.bar(xs + w / 2, v06_s, width=w, color="#16a34a", label=f"v0.6 SubspaceFlow ({m06:.1f}% mean)")
    ax3.set_xticks(xs)
    ax3.set_xticklabels([f"Seed {s}" for s in seeds], fontsize=8.6)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Shapely T-Goal IoU (%)", fontweight="bold")
    ax3.set_title("C. Dual-Dock PushT Across All 5 Seeds", fontweight="bold", fontsize=10.3)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(loc="upper center", fontsize=7.8, framealpha=0.94)
    for b, v in zip(b_05, v05_s):
        ax3.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", fontsize=7.4, color="#1d4ed8")
    for b, v in zip(b_06, v06_s):
        ax3.text(
            b.get_x() + b.get_width() / 2,
            v + 1.8,
            f"{v:.0f}%",
            ha="center",
            fontweight="bold",
            fontsize=7.5,
            color="#15803d",
        )

    plt.tight_layout(pad=1.6, w_pad=2.2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run v0.6.0 GramianSubspaceFlow 5-seed benchmarks.")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    args = ap.parse_args()

    t0 = time.time()
    repo_root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running v0.6.0 GramianSubspaceFlow benchmarks on {device} across seeds={args.seeds} ...", flush=True)

    bench_a = run_wedge_bifurcation_corridor_benchmark(device, args.seeds)
    stem_cache = b5.DINOv2StemCache(device)
    gif_path = repo_root / "docs" / "assets" / "card10_pusht_bifurcation_flow.gif"
    bench_b = run_dinov2_dualdock_pusht_benchmark(stem_cache, args.seeds, gif_out=gif_path)

    card10_path = repo_root / "docs" / "assets" / "card10_v06_subspace_flow.png"
    plot_card10_v06_summary(bench_a, bench_b, card10_path)

    payload = {
        "version": "0.6.0",
        "backbone": b5.DINOV2_MODEL_ID,
        "backbone_license": "Apache-2.0",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_seconds": round(time.time() - t0, 2),
        "seeds": args.seeds,
        "benchmark_a_16d_wedge_bifurcation_corridor": bench_a,
        "benchmark_b_dinov2_dualdock_pusht": bench_b,
    }
    out_json = repo_root / "results" / "v06_subspace_flow_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== v0.6.0 BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
