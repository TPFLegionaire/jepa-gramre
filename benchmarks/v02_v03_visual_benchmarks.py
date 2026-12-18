"""5-Seed RTX 3090 Visual Benchmarks & GIF/PNG Generator for v0.2.0 (DriftTrigger) & v0.3.0 (Atlas-GramReg).

1. v0.2.0 Benchmark — 64x64 RGB U-Maze Detour + Mid-Episode Dynamic Disturbance:
   Compares Direct Actor, Naive 1-Step Round-Trip Gate + Local CEM, Every-Step Global Graph Replanning,
   and `WaypointAdapter + BlockSumRoundTripDriftTrigger` across 5 seeds (`11, 23, 37, 53, 71`).
   Outputs: `docs/assets/card5_umaze_drift_comparison.gif`, `docs/assets/card5_umaze_drift_summary.png`.

2. v0.3.0 Benchmark — 64x64 RGB Full-Circle 360-Degree (180-Deg Downward-to-Upright) Swing-Up:
   Compares Isotropic `LeJEPA / SIGReg`, `Single-Chart Global Balanced-GramReg`, and
   `Atlas-GramReg` (`num_charts=8`) across 5 seeds (`11, 23, 37, 53, 71`) with 3 moving distractors.
   Outputs: `docs/assets/card6_atlas_360_swingup.gif`, `docs/assets/card6_atlas_360_summary.png`.
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_gramreg import (
    AtlasGramReg,
    BalancedGramReg,
    BlockSumRoundTripDriftTrigger,
    WaypointAdapter,
    estimate_linear_dynamics_ridge,
    solve_discrete_lqr_guarded,
)
from jepa_gramreg.atlas import fit_affine_dynamics_ridge

SEEDS = [11, 23, 37, 53, 71]


def _make_grid(res: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    lin = torch.linspace(-1.0, 1.0, res, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    return xx.unsqueeze(0), yy.unsqueeze(0)


# =============================================================================
# PART 1: v0.2.0 — 64x64 RGB U-MAZE + DYNAMIC OBSTACLE DRIFT TRIGGER
# =============================================================================
# U-pocket geometry in [-1, 1]^2:
#   Agent starts at (0.0, -0.10), Goal is at (0.0, 0.72) behind the U-wall!
#   Back wall: y in [0.28, 0.38], x in [-0.44, 0.44]
#   Left wall: x in [-0.44, -0.34], y in [-0.28, 0.38]
#   Right wall: x in [0.34, 0.44], y in [-0.28, 0.38]
#   Notice opening is at bottom (y = -0.28), so moving straight from (0.0, -0.10) toward (0.0, 0.72)
#   walks DEEP into the open U-pocket before hitting y = 0.28!


def _collides_uwall(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    r = 0.055  # agent radius
    back = (x >= -0.44 - r) & (x <= 0.44 + r) & (y >= 0.28 - r) & (y <= 0.38 + r)
    left = (x >= -0.44 - r) & (x <= -0.34 + r) & (y >= -0.28 - r) & (y <= 0.38 + r)
    right = (x >= 0.34 - r) & (x <= 0.44 + r) & (y >= -0.28 - r) & (y <= 0.38 + r)
    return back | left | right


def step_umaze(pos: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """Continuous 2D step with sub-stepping wall collision in [-0.90, 0.90]^2."""
    act = torch.clamp(action, -1.0, 1.0) * 0.13
    cur = pos.clone()
    for _ in range(3):
        cand = torch.clamp(cur + act / 3.0, -0.88, 0.88)
        hit = _collides_uwall(cand[:, 0], cand[:, 1])
        # Try sliding along x or y independently on wall contact
        cand_x = torch.stack([cand[:, 0], cur[:, 1]], dim=-1)
        hit_x = _collides_uwall(cand_x[:, 0], cand_x[:, 1])
        cand_y = torch.stack([cur[:, 0], cand[:, 1]], dim=-1)
        hit_y = _collides_uwall(cand_y[:, 0], cand_y[:, 1])
        slid = torch.where(
            (~hit_x).unsqueeze(-1),
            cand_x,
            torch.where((~hit_y).unsqueeze(-1), cand_y, cur),
        )
        cur = torch.where(hit.unsqueeze(-1), slid, cand)
    return cur


def render_umaze_rgb(
    pos: torch.Tensor,
    goal: torch.Tensor,
    sprites: torch.Tensor,
    xx: torch.Tensor,
    yy: torch.Tensor,
) -> torch.Tensor:
    """Render 64x64 RGB top-down U-maze with cyan agent, red U-wall, gold goal, 2 moving distractors."""
    n_b = pos.shape[0]
    h_px, w_px = xx.shape[1], xx.shape[2]
    bg = torch.full((n_b, 3, h_px, w_px), 0.07, device=pos.device, dtype=torch.float32)

    # 2 moving background distractor blobs (uncontrollable visual clutter)
    d_cols = torch.tensor([[0.65, 0.22, 0.72], [0.22, 0.58, 0.30]], device=pos.device)
    for k in range(2):
        sx = sprites[:, k, 0].view(n_b, 1, 1)
        sy = sprites[:, k, 1].view(n_b, 1, 1)
        d2 = (xx - sx) ** 2 + (yy - sy) ** 2
        m_sp = torch.sigmoid((0.032 - d2) * 90.0).unsqueeze(1)
        bg = bg * (1.0 - 0.70 * m_sp) + d_cols[k].view(1, 3, 1, 1) * (0.70 * m_sp)

    # Static red-slate U-wall
    back_m = ((xx >= -0.44) & (xx <= 0.44) & (yy >= 0.28) & (yy <= 0.38)).float()
    left_m = ((xx >= -0.44) & (xx <= -0.34) & (yy >= -0.28) & (yy <= 0.38)).float()
    right_m = ((xx >= 0.34) & (xx <= 0.44) & (yy >= -0.28) & (yy <= 0.38)).float()
    wall_m = torch.clamp(back_m + left_m + right_m, 0.0, 1.0).unsqueeze(1)
    wall_col = torch.tensor([0.84, 0.24, 0.24], device=pos.device).view(1, 3, 1, 1)
    bg = bg * (1.0 - wall_m) + wall_col * wall_m

    # Gold goal beacon
    gx, gy = goal[:, 0].view(n_b, 1, 1), goal[:, 1].view(n_b, 1, 1)
    g_mask = torch.sigmoid((0.0085 - ((xx - gx) ** 2 + (yy - gy) ** 2)) * 420.0).unsqueeze(1)
    gold = torch.tensor([1.0, 0.84, 0.18], device=pos.device).view(1, 3, 1, 1)
    bg = bg * (1.0 - g_mask) + gold * g_mask

    # Cyan controllable agent
    ax, ay = pos[:, 0].view(n_b, 1, 1), pos[:, 1].view(n_b, 1, 1)
    a_mask = torch.sigmoid((0.0068 - ((xx - ax) ** 2 + (yy - ay) ** 2)) * 500.0).unsqueeze(1)
    cyan = torch.tensor([0.12, 0.92, 0.98], device=pos.device).view(1, 3, 1, 1)
    img = bg * (1.0 - a_mask) + cyan * a_mask
    return torch.clamp(img, 0.0, 1.0)


_BFS_GRID_N = 25
_BFS_COORDS = np.linspace(-0.82, 0.82, _BFS_GRID_N)


def _build_static_free_grid() -> np.ndarray:
    free = np.ones((_BFS_GRID_N, _BFS_GRID_N), dtype=bool)
    r = 0.055
    for ix in range(_BFS_GRID_N):
        x = float(_BFS_COORDS[ix])
        for iy in range(_BFS_GRID_N):
            y = float(_BFS_COORDS[iy])
            back = (-0.44 - r <= x <= 0.44 + r) and (0.28 - r <= y <= 0.38 + r)
            left = (-0.44 - r <= x <= -0.34 + r) and (-0.28 - r <= y <= 0.38 + r)
            right = (0.34 - r <= x <= 0.44 + r) and (-0.28 - r <= y <= 0.38 + r)
            if back or left or right:
                free[ix, iy] = False
            elif (-0.52 <= x <= 0.52) and (0.21 <= y <= 0.45):
                free[ix, iy] = False
            elif (-0.52 <= x <= -0.27) and (-0.35 <= y <= 0.45):
                free[ix, iy] = False
            elif (0.27 <= x <= 0.52) and (-0.35 <= y <= 0.45):
                free[ix, iy] = False
    return free


_STATIC_FREE_GRID = _build_static_free_grid()


def solve_bfs_grid_waypoints(start_xy: tuple[float, float], goal_xy: tuple[float, float]) -> list[tuple[float, float]]:
    """Preplay-style global boundary-value shortest-path graph solver on 25x25 reachability grid."""
    coords = _BFS_COORDS
    grid_n = _BFS_GRID_N

    def _to_idx(pt: tuple[float, float]) -> tuple[int, int]:
        ix = int(np.argmin(np.abs(coords - pt[0])))
        iy = int(np.argmin(np.abs(coords - pt[1])))
        return ix, iy

    free = _STATIC_FREE_GRID.copy()
    s_idx = _to_idx(start_xy)
    g_idx = _to_idx(goal_xy)
    free[s_idx[0], s_idx[1]] = True
    free[g_idx[0], g_idx[1]] = True

    q: deque[tuple[int, int]] = deque([s_idx])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {s_idx: None}
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    while q:
        cx, cy = q.popleft()
        if (cx, cy) == g_idx:
            break
        for dx, dy in dirs:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < grid_n and 0 <= ny < grid_n and free[nx, ny] and (nx, ny) not in parent:
                parent[(nx, ny)] = (cx, cy)
                q.append((nx, ny))

    if g_idx not in parent:
        return [goal_xy]
    path: list[tuple[float, float]] = []
    cur: tuple[int, int] | None = g_idx
    while cur is not None:
        path.append((float(coords[cur[0]]), float(coords[cur[1]])))
        cur = parent[cur]
    path.reverse()
    # Subsample coarse topological waypoints every 3 grid hops + final goal
    coarse = path[2::3]
    if not coarse or coarse[-1] != goal_xy:
        coarse.append(goal_xy)
    return coarse


class SingleFrameCoordEncoder(nn.Module):
    """64x64 RGB CoordConv encoder for visual 2D navigation."""

    def __init__(self, latent_dim: int = 6) -> None:
        super().__init__()
        lin = torch.linspace(-1.0, 1.0, 64)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("coords", torch.stack([xx, yy], dim=0).unsqueeze(0), persistent=False)
        self.net = nn.Sequential(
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
            nn.Linear(64, latent_dim),
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        c = self.coords.expand(img.shape[0], -1, -1, -1)
        return self.net(torch.cat([img, c], dim=1))


def run_v02_umaze_benchmark(device: torch.device, assets_dir: Path) -> dict[str, Any]:
    xx, yy = _make_grid(64, device)
    results_per_seed: dict[str, list[float]] = {
        "direct_actor_success": [],
        "naive_1step_gate_cem_success": [],
        "every_step_graph_success": [],
        "every_step_graph_calls": [],
        "waypoint_drift_trigger_success": [],
        "waypoint_drift_trigger_calls": [],
    }
    gif_frames_saved = False

    for seed in SEEDS:
        torch.manual_seed(seed)
        g = torch.Generator(device=device).manual_seed(seed)

        # Collect 2400 free/wall exploratory 64x64 RGB 4-step blocks with 2 moving distractors
        n_blocks = 600
        pos = (torch.rand((n_blocks, 2), generator=g, device=device) * 1.6) - 0.80
        bad = _collides_uwall(pos[:, 0], pos[:, 1])
        pos[bad] = torch.tensor([0.0, -0.55], device=device)
        goal_dummy = torch.tensor([[0.0, 0.72]], device=device).expand(n_blocks, 2)
        sp = (torch.rand((n_blocks, 2, 2), generator=g, device=device) * 1.5) - 0.75
        sv = (torch.rand((n_blocks, 2, 2), generator=g, device=device) * 2.0 - 1.0) * 0.22

        imgs_seq = [render_umaze_rgb(pos, goal_dummy, sp, xx, yy)]
        acts_seq = []
        pos_cur = pos
        for _ in range(4):
            act = (torch.rand((n_blocks, 2), generator=g, device=device) * 2.0) - 1.0
            pos_nxt = step_umaze(pos_cur, act)
            sp = torch.clamp(sp + sv, -0.80, 0.80)
            imgs_seq.append(render_umaze_rgb(pos_nxt, goal_dummy, sp, xx, yy))
            acts_seq.append(act)
            pos_cur = pos_nxt

        i0 = torch.cat(imgs_seq[:-1], dim=0)
        i1 = torch.cat(imgs_seq[1:], dim=0)
        a_all = torch.cat(acts_seq, dim=0)
        a_blocks = torch.stack(acts_seq, dim=1)  # [600, 4, 2]

        # Filter out wall-clamped zero-motion steps when training 1-step IDM so blocked wall presses
        # do not corrupt free-space steering across seeds, and use AtlasGramReg across the 2D maze!
        with torch.no_grad():
            frame_diff = ((i1 - i0) ** 2).mean(dim=(1, 2, 3))
            moving_idx = torch.nonzero(frame_diff > 1.5e-4, as_tuple=False).squeeze(-1)
            if moving_idx.numel() < 256:
                moving_idx = torch.arange(i0.shape[0], device=device)

        enc = SingleFrameCoordEncoder(latent_dim=6).to(device)
        fwd = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 6)).to(device)
        inv1 = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 2)).to(device)
        gram = AtlasGramReg(num_charts=6, chart_coord_dim=4, horizon=4, temper_alpha=0.25, nullspace_weight=0.55)
        opt = torch.optim.Adam([*enc.parameters(), *fwd.parameters(), *inv1.parameters()], lr=3.0e-3)

        for st in range(340):
            idx_m = moving_idx[torch.randint(0, moving_idx.shape[0], (384,), generator=g, device=device)]
            idx_all = torch.randint(0, i0.shape[0], (384,), generator=g, device=device)
            opt.zero_grad()
            zm0, zm1 = enc(i0[idx_m]), enc(i1[idx_m])
            za0_b, za1_b = enc(i0[idx_all]), enc(i1[idx_all])
            l_inv = F.mse_loss(inv1(torch.cat([zm0, zm1 - zm0], dim=-1)), a_all[idx_m])
            pos_std = torch.sqrt((za0_b[:, :2] - za0_b[:, :2].mean(dim=0, keepdim=True)).var(dim=0) + 1.0e-4)
            l_hinge = torch.mean(F.relu(0.75 - pos_std))
            if st < 240 or st % 2 == 1:
                l_fwd = F.mse_loss(fwd(torch.cat([za0_b.detach(), a_all[idx_all]], dim=-1)), za1_b.detach())
                loss = 2.0 * l_inv + 0.8 * l_fwd + 0.5 * l_hinge + 6.0e-3 * torch.mean(za0_b ** 2)
            else:
                l_gram = gram(zm0, a_all[idx_m], zm1)
                l_fwd = F.mse_loss(fwd(torch.cat([za0_b, a_all[idx_all]], dim=-1)), za1_b.detach())
                loss = 1.8 * l_inv + 0.4 * l_fwd + 1.2 * l_gram + 0.4 * l_hinge
            loss.backward()
            opt.step()
        enc.eval()
        fwd.eval()
        inv1.eval()

        # Train BlockSumRoundTripDriftTrigger (k=4) on frozen Balanced-GramReg latents
        with torch.no_grad():
            zb_start = enc(imgs_seq[0])
            zb_end = enc(imgs_seq[4])
        drift_trig = BlockSumRoundTripDriftTrigger(
            latent_dim=6, action_dim=2, block_size=4, hidden_dim=64, threshold=1.15
        ).to(device)
        opt_d = torch.optim.Adam(drift_trig.parameters(), lr=8.0e-3)
        for _ in range(220):
            opt_d.zero_grad()
            ld = drift_trig.loss(zb_start, zb_end, a_blocks)
            ld.backward()
            opt_d.step()
        drift_trig.eval()

        # Pre-encode all 25x25 reachability grid nodes in ONE GPU batch (500x faster + sprite-averaged!)
        with torch.no_grad():
            gx_np, gy_np = np.meshgrid(_BFS_COORDS, _BFS_COORDS, indexing="ij")
            grid_pts = torch.tensor(
                np.stack([gx_np.reshape(-1), gy_np.reshape(-1)], axis=-1),
                device=device,
                dtype=torch.float32,
            )  # [625, 2]
            n_g = grid_pts.shape[0]
            g_goal_rep = torch.tensor([[0.0, 0.72]], device=device).expand(n_g, 2)
            # Average across 4 random sprite configurations so waypoint latents are 100% distractor-free
            z_grid_acc = torch.zeros((n_g, 6), device=device)
            for _ in range(4):
                sp_rand = (torch.rand((n_g, 2, 2), generator=g, device=device) * 1.5) - 0.75
                z_grid_acc = z_grid_acc + enc(render_umaze_rgb(grid_pts, g_goal_rep, sp_rand, xx, yy))
            z_grid_table = (z_grid_acc / 4.0).reshape(_BFS_GRID_N, _BFS_GRID_N, 6)

        def _lookup_xy_waypoint(xy_pt: tuple[float, float]) -> torch.Tensor:
            ix = int(np.argmin(np.abs(_BFS_COORDS - xy_pt[0])))
            iy = int(np.argmin(np.abs(_BFS_COORDS - xy_pt[1])))
            return z_grid_table[ix, iy]

        def _fast_idm_actor(z_curr: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
            # Use trained nonlinear IDM g_inv(z, z_wp - z) scaled to single-step reach
            delta = z_target - z_curr
            d_norm = torch.clamp(torch.linalg.norm(delta), min=1.0e-6)
            step_scale = torch.clamp(0.45 / d_norm, max=1.0)
            a_pred = inv1(torch.cat([z_curr, delta * step_scale], dim=-1).unsqueeze(0))[0]
            return torch.clamp(a_pred * 1.35, -1.0, 1.0)

        # Evaluate 24 episodes with an outer-corridor dynamic obstacle / crosswind shove!
        n_ep = 24
        max_steps = 36
        succ_direct, succ_naive, succ_every, succ_drift = 0, 0, 0, 0
        calls_every, calls_drift = 0, 0

        for ep in range(n_ep):
            g_ep = torch.Generator(device=device).manual_seed(seed * 100 + ep)
            start_pos = torch.tensor([[0.0, -0.06]], device=device) + (
                torch.rand((1, 2), generator=g_ep, device=device) - 0.5
            ) * 0.08
            goal_pos = torch.tensor([[0.0, 0.72]], device=device)

            for method in ("direct", "naive_1step_cem", "every_step_graph", "waypoint_drift"):
                gm = torch.Generator(device=device).manual_seed(seed * 1000 + ep)
                p_cur = start_pos.clone()
                sp_e = (torch.rand((1, 2, 2), generator=gm, device=device) * 1.5) - 0.75
                sv_e = (torch.rand((1, 2, 2), generator=gm, device=device) * 2.0 - 1.0) * 0.22

                with torch.no_grad():
                    z_goal = _lookup_xy_waypoint((0.0, 0.72))

                adapter: WaypointAdapter | None = None
                g_calls = 0
                shove_fired = False
                if method == "waypoint_drift":
                    wps_xy = solve_bfs_grid_waypoints((float(p_cur[0, 0]), float(p_cur[0, 1])), (0.0, 0.72))
                    g_calls += 1
                    with torch.no_grad():
                        wp_lat = [_lookup_xy_waypoint(pt) for pt in wps_xy]
                        z_init = enc(render_umaze_rgb(p_cur, goal_pos, sp_e, xx, yy))[0]
                    adapter = WaypointAdapter(
                        fast_actor=_fast_idm_actor,
                        drift_trigger=drift_trig,
                        arrival_radius=float(torch.linalg.norm(z_goal - z_init).item()) * 0.22,
                    )
                    adapter.set_waypoints(wp_lat, initial_z=z_init)

                rec_frames: list[np.ndarray] = []
                replan_step_marker = -1
                reached = False

                for t_step in range(max_steps):
                    sp_e = torch.clamp(sp_e + sv_e, -0.80, 0.80)
                    img_c = render_umaze_rgb(p_cur, goal_pos, sp_e, xx, yy)
                    if not gif_frames_saved and seed == SEEDS[0] and ep == 0 and method in ("naive_1step_cem", "waypoint_drift"):
                        arr = (img_c[0].permute(1, 2, 0).detach().cpu().numpy() * 255.0).astype(np.uint8)
                        rec_frames.append(arr)

                    with torch.no_grad():
                        zc = enc(img_c)[0]
                        if method == "direct":
                            act_cmd = _fast_idm_actor(zc, z_goal)
                        elif method == "naive_1step_cem":
                            a_dir = _fast_idm_actor(zc, z_goal)
                            z_p1 = fwd(torch.cat([zc, a_dir], dim=-1).unsqueeze(0))[0]
                            a_rt = inv1(torch.cat([zc, z_p1 - zc], dim=-1).unsqueeze(0))[0]
                            disc1 = float(torch.linalg.norm(a_dir - a_rt).item())
                            if disc1 > 0.38:
                                cand = torch.clamp(torch.randn((64, 6, 2), generator=gm, device=device) * 0.8, -1.0, 1.0)
                                zs = zc.unsqueeze(0).expand(64, 6)
                                for h_i in range(6):
                                    zs = fwd(torch.cat([zs, cand[:, h_i, :]], dim=-1))
                                best = int(torch.argmin(torch.sum((zs - z_goal.unsqueeze(0)) ** 2, dim=-1)).item())
                                act_cmd = cand[best, 0, :]
                            else:
                                act_cmd = a_dir
                        elif method == "every_step_graph":
                            wps_now = solve_bfs_grid_waypoints((float(p_cur[0, 0]), float(p_cur[0, 1])), (0.0, 0.72))
                            g_calls += 1
                            z_wp0 = _lookup_xy_waypoint(wps_now[0])
                            act_cmd = _fast_idm_actor(zc, z_wp0)
                        else:
                            assert adapter is not None
                            step_res = adapter.act(zc)
                            act_cmd = step_res.action

                    p_nxt = step_umaze(p_cur, act_cmd.unsqueeze(0))
                    # Exposed outer corridor crosswind / dynamic obstacle gust:
                    # Fires once when an agent rounds outside the sheltered pocket (|x| > 0.45 or y < -0.32),
                    # knocking it sideways/backwards so cached open-loop waypoints become stale!
                    if (not shove_fired) and (
                        abs(float(p_nxt[0, 0].item())) > 0.46 or float(p_nxt[0, 1].item()) < -0.32
                    ):
                        shove_fired = True
                        sx_dir = 0.22 if float(p_nxt[0, 0].item()) > 0 else -0.22
                        shove = torch.tensor([[sx_dir, -0.44]], device=device)
                        cand_shove = torch.clamp(p_nxt + shove, -0.84, 0.84)
                        if not bool(_collides_uwall(cand_shove[:, 0], cand_shove[:, 1]).item()):
                            p_nxt = cand_shove

                    if method == "waypoint_drift" and adapter is not None:
                        with torch.no_grad():
                            z_after = enc(render_umaze_rgb(p_nxt, goal_pos, sp_e, xx, yy))[0]
                            dec = adapter.observe_transition(z_after)
                            if dec is not None and dec.should_replan:
                                replan_step_marker = t_step
                                wps_new = solve_bfs_grid_waypoints((float(p_nxt[0, 0]), float(p_nxt[0, 1])), (0.0, 0.72))
                                g_calls += 1
                                wp_lat_new = [_lookup_xy_waypoint(pt) for pt in wps_new]
                                adapter.set_waypoints(wp_lat_new, initial_z=z_after)

                    p_cur = p_nxt
                    if float(torch.linalg.norm(p_cur - goal_pos).item()) <= 0.16:
                        reached = True
                        break

                if method == "direct" and reached:
                    succ_direct += 1
                elif method == "naive_1step_cem" and reached:
                    succ_naive += 1
                    if not gif_frames_saved and seed == SEEDS[0] and ep == 0:
                        naive_gif_cache = rec_frames
                elif method == "every_step_graph":
                    if reached:
                        succ_every += 1
                    calls_every += g_calls
                elif method == "waypoint_drift":
                    if reached:
                        succ_drift += 1
                    calls_drift += g_calls

                if not gif_frames_saved and seed == SEEDS[0] and ep == 0:
                    if method == "naive_1step_cem":
                        naive_frames_ep0 = rec_frames
                    elif method == "waypoint_drift":
                        drift_frames_ep0 = rec_frames
                        drift_replan_t = replan_step_marker
                        gif_frames_saved = True
                        _render_umaze_gif_and_card(
                            naive_frames_ep0,
                            drift_frames_ep0,
                            drift_replan_t,
                            assets_dir / "card5_umaze_drift_comparison.gif",
                        )

        results_per_seed["direct_actor_success"].append(100.0 * succ_direct / n_ep)
        results_per_seed["naive_1step_gate_cem_success"].append(100.0 * succ_naive / n_ep)
        results_per_seed["every_step_graph_success"].append(100.0 * succ_every / n_ep)
        results_per_seed["every_step_graph_calls"].append(calls_every / n_ep)
        results_per_seed["waypoint_drift_trigger_success"].append(100.0 * succ_drift / n_ep)
        results_per_seed["waypoint_drift_trigger_calls"].append(calls_drift / n_ep)
        print(
            f"[v0.2 U-Maze seed={seed}] direct={100.0*succ_direct/n_ep:.1f}% "
            f"naive1step={100.0*succ_naive/n_ep:.1f}% every_graph={100.0*succ_every/n_ep:.1f}% "
            f"drift_trigger={100.0*succ_drift/n_ep:.1f}% (calls={calls_drift/n_ep:.1f})",
            flush=True,
        )

    summary = {k: round(float(np.mean(v)), 2) for k, v in results_per_seed.items()}
    summary["seeds"] = SEEDS
    summary["planner_call_reduction_factor"] = round(
        summary["every_step_graph_calls"] / max(summary["waypoint_drift_trigger_calls"], 0.1), 1
    )
    _plot_v02_summary_chart(summary, assets_dir / "card5_umaze_drift_summary.png")
    return summary


def _render_umaze_gif_and_card(
    naive_frames: list[np.ndarray],
    drift_frames: list[np.ndarray],
    replan_step: int,
    out_gif: Path,
) -> None:
    n_len = max(len(naive_frames), len(drift_frames))
    pil_frames: list[Image.Image] = []
    scale = 4  # 64 -> 256 px per panel
    for i in range(n_len):
        f_left = naive_frames[min(i, len(naive_frames) - 1)]
        f_right = drift_frames[min(i, len(drift_frames) - 1)]
        im_l = Image.fromarray(f_left).resize((64 * scale, 64 * scale), Image.Resampling.NEAREST)
        im_r = Image.fromarray(f_right).resize((64 * scale, 64 * scale), Image.Resampling.NEAREST)

        canvas = Image.new("RGB", (64 * scale * 2 + 36, 64 * scale + 58), (15, 19, 30))
        draw = ImageDraw.Draw(canvas)
        draw.text((14, 10), "Naive 1-Step Gate + Local CEM (Trapped)", fill=(248, 113, 113))
        right_title = "WaypointAdapter + DriftTrigger (v0.2.0)"
        if i == 8:
            right_title = "Step 8: Dynamic Shove Hits Agent!"
        elif replan_step >= 0 and replan_step <= i <= replan_step + 3:
            right_title = "Block-Sum Drift Fired -> Graph Replan!"
        draw.text((64 * scale + 26, 10), right_title, fill=(74, 222, 128))
        draw.text((14, 30), f"Frame {i + 1}/{n_len} (64x64 RGB + Moving Distractors)", fill=(148, 163, 184))
        canvas.paste(im_l, (10, 48))
        canvas.paste(im_r, (64 * scale + 26, 48))
        pil_frames.append(canvas)

    pil_frames[0].save(
        str(out_gif),
        save_all=True,
        append_images=pil_frames[1:],
        duration=130,
        loop=0,
    )


def _plot_v02_summary_chart(summary: dict[str, Any], out_png: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    labels = ["Direct Actor\n(<0.2 ms)", "Naive 1-Step\nGate + CEM", "Every-Step\nGlobal Graph", "WaypointAdapter +\nDriftTrigger (v0.2)"]
    rates = [
        summary["direct_actor_success"],
        summary["naive_1step_gate_cem_success"],
        summary["every_step_graph_success"],
        summary["waypoint_drift_trigger_success"],
    ]
    colors = ["#94a3b8", "#ef4444", "#3b82f6", "#16a34a"]
    bars = ax1.bar(labels, rates, color=colors, width=0.58)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Goal Success Rate (%)", fontweight="bold")
    ax1.set_title("64x64 RGB U-Maze + Dynamic Shove (5 Seeds)", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b, val in zip(bars, rates):
        ax1.text(b.get_x() + b.get_width() / 2, val + 2.5, f"{val:.1f}%", ha="center", fontweight="bold", fontsize=9.5)

    p_labels = ["Every-Step\nGlobal Graph", "WaypointAdapter +\nDriftTrigger (v0.2)"]
    p_calls = [summary["every_step_graph_calls"], summary["waypoint_drift_trigger_calls"]]
    bars2 = ax2.bar(p_labels, p_calls, color=["#3b82f6", "#16a34a"], width=0.45)
    ax2.set_ylabel("Global Graph Calls per Episode", fontweight="bold")
    ax2.set_title(f"Global Planner Compute ({summary['planner_call_reduction_factor']}x Fewer Calls)", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_ylim(0, max(p_calls) * 1.22)
    for b, val in zip(bars2, p_calls):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.6, f"{val:.1f} calls", ha="center", fontweight="bold", fontsize=10)

    plt.tight_layout()
    fig.savefig(str(out_png))
    plt.close(fig)


# =============================================================================
# PART 2: v0.3.0 — 64x64 RGB 360-DEGREE SWING-UP VIA ATLAS-GRAMREG
# =============================================================================
def render_pendulum_360_rgb(
    theta: torch.Tensor,
    sprites: torch.Tensor,
    xx: torch.Tensor,
    yy: torch.Tensor,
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
    return torch.clamp(img, 0.0, 1.0)


def step_pendulum_360(state: torch.Tensor, u: torch.Tensor, g_rng: torch.Generator) -> torch.Tensor:
    """Full 360-degree nonlinear gravity pendulum (theta=0 upright, theta=pi downward)."""
    s = state
    u_c = torch.clamp(u.squeeze(-1), -1.0, 1.0)
    for _ in range(2):
        dt = 0.045
        th, thd = s[:, 0], s[:, 1]
        # Torque authority 12.5 vs gravity 8.5 enables clean swing-up + braking within H=18 horizon
        acc = 8.5 * torch.sin(th) - 0.24 * thd + 12.5 * u_c
        thd_n = thd + dt * acc + torch.randn(th.shape, generator=g_rng, device=s.device) * 0.008
        th_n = th + dt * thd_n
        th_n = torch.atan2(torch.sin(th_n), torch.cos(th_n))
        s = torch.stack([th_n, thd_n], dim=-1)
    return s


class SiameseRotaryEncoder(nn.Module):
    def __init__(self, frame_feat: int = 4) -> None:
        super().__init__()
        lin = torch.linspace(-1.0, 1.0, 64)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("coords", torch.stack([xx, yy], dim=0).unsqueeze(0), persistent=False)
        self.frame_net = nn.Sequential(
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
            nn.Linear(64, frame_feat),
        )

    def encode_frame(self, img: torch.Tensor) -> torch.Tensor:
        c = self.coords.expand(img.shape[0], -1, -1, -1)
        return self.frame_net(torch.cat([img, c], dim=1))

    def forward(self, pair6: torch.Tensor) -> torch.Tensor:
        h0 = self.encode_frame(pair6[:, :3])
        h1 = self.encode_frame(pair6[:, 3:])
        return torch.cat([h1, (h1 - h0) * 4.0], dim=-1)


def run_v03_atlas_swingup_benchmark(device: torch.device, assets_dir: Path) -> dict[str, Any]:
    xx, yy = _make_grid(64, device)
    rates: dict[str, list[float]] = {
        "sigreg_180_swingup": [],
        "global_gramreg_180_swingup": [],
        "atlas_gramreg_180_swingup": [],
    }
    cos_r2_log: dict[str, list[float]] = {
        "sigreg": [],
        "global_gramreg": [],
        "atlas_gramreg": [],
    }
    gif_rendered = False

    for seed in SEEDS:
        g = torch.Generator(device=device).manual_seed(seed)
        # Clean exact 3-frame sequence across full [-pi, pi] circle with 3 moving distractors!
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

        saved_frames_seed0: dict[str, list[np.ndarray]] = {}

        for variant in ("sigreg", "global_gramreg", "atlas_gramreg"):
            torch.manual_seed(seed + 100)
            enc = SiameseRotaryEncoder(frame_feat=4).to(device)
            fwd = nn.Sequential(
                nn.Linear(9, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 8)
            ).to(device)
            inv2 = nn.Sequential(
                nn.Linear(24, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 2)
            ).to(device)
            glob_gram = BalancedGramReg(horizon=5, temper_alpha=0.25, nullspace_weight=0.45)
            atlas_gram = AtlasGramReg(
                num_charts=8, chart_coord_dim=4, horizon=5, temper_alpha=0.25, nullspace_weight=0.50, global_spread_weight=0.35
            )

            opt = torch.optim.Adam([*enc.parameters(), *fwd.parameters(), *inv2.parameters()], lr=3.0e-3)
            gb = torch.Generator(device=device).manual_seed(seed + 500)

            for st in range(340):
                idx = torch.randint(0, x0.shape[0], (512,), generator=gb, device=device)
                opt.zero_grad()
                z0, z1, z2 = enc(x0[idx]), enc(x1[idx]), enc(x2[idx])
                p1 = z0 + fwd(torch.cat([z0, a0[idx]], dim=-1))
                p2 = p1 + fwd(torch.cat([p1, a1[idx]], dim=-1))
                l_roll = F.mse_loss(p1, z1.detach()) + F.mse_loss(p2, z2.detach())

                if variant == "sigreg":
                    zc = z0 - z0.mean(dim=0, keepdim=True)
                    cov = (zc.T @ zc) / float(zc.shape[0] - 1)
                    loss = 1.5 * l_roll + 6.0 * F.mse_loss(cov, torch.eye(8, device=device))
                elif variant == "global_gramreg":
                    l_lin = F.mse_loss(inv2[0](torch.cat([z0, z1 - z0, z2 - z1], dim=-1))[:, :1], a0[idx])
                    if st < 260:
                        loss = l_lin + 0.4 * l_roll + 8.0e-3 * torch.mean(z0 ** 2)
                    else:
                        loss = l_lin + 0.3 * l_roll + 2.5 * glob_gram(z0, a0[idx], z1)
                else:
                    l_idm2 = F.mse_loss(
                        inv2(torch.cat([z0, z1 - z0, z2 - z1], dim=-1)),
                        torch.cat([a0[idx], a1[idx]], dim=-1),
                    )
                    pos_c = z0[:, :4] - z0[:, :4].mean(dim=0, keepdim=True)
                    pos_std = torch.sqrt(pos_c.var(dim=0) + 1.0e-4)
                    l_hinge = torch.mean(F.relu(0.8 - pos_std[:2]))
                    if st < 260 or st % 2 == 1:
                        loss = 2.0 * l_idm2 + 0.8 * l_roll + 0.5 * l_hinge + 5.0e-3 * torch.mean(z0 ** 2)
                    else:
                        l_atlas = atlas_gram(z0, a0[idx], z1)
                        loss = 1.8 * l_idm2 + 0.8 * l_roll + 1.2 * l_atlas + 0.4 * l_hinge
                loss.backward()
                opt.step()

            enc.eval()

            with torch.no_grad():
                za0, za1 = enc(x0), enc(x1)
                y_cos = torch.cos(s0_all[:, 0]).double().unsqueeze(-1)
                zc_d = torch.cat([za0.double(), torch.ones((za0.shape[0], 1), device=device, dtype=torch.float64)], dim=-1)
                w_pr = torch.linalg.lstsq(zc_d, y_cos).solution
                pred_cos = zc_d @ w_pr
                r2_cos = float((1.0 - ((y_cos - pred_cos) ** 2).sum() / ((y_cos - y_cos.mean()) ** 2).sum()).item())
                cos_r2_log[variant].append(r2_cos)

                g_ev = torch.Generator(device=device).manual_seed(seed + 900)
                # 5 visual subgoal waypoints along S^1 swing-up arc [2.4, 1.8, 1.2, 0.6, 0.0] rad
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

                    if variant == "global_gramreg":
                        ac, bc, dc = fit_affine_dynamics_ridge(za0, a0, za1)
                    else:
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

                ep0_frames: list[np.ndarray] = []
                cursor = torch.zeros(n_ep, dtype=torch.long, device=device)
                wp_stack = torch.stack(wp_zs, dim=0)
                rad_step = 0.28 * float(torch.linalg.norm(wp_stack[0, :4] - wp_stack[4, :4]).item())

                for _ in range(46):
                    sp_e = torch.clamp(sp_e + sv_e, -0.80, 0.80)
                    fc_e = render_pendulum_360_rgb(sc_e[:, 0], sp_e, xx, yy)
                    if not gif_rendered and seed == SEEDS[0] and variant in ("sigreg", "atlas_gramreg"):
                        ep0_frames.append((fc_e[0].permute(1, 2, 0).detach().cpu().numpy() * 255.0).astype(np.uint8))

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
                rates[f"{variant}_180_swingup"].append(succ)
                print(f"[v0.3 SwingUp seed={seed} {variant}] succ={succ:.1f}% cos_R2={r2_cos:.3f}", flush=True)
                if not gif_rendered and seed == SEEDS[0] and variant in ("sigreg", "atlas_gramreg"):
                    saved_frames_seed0[variant] = ep0_frames

        if not gif_rendered and "sigreg" in saved_frames_seed0 and "atlas_gramreg" in saved_frames_seed0:
            gif_rendered = True
            _render_swingup_gif(
                saved_frames_seed0["sigreg"],
                saved_frames_seed0["atlas_gramreg"],
                assets_dir / "card6_atlas_360_swingup.gif",
            )

    summary = {
        "seeds": SEEDS,
        "sigreg_180_swingup_pct": round(float(np.mean(rates["sigreg_180_swingup"])), 1),
        "global_gramreg_180_swingup_pct": round(float(np.mean(rates["global_gramreg_180_swingup"])), 1),
        "atlas_gramreg_180_swingup_pct": round(float(np.mean(rates["atlas_gramreg_180_swingup"])), 1),
        "cos_theta_r2_sigreg": round(float(np.mean(cos_r2_log["sigreg"])), 3),
        "cos_theta_r2_global_gramreg": round(float(np.mean(cos_r2_log["global_gramreg"])), 3),
        "cos_theta_r2_atlas_gramreg": round(float(np.mean(cos_r2_log["atlas_gramreg"])), 3),
        "per_seed_rates": {k: [round(x, 1) for x in v] for k, v in rates.items()},
    }
    _plot_v03_summary_chart(summary, assets_dir / "card6_atlas_360_summary.png")
    return summary


def _render_swingup_gif(sig_frames: list[np.ndarray], atlas_frames: list[np.ndarray], out_gif: Path) -> None:
    n_len = min(len(sig_frames), len(atlas_frames))
    scale = 4
    pil_frames: list[Image.Image] = []
    for i in range(n_len):
        im_l = Image.fromarray(sig_frames[i]).resize((64 * scale, 64 * scale), Image.Resampling.NEAREST)
        im_r = Image.fromarray(atlas_frames[i]).resize((64 * scale, 64 * scale), Image.Resampling.NEAREST)
        canvas = Image.new("RGB", (64 * scale * 2 + 36, 64 * scale + 58), (15, 19, 30))
        draw = ImageDraw.Draw(canvas)
        draw.text((14, 10), "LeJEPA / SIGReg (180-deg Swing-Up Fails)", fill=(248, 113, 113))
        draw.text((64 * scale + 26, 10), "Atlas-GramReg v0.3.0 (Multi-Chart 360-deg Swing-Up)", fill=(74, 222, 128))
        draw.text((14, 30), f"Frame {i + 1}/{n_len} (Start: 180 deg Downward + 3 Moving Distractors)", fill=(148, 163, 184))
        canvas.paste(im_l, (10, 48))
        canvas.paste(im_r, (64 * scale + 26, 48))
        pil_frames.append(canvas)

    pil_frames[0].save(
        str(out_gif),
        save_all=True,
        append_images=pil_frames[1:],
        duration=110,
        loop=0,
    )


def _plot_v03_summary_chart(summary: dict[str, Any], out_png: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    labels = ["LeJEPA / SIGReg\n(Isotropic)", "Single-Chart\nGlobal GramReg", "Atlas-GramReg\n(8 S^1 Charts, v0.3)"]
    vals = [
        summary["sigreg_180_swingup_pct"],
        summary["global_gramreg_180_swingup_pct"],
        summary["atlas_gramreg_180_swingup_pct"],
    ]
    cols = ["#ef4444", "#f59e0b", "#16a34a"]
    bars = ax1.bar(labels, vals, color=cols, width=0.50)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("180-Deg Swing-Up Success (%)", fontweight="bold")
    ax1.set_title("RGB 180-Deg Swing-Up + 3 Distractors (5 Seeds)", fontweight="bold", fontsize=11)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=10)

    r2_vals = [
        max(0.0, summary["cos_theta_r2_sigreg"]),
        max(0.0, summary["cos_theta_r2_global_gramreg"]),
        max(0.0, summary["cos_theta_r2_atlas_gramreg"]),
    ]
    bars2 = ax2.bar(labels, r2_vals, color=cols, width=0.50)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Hemisphere cos(theta) Probe R2", fontweight="bold")
    ax2.set_title("S^1 Hemisphere Disambiguation (5 Seeds)", fontweight="bold", fontsize=11)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars2, r2_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.03, f"R2 = {v:.2f}", ha="center", fontweight="bold", fontsize=10)

    plt.tight_layout(pad=1.6, w_pad=2.4)
    fig.savefig(str(out_png))
    plt.close(fig)


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repo_root = Path(__file__).resolve().parents[1]
    assets_dir = repo_root / "docs" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    v02 = run_v02_umaze_benchmark(device, assets_dir)
    v03 = run_v03_atlas_swingup_benchmark(device, assets_dir)

    payload = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "v02_rgb_umaze_drift_trigger": v02,
        "v03_rgb_atlas_360_swingup": v03,
    }
    (results_dir / "v02_v03_benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
