"""Interactive Gradio / Hugging Face Space application for `jepa-gramreg` (v0.8.0+).

Allows researchers and practitioners to:
  1. Render live video-distracted 3D MuJoCo (`dm_control`, when installed locally) or 2D rigid-body
     `PushT` frames with >85% uncontrollable background clutter and run pretrained Meta `DINOv2-S/14`
     (`vit_small_patch14_dinov2.lvd142m`, `Apache-2.0`) keypoint spotlight + sub-patch readout.
  2. Run live PyTorch `v0.8.0` `infer_controllable_subspace` (`subspace_dim=None`),
     `GramianSubspaceFlowPredictor` (multimodal contact bifurcation), and `GramianCuriosityExplorer`
     (Noisy-TV-immune autonomous exploration) on CPU or GPU in ~1 second.
  3. Browse reproducible 5-seed (`11, 23, 37, 53, 71`) RTX 3090 benchmark JSONs across releases.

Run locally:
    python app/gradio_space_app.py
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_gramreg import (
    ContactTransitiveGramReg,
    DINOv2ControlAdapter,
    GramianCuriosityExplorer,
    GramianSubspaceFlowPredictor,
    KalmanMinimalGramReg,
    SupplyCoupledBalancedGramReg,
    compute_gramian_spectrum_fast,
    estimate_linear_dynamics_ridge,
    infer_contact_transitive_subspace,
    infer_controllable_subspace,
    infer_kalman_task_subspace,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
RESULTS_V05_PATH = RESULTS_DIR / "v05_dinov2_benchmark_results.json"
DEFAULT_RES = 140  # 10x10 DINOv2-S/14 patch grid

RESULT_VISUAL_MAP: dict[str, tuple[str, str, str]] = {
    "v11_contact_transitive_results.json": (
        "card14_v11_contact_transitive_9way.png",
        "card14_v11_random_play_pusht.gif",
        "v1.1.0 9-Way Random-Play Multi-Object Discovery & Cast-Shadow Immunity (SMWM vs CTC-JEPA)",
    ),
    "v10_kalman_benchmark_results.json": (
        "card13_v10_kalman_minimal_realization.png",
        "card13_v10_closedloop_pusht.gif",
        "v1.0.1 Closed-Loop DINOv2 LeRobot PushT (LeWM AvgPool+SIGReg vs Kalman W_H + O_H)",
    ),
    "v09_lerobot_benchmark_results.json": (
        "card12_v09_lerobot_benchmarks.png",
        "card12_lerobot_aloha_pusht_spotlight.gif",
        "v0.9.0 Real Hugging Face LeRobot Datasets (lerobot/pusht_image & 14-DoF Bimanual ALOHA)",
    ),
    "v07_gramian_curiosity_results.json": (
        "card11_v07_gramian_curiosity.png",
        "card11_gramian_curiosity_exploration.gif",
        "v0.7.0 Autonomous Online Exploration Escaping the Broadcast Noisy-TV Trap",
    ),
    "v06_subspace_flow_results.json": (
        "card10_v06_subspace_flow.png",
        "card10_pusht_bifurcation_flow.gif",
        "v0.6.0 Procrustes-Anchored Subspace Flow Resolving Symmetric Dual-Dock PushT",
    ),
    "v05_dinov2_benchmark_results.json": (
        "card8_v05_community_benchmarks.png",
        "card8_dmcontrol_dinov2_comparison.gif",
        "v0.5.0 Pretrained Meta DINOv2-S/14 on Video-Distracted 3D MuJoCo dm_control",
    ),
    "v04_benchmark_results.json": (
        "card7_v04_chen_escape_and_5seed_atlas.png",
        "card6_atlas_360_swingup.gif",
        "v0.4.0 100.0% 5/5-Seed 180-Degree RGB Swing-Up & Persistent-Background Escape",
    ),
    "v02_v03_benchmark_results.json": (
        "card5_umaze_drift_summary.png",
        "card5_umaze_drift_comparison.gif",
        "v0.2.0 / v0.3.0 U-Maze Topological Waypoints & Block-Sum Crosswind Drift Recovery",
    ),
    "paper2_gate_results.json": (
        "card2_architecture_diagram.png",
        "card1_pixel_rollout_comparison.gif",
        "v0.1.0 Foundation: Closed-Loop 64x64 RGB CartPole Under Moving Distractors",
    ),
}


def _has_dm_control() -> bool:
    try:
        import dm_control.suite  # noqa: F401

        return True
    except Exception:
        return False


def make_distractor_background(scene_id: int, phase: float, res: int = DEFAULT_RES) -> np.ndarray:
    """Generate a high-contrast multi-frequency panning video background + 2 moving spotlight blobs."""
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, res, dtype=np.float32),
        np.linspace(-1.0, 1.0, res, dtype=np.float32),
        indexing="ij",
    )
    fx = 3.2 + (scene_id % 5) * 1.1
    fy = 2.8 + ((scene_id // 5) % 5) * 1.2
    c1 = ((scene_id * 37) % 100) / 100.0 * 6.2831853
    c2 = ((scene_id * 73) % 100) / 100.0 * 6.2831853

    r = 0.48 + 0.38 * np.sin(fx * xx + 0.9 * phase + c1) * np.cos(fy * yy - 0.7 * phase)
    g = 0.48 + 0.38 * np.sin(fy * yy + 1.1 * phase + c2)
    b = 0.48 + 0.38 * np.cos(0.8 * (fx * xx - fy * yy) - 0.8 * phase + c1)

    for k in range(2):
        bx = 0.68 * math.sin((2.7 + k * 1.3) * phase + c1 + k * 2.1)
        by = 0.68 * math.cos((2.1 + k * 1.5) * phase + c2 + k * 1.4)
        blob = np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / 0.032)
        col = (0.96, 0.22, 0.82) if k == 0 else (0.18, 0.92, 0.88)
        r = np.clip(r * (1.0 - 0.85 * blob) + col[0] * blob, 0.0, 1.0)
        g = np.clip(g * (1.0 - 0.85 * blob) + col[1] * blob, 0.0, 1.0)
        b = np.clip(b * (1.0 - 0.85 * blob) + col[2] * blob, 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def render_environment_frame(
    env_name: str,
    scene_id: int = 7,
    phase: float = 1.2,
    tilt_or_angle: float = 0.12,
    res: int = DEFAULT_RES,
) -> tuple[np.ndarray, float]:
    """Render a single distracted RGB frame and return `(rgb_u8 [H, W, 3], bg_pixel_fraction_pct)`."""
    bg = make_distractor_background(scene_id=int(scene_id), phase=float(phase), res=res)
    if env_name in ("dm_control: cartpole-balance", "dm_control: reacher-easy") and _has_dm_control():
        try:
            from dm_control import suite

            if "cartpole" in env_name:
                env = suite.load("cartpole", "balance", task_kwargs={"random": 11})
                env.reset()
                with env.physics.reset_context():
                    env.physics.data.qpos[0] = 0.05
                    env.physics.data.qpos[1] = float(tilt_or_angle)
                cam_id = 1
            else:
                env = suite.load("reacher", "easy", task_kwargs={"random": 11})
                env.reset()
                with env.physics.reset_context():
                    env.physics.data.qpos[0] = float(tilt_or_angle)
                    env.physics.data.qpos[1] = 0.65
                cam_id = 0
            rgb = env.physics.render(height=res, width=res, camera_id=cam_id)
            seg = env.physics.render(height=res, width=res, camera_id=cam_id, segmentation=True)[:, :, 0]
            mask_bg = seg <= 0
            bg_pct = float(mask_bg.mean()) * 100.0
            return np.where(mask_bg[:, :, None], bg, rgb), bg_pct
        except Exception:
            pass

    from PIL import Image, ImageDraw

    canvas = Image.fromarray(bg.copy(), mode="RGB")
    draw = ImageDraw.Draw(canvas)
    s = res / 140.0
    ang = float(tilt_or_angle)

    if "cartpole" in env_name:
        cx, cy = res * 0.50, res * 0.68
        draw.line((12 * s, cy, res - 12 * s, cy), fill=(226, 232, 240), width=max(1, int(2 * s)))
        draw.rectangle((cx - 16 * s, cy - 8 * s, cx + 16 * s, cy + 8 * s), fill=(30, 41, 59), outline=(255, 255, 255))
        tip_x = cx + 56 * s * math.sin(ang)
        tip_y = cy - 56 * s * math.cos(ang)
        draw.line((cx, cy, tip_x, tip_y), fill=(245, 158, 11), width=max(2, int(5 * s)))
        draw.ellipse((tip_x - 5 * s, tip_y - 5 * s, tip_x + 5 * s, tip_y + 5 * s), fill=(239, 68, 68), outline=(255, 255, 255))
    elif "reacher" in env_name:
        ox, oy = res * 0.50, res * 0.50
        jx = ox + 32 * s * math.cos(ang)
        jy = oy + 32 * s * math.sin(ang)
        fx = jx + 26 * s * math.cos(ang + 0.65)
        fy = jy + 26 * s * math.sin(ang + 0.65)
        draw.line((ox, oy, jx, jy), fill=(56, 189, 248), width=max(2, int(5 * s)))
        draw.line((jx, jy, fx, fy), fill=(14, 165, 233), width=max(2, int(4 * s)))
        draw.ellipse((fx - 6 * s, fy - 6 * s, fx + 6 * s, fy + 6 * s), fill=(34, 197, 94), outline=(255, 255, 255))
    else:
        cx, cy = res * 0.52, res * 0.50
        ca, sa = math.cos(ang), math.sin(ang)

        def _rot_pts(pts: list[tuple[float, float]], ox: float, oy: float, c: float, sn: float) -> list[tuple[float, float]]:
            return [(ox + x * c - y * sn, oy + x * sn + y * c) for x, y in pts]

        stem = [(-7 * s, -4 * s), (7 * s, -4 * s), (7 * s, 22 * s), (-7 * s, 22 * s)]
        bar = [(-20 * s, -16 * s), (20 * s, -16 * s), (20 * s, -4 * s), (-20 * s, -4 * s)]
        draw.polygon(_rot_pts(bar, res * 0.5, res * 0.5, 1.0, 0.0), outline=(34, 197, 94), width=2)
        draw.polygon(_rot_pts(stem, res * 0.5, res * 0.5, 1.0, 0.0), outline=(34, 197, 94), width=2)
        draw.polygon(_rot_pts(bar, cx, cy, ca, sa), fill=(37, 99, 235), outline=(255, 255, 255))
        draw.polygon(_rot_pts(stem, cx, cy, ca, sa), fill=(37, 99, 235), outline=(255, 255, 255))
        px, py = cx - 22 * s, cy + 12 * s
        r_p = 7 * s
        draw.ellipse((px - r_p, py - r_p, px + r_p, py + r_p), fill=(239, 68, 68), outline=(255, 255, 255))

    arr = np.asarray(canvas, dtype=np.uint8).copy()
    fg_approx = np.abs(arr.astype(np.int16) - bg.astype(np.int16)).sum(axis=-1) > 15
    bg_pct = (1.0 - float(fg_approx.mean())) * 100.0
    return arr, bg_pct


def compute_attention_overlay_and_gramian_summary(
    rgb_u8: np.ndarray,
    adapter: DINOv2ControlAdapter,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute max-keypoint SpatialSoftmax overlay and v0.8.0 auto-rank SNR-Gramian diagnostics."""
    from PIL import Image

    device = next(adapter.parameters()).device
    x = (
        torch.from_numpy(np.ascontiguousarray(rgb_u8).copy())
        .to(device=device, dtype=torch.float32)
        .permute(2, 0, 1)
        .unsqueeze(0)
        / 255.0
    )
    with torch.no_grad():
        toks = adapter.extract_tokens(x)
        h_pre, attn, hw = adapter.adapter.encode_pre_projector_with_attention(toks)
        z_pos = adapter.adapter.projector(h_pre)

    heat_grid = attn[0].amax(dim=0).reshape(hw[0], hw[1]).detach().cpu().numpy()
    heat_norm = (heat_grid - heat_grid.min()) / max(float(heat_grid.max() - heat_grid.min()), 1.0e-6)
    heat_img = Image.fromarray((heat_norm * 255.0).astype(np.uint8)).resize(
        (rgb_u8.shape[1], rgb_u8.shape[0]), resample=Image.Resampling.BILINEAR
    )
    h_u8 = np.asarray(heat_img, dtype=np.float32) / 255.0

    overlay = rgb_u8.astype(np.float32) * (0.35 + 0.65 * h_u8[:, :, None])
    overlay[:, :, 0] = np.clip(overlay[:, :, 0] + 145.0 * (h_u8 ** 1.5), 0.0, 255.0)
    overlay[:, :, 1] = np.clip(overlay[:, :, 1] + 55.0 * (h_u8 ** 2.0), 0.0, 255.0)

    torch.manual_seed(11)
    z_syn = torch.randn(128, 6, dtype=torch.float64)
    a_syn = torch.randn(128, 2, dtype=torch.float64)
    a_true = torch.diag(torch.tensor([1.08, 0.94, 0.99, 0.98, 0.40, 0.30], dtype=torch.float64))
    b_true = torch.zeros((6, 2), dtype=torch.float64)
    b_true[0, 0] = 0.45
    b_true[1, 1] = 0.38
    z_next_syn = z_syn @ a_true.T + a_syn @ b_true.T + 0.02 * torch.randn(128, 6, dtype=torch.float64)

    a_hat, b_hat, r2_dyn = estimate_linear_dynamics_ridge(z_syn, a_syn, z_next_syn)
    eig_g, _ = compute_gramian_spectrum_fast(a_hat, b_hat, horizon=5)
    _, rank_diag = infer_controllable_subspace(z_syn.float(), a_syn.float(), z_next_syn.float(), horizon=5)
    gram_reg = SupplyCoupledBalancedGramReg(horizon=5, nullspace_weight=0.60, supply_weight=0.35)
    _, gram_logs = gram_reg(z_syn.float(), a_syn.float(), z_next_syn.float(), return_diagnostics=True)

    # v1.0.0 Kalman Minimal-Realization pre-contact peg check (2D arm + 2D B=0 peg + 4D clutter):
    s_arm_k = torch.randn(192, 2, dtype=torch.float32) * 0.8
    q_peg_k = torch.randn(192, 2, dtype=torch.float32) * 0.7
    q_bg_k = torch.randn(192, 4, dtype=torch.float32) * 3.0
    a_k = 0.85 * (q_peg_k - s_arm_k) + 0.40 * torch.randn(192, 2, dtype=torch.float32)
    z0_k = torch.cat([s_arm_k, q_peg_k, q_bg_k], dim=-1)
    z1_k = torch.cat(
        [
            0.75 * s_arm_k + 0.55 * a_k + 0.05 * torch.randn(192, 2),
            0.92 * q_peg_k + 0.14 * torch.randn(192, 2),
            0.65 * q_bg_k + 2.2 * torch.randn(192, 4),
        ],
        dim=-1,
    )
    _, _, _, kalm_diag = infer_kalman_task_subspace(z0_k, a_k, z1_k, horizon=4)
    _, kalm_reg_diag = KalmanMinimalGramReg(horizon=4)(z0_k, a_k, z1_k, return_diagnostics=True)

    # v1.1.0 Contact-Transitive Random-Play + Curved Shadow check (2D arm + 2D ~6%-hit block + 2D curved shadow + 2D clutter):
    arm_p = (torch.rand(256, 2, dtype=torch.float32) * 2.0 - 1.0) * 0.85
    act_p = torch.rand(256, 2, dtype=torch.float32) * 2.0 - 1.0
    blk_p = (torch.rand(256, 2, dtype=torch.float32) * 2.0 - 1.0) * 0.65
    hit_p = ((arm_p[:, 0].abs() > 0.62) & (act_p[:, 0].abs() > 0.45)).float().unsqueeze(-1)
    arm_p1 = 0.80 * arm_p + 0.50 * act_p + 0.03 * torch.randn(256, 2)
    blk_p1 = 0.992 * blk_p + hit_p * (0.65 * act_p) + 0.012 * torch.randn(256, 2)
    s2m_p = (arm_p ** 2).mean(dim=0, keepdim=True)
    sh_p0 = 1.35 * arm_p + 1.15 * (arm_p ** 2 - s2m_p) + 0.07 * torch.randn(256, 2)
    sh_p1 = 1.35 * arm_p1 + 1.15 * (arm_p1 ** 2 - s2m_p) + 0.07 * torch.randn(256, 2)
    bg_p0 = torch.randn(256, 2) * 3.2
    bg_p1 = 0.99 * bg_p0 + 0.25 * torch.randn(256, 2)
    zp0 = torch.cat([arm_p, blk_p, sh_p0, bg_p0], dim=-1)
    zp1 = torch.cat([arm_p1, blk_p1, sh_p1, bg_p1], dim=-1)
    _, _, _, ctc_diag = infer_contact_transitive_subspace(zp0, act_p, zp1, horizon=4)
    _, ctc_reg_diag = ContactTransitiveGramReg(horizon=4, window_size=0)(zp0, act_p, zp1, return_diagnostics=True)

    summary = {
        "patch_grid": f"{hw[0]}x{hw[1]} ({hw[0] * hw[1]} spatial patches, 1 CLS stripped)",
        "control_latent_norm": round(float(z_pos.norm().item()), 4),
        "gramian_eigenvalues_desc": [round(float(v), 5) for v in reversed(eig_g.tolist())],
        "v08_auto_inferred_controllable_rank": int(rank_diag.inferred_rank),
        "v08_marchenko_pastur_threshold": round(float(rank_diag.mp_threshold), 4),
        "v10_kalman_minimal_realization": {
            "controllable_arm_rank": int(kalm_diag.controllable_rank),
            "precontact_observable_peg_rank": int(kalm_diag.observable_rank),
            "minimal_task_rank": int(kalm_diag.minimal_task_rank),
            "quenched_clutter_dims": int(kalm_reg_diag.quenched_null_rank),
        },
        "v11_contact_transitive_random_play": {
            "controllable_arm_rank": int(ctc_diag.controllable_rank),
            "contact_transitive_block_rank": int(ctc_diag.contact_transitive_rank),
            "world_rank": int(ctc_diag.world_rank),
            "holonomic_shadow_pruned_rank": int(ctc_diag.holonomic_shadow_pruned_rank),
            "quenched_clutter_dims": int(ctc_reg_diag.quenched_null_rank),
        },
        "sigreg_isotropic_target": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "dynamics_fit_r2": round(float(r2_dyn), 4),
        "gramian_effective_rank": round(float(gram_logs.gramreg_diag.effective_rank), 3),
        "controllable_rank": int(gram_logs.gramreg_diag.controllable_rank),
    }
    return overlay.astype(np.uint8), summary


def run_live_autorank_subspace_demo(
    tv_noise_std: float = 3.2,
    nullspace_dims: int = 10,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run live PyTorch `GramianSubspaceFlowPredictor(subspace_dim=None)` & `GramianCuriosityExplorer(subspace_dim=None)`."""
    from PIL import Image, ImageDraw

    torch.manual_seed(29)
    g = torch.Generator().manual_seed(29)
    d_amb = 2 + int(nullspace_dims)
    q_orth, _ = torch.linalg.qr(torch.randn(d_amb, d_amb, generator=g))

    n = 192
    s0 = (torch.rand(n, 2, generator=g) * 2.0 - 1.0) * 0.7
    act = torch.rand(n, 2, generator=g) * 2.0 - 1.0
    branch = torch.where(torch.rand(n, 1, generator=g) > 0.5, 1.0, -1.0)
    s1 = 0.95 * s0 + 0.42 * act + torch.cat([torch.zeros(n, 1), 0.65 * branch * act[:, 0:1].abs()], dim=-1)
    in_tv = (s1[:, 0:1] < -0.25).to(dtype=torch.float32)
    nu0 = 0.20 * torch.randn(n, int(nullspace_dims), generator=g)
    nu1 = (1.0 - in_tv) * (0.85 * nu0 + 0.18 * torch.randn(n, int(nullspace_dims), generator=g)) + in_tv * (
        float(tv_noise_std) * torch.randn(n, int(nullspace_dims), generator=g)
    )
    z0 = torch.cat([s0, nu0], dim=-1) @ q_orth.T
    z1 = torch.cat([s1, nu1], dim=-1) @ q_orth.T

    # 1. Auto-Rank GramianSubspaceFlowPredictor (subspace_dim=None!)
    flow = GramianSubspaceFlowPredictor(latent_dim=d_amb, action_dim=2, subspace_dim=None, hidden_dim=64)
    opt_f = torch.optim.AdamW(flow.parameters(), lr=4.0e-3)
    for st in range(140):
        opt_f.zero_grad()
        loss_f = flow.flow_matching_loss(z0, act, z1, update_subspace=(st == 0), generator=g)
        loss_f.backward()
        opt_f.step()

    z_q = torch.zeros(1, d_amb)
    a_q = torch.tensor([[1.0, 0.0]])
    branches = (flow.sample_branches(z_q, a_q, num_branches=20, num_steps=12, generator=g)[0] @ q_orth).detach().numpy()

    # 2. Auto-Rank GramianCuriosityExplorer (subspace_dim=None!)
    explorer = GramianCuriosityExplorer(latent_dim=d_amb, action_dim=2, subspace_dim=None, hidden_dim=48)
    opt_e = torch.optim.AdamW(explorer.parameters(), lr=4.0e-3)
    # Mark only left-half x < 0 as visited so explorer must shoot right (+x) away from Noisy-TV!
    left_mask = s0[:, 0] < -0.05
    for st in range(45):
        _, c_diag = explorer.observe_and_update(
            z0[left_mask],
            act[left_mask],
            z1[left_mask],
            optimizer=opt_e,
            update_subspace=(st == 0),
            record_visitation=(st == 44),
            generator=g,
        )
    chosen_u = explorer.select_action(z_q, num_candidates=96, plan_horizon=3, generator=g)[0].tolist()

    # Render clean 2-panel PIL visualization with top header band clearing Gradio's floating label pill
    w_im, h_im = 560, 290
    img = Image.new("RGB", (w_im, h_im), (15, 23, 42))
    dr = ImageDraw.Draw(img)
    dr.rectangle((14, 40, 268, 276), outline=(71, 85, 105), width=1)
    dr.rectangle((292, 40, 546, 276), outline=(71, 85, 105), width=1)
    dr.text((22, 48), f"Subspace Flow (Auto rank={flow.subspace_dim})", fill=(226, 232, 240))
    dr.text((302, 48), f"Gramian Curiosity (Auto rank={explorer.subspace_dim})", fill=(226, 232, 240))

    # Left panel: central red Det-L2 crash vs green bimodal branches
    dr.ellipse((158, 148, 182, 172), fill=(239, 68, 68))
    for bi in range(branches.shape[0]):
        bx = int(np.clip(86 + branches[bi, 0] * 120, 24, 256))
        by = int(np.clip(160 - branches[bi, 1] * 82, 70, 266))
        dr.ellipse((bx - 4, by - 4, bx + 4, by + 4), fill=(34, 197, 94), outline=(255, 255, 255))

    # Right panel: red Noisy-TV zone on left vs chosen exploration vector pointing right
    dr.rectangle((300, 70, 404, 266), fill=(69, 10, 10), outline=(239, 68, 68))
    dr.text((312, 154), f"Noisy TV\n(std={tv_noise_std:.1f})", fill=(252, 165, 165))
    ox, oy = 416, 168
    tx = int(np.clip(ox + chosen_u[0] * 96, 306, 536))
    ty = int(np.clip(oy - chosen_u[1] * 72, 74, 264))
    dr.line((ox, oy, tx, ty), fill=(34, 197, 94), width=4)
    dr.ellipse((tx - 6, ty - 6, tx + 6, ty + 6), fill=(34, 197, 94), outline=(255, 255, 255))

    rank_info = flow.anchor.last_rank_diagnostics
    telemetry = {
        "ambient_latent_dim": d_amb,
        "true_controllable_rank": 2,
        "flow_auto_inferred_rank": int(flow.subspace_dim),
        "curiosity_auto_inferred_rank": int(explorer.subspace_dim),
        "marchenko_pastur_threshold": round(float(rank_info.mp_threshold if rank_info else 0.0), 4),
        "top_4_snr_eigenvalues": [round(v, 3) for v in (rank_info.snr_eigenvalues_desc[:4] if rank_info else ())],
        "flow_bimodal_y_min_max": [round(float(branches[:, 1].min()), 3), round(float(branches[:, 1].max()), 3)],
        "flow_nullspace_std_rejected": round(float(np.std(branches[:, 2:])), 5) if nullspace_dims > 0 else 0.0,
        "curiosity_nullspace_energy_rejected": round(float(c_diag.nullspace_energy_rejected), 3),
        "curiosity_selected_action_xy": [round(float(chosen_u[0]), 3), round(float(chosen_u[1]), 3)],
    }
    return np.asarray(img, dtype=np.uint8), telemetry


def load_cached_v05_results() -> dict[str, Any]:
    """Load `results/v05_dinov2_benchmark_results.json` if present."""
    if RESULTS_V05_PATH.exists():
        return json.loads(RESULTS_V05_PATH.read_text(encoding="utf-8"))
    return {"status": "Run `python benchmarks/v05_dinov2_community_benchmarks.py` to populate 5-seed metrics."}


def load_all_cached_results(selected_file: str = "v11_contact_transitive_results.json") -> dict[str, Any]:
    """Load any committed 5-seed benchmark JSON from `results/`."""
    safe_name = Path(selected_file).name
    target = RESULTS_DIR / safe_name
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    return load_cached_v05_results()


def resolve_benchmark_visual_bundle(
    selected_file: str = "v11_contact_transitive_results.json",
) -> tuple[str | None, str, dict[str, Any]]:
    """Return `(chart_png_path, animated_gif_html, results_json)` for Tab 3."""
    safe_name = Path(selected_file).name
    data = load_all_cached_results(safe_name)
    png_name, gif_name, caption = RESULT_VISUAL_MAP.get(
        safe_name,
        (
            "card14_v11_contact_transitive_9way.png",
            "card14_v11_random_play_pusht.gif",
            "v1.1.0: 9-Way Contact-Transitive Random-Play & Flipped Lamp PushT Rollout",
        ),
    )
    png_path = ASSETS_DIR / png_name
    gif_path = ASSETS_DIR / gif_name
    chart_out = str(png_path) if png_path.exists() else None

    if gif_path.exists():
        b64_gif = base64.b64encode(gif_path.read_bytes()).decode("ascii")
        gif_html = (
            '<div style="border:1px solid rgba(148,163,184,0.35);border-radius:8px;padding:10px;'
            'background:rgba(15,23,42,0.03);text-align:center;">'
            f'<div style="font-size:12px;font-weight:600;margin-bottom:8px;">{caption}</div>'
            f'<img src="data:image/gif;base64,{b64_gif}" alt="{caption}" '
            'style="max-width:100%;max-height:320px;border-radius:6px;display:inline-block;" />'
            "</div>"
        )
    else:
        gif_html = '<div style="padding:12px;font-size:13px;">Rollout animation asset not found.</div>'

    return chart_out, gif_html, data


def _make_fast_foreground_preview(
    env_name: str = "pymunk: PushT rigid-body",
    scene_id: int = 7,
    phase: float = 1.4,
    pose: float = 0.14,
) -> tuple[np.ndarray, np.ndarray]:
    """Instant (<10ms) initial preview before DINOv2-S/14 finishes loading via `demo.load`."""
    rgb, _ = render_environment_frame(env_name, scene_id=scene_id, phase=phase, tilt_or_angle=pose)
    bg = make_distractor_background(scene_id=scene_id, phase=phase, res=rgb.shape[0])
    diff = np.abs(rgb.astype(np.float32) - bg.astype(np.float32)).mean(axis=-1)
    h_u8 = np.clip(diff / max(float(diff.max()), 1.0), 0.0, 1.0)
    overlay = rgb.astype(np.float32) * (0.35 + 0.65 * h_u8[:, :, None])
    overlay[:, :, 0] = np.clip(overlay[:, :, 0] + 145.0 * (h_u8 ** 1.2), 0.0, 255.0)
    overlay[:, :, 1] = np.clip(overlay[:, :, 1] + 55.0 * (h_u8 ** 1.6), 0.0, 255.0)
    return rgb, overlay.astype(np.uint8)


_CACHED_ADAPTER: DINOv2ControlAdapter | None = None


def _get_or_load_dinov2_adapter(accept_license: bool, use_pretrained: bool = True) -> DINOv2ControlAdapter:
    global _CACHED_ADAPTER
    if not accept_license:
        raise PermissionError(
            "Check 'Accept Meta DINOv2 Apache-2.0 upstream checkpoint license' before loading pretrained weights."
        )
    if _CACHED_ADAPTER is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _CACHED_ADAPTER = (
            DINOv2ControlAdapter.from_pretrained(
                "vit_small_patch14_dinov2.lvd142m",
                upstream_license="Apache-2.0",
                accept_upstream_license=True,
                pretrained=use_pretrained,
                unfreeze_last_n_blocks=0,
                latent_dim=4,
            )
            .to(device)
            .eval()
        )
    return _CACHED_ADAPTER


def build_gradio_blocks() -> Any:
    """Construct the Gradio Blocks UI (callable without starting an HTTP server)."""
    import gradio as gr

    result_files = (
        sorted([p.name for p in RESULTS_DIR.glob("*.json")])
        if RESULTS_DIR.exists()
        else ["v05_dinov2_benchmark_results.json"]
    )
    default_res_file = (
        "v11_contact_transitive_results.json"
        if "v11_contact_transitive_results.json" in result_files
        else (
            "v10_kalman_benchmark_results.json"
            if "v10_kalman_benchmark_results.json" in result_files
            else (
                "v09_lerobot_benchmark_results.json"
                if "v09_lerobot_benchmark_results.json" in result_files
                else ("v07_gramian_curiosity_results.json" if "v07_gramian_curiosity_results.json" in result_files else result_files[0])
            )
        )
    )

    _, init_gif_html, init_res_json = resolve_benchmark_visual_bundle(default_res_file)

    with gr.Blocks(
        title="jepa-gramreg v1.1.0: Contact-Transitive & Kalman Minimal-Realization JEPA World Model Explorer",
    ) as demo:
        gr.HTML(
            '<div style="padding-right:340px;line-height:1.5;">'
            '<h2 style="margin:0 0 6px 0;"><code>jepa-gramreg v1.1.0</code>: Contact-Transitive &amp; Kalman Minimal-Realization JEPA World Models</h2>'
            "<p style=\"margin:0 0 8px 0;\">Contact-Transitive &amp; Controllability-Observability Gramian regularization, "
            "Holonomic Ego-Shadow Immunity, Auto-Rank Subspace Flow, Noisy-TV Curiosity, and Hugging Face <code>LeRobot</code> camera control "
            "(<code>eb_jepa</code>, <code>lejepa</code>, <code>le-wm</code>, <code>stable-worldmodel</code>), backed by "
            "<strong>13 machine-checked Lean 4.36.0 theorems</strong> (<code>0 sorry</code>, <code>0</code> custom axioms). "
            '<a href="https://github.com/TPFLegionaire/jepa-gramre/releases/tag/v1.1.0" target="_blank">GitHub Release &amp; Paper 2 PDF</a> · '
            '<a href="https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb" target="_blank">1-Click Google Colab</a> · '
            '<a href="https://doi.org/10.5281/zenodo.25316851" target="_blank">Zenodo Paper</a></p>'
            "</div>"
        )

        with gr.Tab("1. Live DINOv2-S/14 Spotlight & Auto-Rank Gramian"):
            with gr.Row():
                env_choice = gr.Dropdown(
                    choices=[
                        "pymunk: PushT rigid-body",
                        "dm_control: cartpole-balance",
                        "dm_control: reacher-easy",
                    ],
                    value="pymunk: PushT rigid-body",
                    label="Visual Control Environment",
                )
                scene_slider = gr.Slider(0, 50, value=7, step=1, label="Distractor Video Scene ID")
                phase_slider = gr.Slider(0.0, 12.0, value=1.4, step=0.1, label="Video Phase (t)")
                pose_slider = gr.Slider(-0.45, 0.45, value=0.14, step=0.01, label="Robot Pose / Tilt (rad)")

            license_box = gr.Checkbox(
                value=True,
                label="Accept upstream Apache-2.0 license for `vit_small_patch14_dinov2.lvd142m`",
            )
            run_btn = gr.Button("Render Distracted Frame & Run DINOv2ControlAdapter", variant="primary")

            with gr.Row():
                raw_img = gr.Image(
                    label="Distracted Camera Input (>85% Uncontrollable Pixels)",
                    interactive=False,
                )
                attn_img = gr.Image(
                    label="DINOv2 SpatialSoftmax Keypoint Spotlight Overlay",
                    interactive=False,
                )
            diag_json = gr.JSON(
                value={
                    "status": "Auto-running live pretrained Meta DINOv2-S/14 spotlight, Kalman Theorem 12 & Contact-Transitive Theorem 13 diagnostics...",
                    "default_environment": "pymunk: PushT rigid-body",
                },
                label="Auto-Rank Controllability, Kalman (Theorem 12) & Contact-Transitive (Theorem 13) Spectrum vs Isotropic SIGReg Target",
            )

            def _inspect_callback(env_n: str, sc_id: int, ph: float, pose: float, ok_lic: bool):
                rgb, bg_pct = render_environment_frame(env_n, int(sc_id), float(ph), float(pose))
                ad = _get_or_load_dinov2_adapter(bool(ok_lic), use_pretrained=True)
                overlay, diag = compute_attention_overlay_and_gramian_summary(rgb, ad)
                diag["background_clutter_pixels_pct"] = round(bg_pct, 2)
                return rgb, overlay, diag

            run_btn.click(
                fn=_inspect_callback,
                inputs=[env_choice, scene_slider, phase_slider, pose_slider, license_box],
                outputs=[raw_img, attn_img, diag_json],
            )
            demo.load(
                fn=_inspect_callback,
                inputs=[env_choice, scene_slider, phase_slider, pose_slider, license_box],
                outputs=[raw_img, attn_img, diag_json],
            )

        with gr.Tab("2. Live Auto-Rank Subspace Flow & Noisy-TV Curiosity"):
            gr.Markdown(
                "Runs live PyTorch `GramianSubspaceFlowPredictor(..., subspace_dim=None)` and "
                "`GramianCuriosityExplorer(..., subspace_dim=None)` under dense orthogonal mixing `Q in O(D)`: "
                "automatically discovers `d_ctrl = 2` without an oracle `subspace_dim` hint, resolves symmetric "
                "contact branches, and escapes the high-variance Noisy-TV trap."
            )
            with gr.Row():
                tv_std_slider = gr.Slider(0.5, 6.0, value=3.2, step=0.1, label="Noisy-TV Distractor Std (sigma_tv)")
                null_dim_slider = gr.Slider(4, 20, value=10, step=2, label="Uncontrollable Nullspace Channels (K_null)")
            sim_btn = gr.Button("Train & Sample Auto-Rank Flow + Curiosity Live (~1s)", variant="primary")
            sim_img = gr.Image(
                label="Left: Subspace Flow Branches vs Red Det-L2 Midpoint | Right: Curiosity Shooting Away From Noisy TV",
                interactive=False,
            )
            sim_json = gr.JSON(
                label="Live Auto-Rank Telemetry (Marchenko-Pastur SNR Threshold & Rejected Nullspace Energy)",
            )

            sim_btn.click(
                fn=run_live_autorank_subspace_demo,
                inputs=[tv_std_slider, null_dim_slider],
                outputs=[sim_img, sim_json],
            )
            demo.load(
                fn=run_live_autorank_subspace_demo,
                inputs=[tv_std_slider, null_dim_slider],
                outputs=[sim_img, sim_json],
            )

        with gr.Tab("3. 5-Seed RTX 3090 Visual Gallery & Benchmark Results"):
            res_dropdown = gr.Dropdown(
                choices=result_files,
                value=default_res_file,
                label="Select Verified 5-Seed Benchmark Result Artifact (Updates Chart, Rollout GIF, & JSON)",
            )
            with gr.Row():
                res_chart_img = gr.Image(
                    label="5-Seed RTX 3090 Benchmark Summary Figure",
                    interactive=False,
                    scale=3,
                )
                res_gif_panel = gr.HTML(
                    value=init_gif_html,
                    label="Closed-Loop Physics Rollout Comparison",
                )
            res_json = gr.JSON(value=init_res_json, label="5-Seed Authoritative JSON Telemetry")
            res_dropdown.change(
                fn=resolve_benchmark_visual_bundle,
                inputs=[res_dropdown],
                outputs=[res_chart_img, res_gif_panel, res_json],
            )
            demo.load(
                fn=resolve_benchmark_visual_bundle,
                inputs=[res_dropdown],
                outputs=[res_chart_img, res_gif_panel, res_json],
            )

    return demo


def main() -> None:
    demo = build_gradio_blocks()
    demo.launch()


if __name__ == "__main__":
    main()
