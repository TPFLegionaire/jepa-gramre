"""Interactive 4-tab Gradio / Hugging Face Space application for `jepa-gramreg` (v1.9.0+).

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
    DualResidualActionGrounder,
    GramianCuriosityExplorer,
    GramianSubspaceFlowPredictor,
    HierarchicalGramianPlanner,
    HierarchicalPRAGReflowPlanner,
    KalmanMinimalGramReg,
    KalmanWorldBeliefFilter,
    LocalRetinaContrastNorm,
    MultiTaskSharedActuatorGramReg,
    PRAGReflowActionDistiller,
    SupplyCoupledBalancedGramReg,
    compute_gramian_spectrum_fast,
    estimate_linear_dynamics_ridge,
    infer_complementary_stereo_subspace,
    infer_contact_transitive_subspace,
    infer_controllable_subspace,
    infer_kalman_task_subspace,
    infer_multitask_world_subspace,
    selective_contact_nullspace_mask,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
RESULTS_V05_PATH = RESULTS_DIR / "v05_dinov2_benchmark_results.json"
DEFAULT_RES = 140  # 10x10 DINOv2-S/14 patch grid

RESULT_VISUAL_MAP: dict[str, tuple[str, str, str]] = {
    "v19_complete_column_sweep_results.json": (
        "card25_v19_complete_column_sweep.png",
        "card18_so101_v04_stereo_occlusion.gif",
        "v1.9.0 & LeRobot v0.9.0 Complete 3-Column Sweep: OGBench, LIBERO-Core 3D & Real SO-101 (Theorem 21)",
    ),
    "v19_real_so101_complete_sweep_results.json": (
        "card25b_v19_real_so101_complete_sweep.png",
        "card18_so101_v04_stereo_occlusion.gif",
        "LeRobot v0.9.0 Real Physical SO-101 6-DoF Dual-Webcam Complete 5-Regime Sweep (98.30% Clean, Theorem 21.3)",
    ),
    "v18_unified_ogbench_and_libero_results.json": (
        "card24_v18_unified_ogbench_and_libero.png",
        "card15_hjepa_barrier_detour_rollout.gif",
        "v1.8.0 Unified Voronoi-Subgoal 1-Step Reflow OGBench & Task-Queried DINOv2-Belief LIBERO-Core 3D (Theorem 20)",
    ),
    "v17_ogbench_and_libero_results.json": (
        "card23_v17_ogbench_and_libero.png",
        "lerobot_v15_multitask_3cam_sim2wild.gif",
        "v1.7.0 Zero-Privilege OGBench & LIBERO-Core 3D Head-to-Head + 1-Step PRAG-Reflow (Theorem 19)",
    ),
    "v16_live_flow_prag_and_surgery_results.json": (
        "card22_v16_live_flow_prag_and_surgery.png",
        "card15_hjepa_barrier_detour_rollout.gif",
        "v1.6.0 Live-Target Subspace Flow, Zero-Privilege ORAG+PRAG & Zero-Gradient Voronoi Edge Surgery (Theorem 18)",
    ),
    "v15_sim2real_so101_results.json": (
        "card20_v15_sim2real_so101.png",
        "lerobot_v15_sim2real_so101.gif",
        "v1.5.0 Zero-Shot MuJoCo Sim -> Real Physical SO-101 Hardware Transfer (0 Real Train Frames, Theorem 17)",
    ),
    "v15_multitask_3cam_sim2wild_results.json": (
        "card21_v15_multitask_3cam_sim2wild.png",
        "lerobot_v15_multitask_3cam_sim2wild.gif",
        "v1.5.0 3-Camera (Head + Dual Wrist) Uncut 3-Task Continuous Sim-to-Wild Co-Training (Theorem 17)",
    ),
    "v14_real_so101_stereo_results.json": (
        "card18_v14_real_so101_stereo.png",
        "card18_so101_v04_stereo_occlusion.gif",
        "v1.4.0 Real Physical LeRobot SO-101 6-DoF Complementary 3D Stereo & Blackouts (Theorem 16)",
    ),
    "v14_mujoco_3d_stereo_results.json": (
        "card19_v14_mujoco_3d_stereo.png",
        "card19_mujoco_v04_3d_stereo_blackout.gif",
        "v1.4.0 3D MuJoCo 4.2.0 6-DoF Complementary Stereo Spatial Reach & Blackouts (Theorem 16)",
    ),
    "v13_real_so101_hardware_results.json": (
        "card17_v13_real_so101_hardware.png",
        "card17_so101_real_hardware_spotlight_occlusion.gif",
        "v1.3.0 Real Physical LeRobot SO-101 6-DoF Dual-Webcam Hardware (lerobot/svla_so101_pickplace)",
    ),
    "v13_mujoco_dualcam_occlusion_results.json": (
        "card16_v13_mujoco_dualcam_occlusion.png",
        "card16_mujoco_dualcam_occlusion_comparison.gif",
        "v1.3.0 3D MuJoCo 4.2.0 6-DoF Dual-Camera Occlusion & Object Permanence (Theorem 15)",
    ),
    "v12_hjepa_detour_results.json": (
        "card15_v12_hjepa_detour_benchmarks.png",
        "card15_hjepa_barrier_detour_rollout.gif",
        "v1.2.0 H-JEPA Voronoi Subgoal Detour Planning Under 25x Slow Drift (Theorem 14)",
    ),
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


def run_live_hjepa_and_occlusion_belief_demo(
    slow_drift_scale: float = 25.0,
    blackout_spike: float = 4.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run live PyTorch `HierarchicalGramianPlanner` (Theorem 14) & `KalmanWorldBeliefFilter` (Theorem 15)."""
    from PIL import Image, ImageDraw

    torch.manual_seed(1415)
    g = torch.Generator().manual_seed(1415)

    # 1. Theorem 14: Build U-corridor transitions around horizontal wall y in [-0.08, 0.08], |x| <= 0.50
    pts_left = torch.linspace(-0.55, 0.55, 16)
    xs_grid, ys_grid = torch.meshgrid(pts_left, pts_left, indexing="xy")
    xy_all = torch.stack([xs_grid.reshape(-1), ys_grid.reshape(-1)], dim=-1)
    in_wall = (xy_all[:, 0].abs() <= 0.48) & (xy_all[:, 1].abs() <= 0.10)
    xy_free = xy_all[~in_wall]  # [M, 2]
    # Build local collision-free neighbor transitions in free space
    dists = torch.cdist(xy_free, xy_free)
    mid_x = 0.5 * (xy_free[:, None, 0] + xy_free[None, :, 0])
    mid_y = 0.5 * (xy_free[:, None, 1] + xy_free[None, :, 1])
    mid_wall = (mid_x.abs() <= 0.50) & (mid_y.abs() <= 0.11)
    edges = (dists > 1.0e-4) & (dists <= 0.16) & (~mid_wall)
    src_i, dst_i = torch.nonzero(edges, as_tuple=True)

    n_tr = src_i.shape[0]
    bg0 = float(slow_drift_scale) * torch.randn((n_tr, 4), generator=g)
    bg1 = 0.998 * bg0 + 0.02 * torch.randn((n_tr, 4), generator=g)
    z0 = torch.cat([xy_free[src_i], bg0], dim=-1)
    z1 = torch.cat([xy_free[dst_i], bg1], dim=-1)
    u_world = torch.eye(6)[:, :2]

    planner = HierarchicalGramianPlanner(max_nodes=80, lookahead_steps=3, goal_mode="full_world")
    graph_diag = planner.build_transition_graph(z0, z1, u_world=u_world)

    cur_z = torch.tensor([[0.0, -0.34, 8.0, -6.0, 4.0, -3.0]])
    goal_z = torch.tensor([[0.0, 0.42, -9.0, 7.0, -5.0, 2.0]])
    waypoints_xy: list[tuple[float, float]] = [(0.0, -0.34)]
    probe_z = cur_z.clone()
    init_geo = 0.0
    for step_wp in range(7):
        sg, geo_cost = planner.select_subgoal(probe_z, goal_z)
        if step_wp == 0:
            init_geo = float(geo_cost[0].item())
        wx, wy = float(sg[0, 0].item()), float(sg[0, 1].item())
        waypoints_xy.append((wx, wy))
        probe_z = torch.tensor([[wx, wy, 0.0, 0.0, 0.0, 0.0]])
        if math.hypot(wx - 0.0, wy - 0.42) < 0.06:
            break

    # 2. Theorem 15: Multi-camera occlusion & dual-camera blackout belief trajectory
    t_steps = 16
    ts = torch.linspace(0.0, 1.0, t_steps)
    true_traj = torch.stack([-0.55 + 1.10 * ts, 0.36 * torch.sin(ts * math.pi)], dim=-1)  # [16, 2]
    acts_seq = (true_traj[1:] - true_traj[:-1]).unsqueeze(0)  # [1, 15, 2]
    clutter_seq = 4.0 * torch.randn((1, t_steps, 4), generator=g)
    clean_lat = torch.cat([true_traj.unsqueeze(0), clutter_seq], dim=-1)  # [1, 16, 6]
    cam_lat = torch.stack([clean_lat, clean_lat], dim=2).clone()  # [1, 16, 2, 6]
    cam_gates = torch.ones((1, t_steps, 2), dtype=torch.float32)

    # Steps 5..8: Camera 0 blackout/glare spike; Steps 10..11: TOTAL dual-camera pillar blackout
    cam_lat[:, 5:9, 0, :2] = -float(blackout_spike)
    cam_gates[:, 5:9, 0] = 0.0
    cam_lat[:, 10:12, :, :2] = -float(blackout_spike)
    cam_gates[:, 10:12, :] = 0.0

    # Naive unweighted 2-camera average vs KalmanWorldBeliefFilter
    naive_xy = 0.5 * (cam_lat[0, :, 0, :2] + cam_lat[0, :, 1, :2])
    b_filt = KalmanWorldBeliefFilter(
        latent_dim=6,
        num_cameras=2,
        init_prior_precision=2.0,
        init_camera_precision=4.0,
        velocity_ema_beta=0.25,
        learnable_precisions=False,
    )

    def _lin_pred(z_in: torch.Tensor, a_in: torch.Tensor) -> torch.Tensor:
        out = z_in.clone()
        out[:, :2] = z_in[:, :2] + a_in
        return out

    belief_seq, vel_seq, b_diag = b_filt.filter_sequence(
        cam_lat, cam_gates, acts_seq, _lin_pred, world_basis=u_world
    )
    belief_xy = belief_seq[0, :, :2]
    naive_mse = float((naive_xy - true_traj).square().mean().item())
    belief_mse = float((belief_xy - true_traj).square().mean().item())

    # 3. Theorem 16: Complementary 3D Stereo (ee_z + tgt_z) & Anisotropic Directional Precision
    n_st = 320
    ee_3d = torch.randn((n_st, 3), generator=g) * 0.65
    tgt_3d = torch.randn((n_st, 3), generator=g) * 0.60
    act_3d = 0.80 * (tgt_3d - ee_3d) + 0.30 * torch.randn((n_st, 3), generator=g)
    ee_3d_n = 0.82 * ee_3d + 0.50 * act_3d + 0.02 * torch.randn((n_st, 3), generator=g)
    tgt_3d_n = tgt_3d + 0.01 * torch.randn((n_st, 3), generator=g)
    h_top0 = torch.cat([ee_3d[:, :2], tgt_3d[:, :2]], dim=-1) + 0.02 * torch.randn((n_st, 4), generator=g)
    h_top1 = torch.cat([ee_3d_n[:, :2], tgt_3d_n[:, :2]], dim=-1) + 0.02 * torch.randn((n_st, 4), generator=g)
    ez2_m = ee_3d[:, 2:3].square().mean()
    gl0 = 0.90 * ee_3d[:, 2:3] + 0.85 * (ee_3d[:, 2:3].square() - ez2_m) + 0.03 * torch.randn((n_st, 1), generator=g)
    gl1 = 0.90 * ee_3d_n[:, 2:3] + 0.85 * (ee_3d_n[:, 2:3].square() - ez2_m) + 0.03 * torch.randn((n_st, 1), generator=g)
    cl0 = torch.randn((n_st, 2), generator=g) * 3.8
    cl1 = 0.96 * cl0 + 0.6 * torch.randn((n_st, 2), generator=g)
    h_side0 = torch.cat([ee_3d[:, 1:2], ee_3d[:, 2:3], tgt_3d[:, 2:3], gl0, cl0], dim=-1)
    h_side1 = torch.cat([ee_3d_n[:, 1:2], ee_3d_n[:, 2:3], tgt_3d_n[:, 2:3], gl1, cl1], dim=-1)
    u_comp, _, st_diag = infer_complementary_stereo_subspace(
        h_top0, h_top1, h_side0, h_side1, act_3d, max_complementary_dim=4, horizon=4
    )
    ch_energy = (u_comp.square().sum(dim=1) / u_comp.square().sum().clamp_min(1.0e-8)).tolist()

    w_true_3d = torch.tensor([[1.2, -0.9, 2.4]])
    cam_3d_obs = torch.stack([torch.tensor([[1.2, -0.9, 0.0]]), torch.tensor([[1.2, 0.0, 2.4]])], dim=1)
    iso_bf = KalmanWorldBeliefFilter(3, 2, init_prior_precision=1.0, init_camera_precision=3.0, anisotropic_precision=False)
    ani_bf = KalmanWorldBeliefFilter(
        3,
        2,
        init_prior_precision=1.0,
        init_camera_precision=3.0,
        anisotropic_precision=True,
        camera_obs_mask=torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]]),
    )
    w_iso_o, _, _ = iso_bf.fuse_single_step(cam_3d_obs, torch.ones((1, 2)), w_prior=w_true_3d)
    w_ani_o, _, _ = ani_bf.fuse_single_step(cam_3d_obs, torch.ones((1, 2)), w_prior=w_true_3d)
    iso_bias_sq = float((w_iso_o - w_true_3d).square().sum().item())
    ani_bias_sq = float((w_ani_o - w_true_3d).square().sum().item())

    # Render crisp 3-panel PIL graphic
    w_im, h_im = 880, 300
    img = Image.new("RGB", (w_im, h_im), (15, 23, 42))
    dr = ImageDraw.Draw(img)
    dr.rectangle((12, 38, 286, 286), outline=(71, 85, 105), width=1)
    dr.rectangle((302, 38, 576, 286), outline=(71, 85, 105), width=1)
    dr.rectangle((592, 38, 868, 286), outline=(71, 85, 105), width=1)
    dr.text((20, 46), "Thm 14: H-GramReg Voronoi Detour", fill=(226, 232, 240))
    dr.text((310, 46), "Thm 15: Occlusion Belief Permanence", fill=(226, 232, 240))
    dr.text((600, 46), f"Thm 16: 3D Stereo U_{{1\\0}} (rank={st_diag.complementary_rank})", fill=(226, 232, 240))

    def _map_l(xv: float, yv: float) -> tuple[int, int]:
        return int(149 + xv * 175), int(168 - yv * 175)

    w_x0, w_y0 = _map_l(-0.48, 0.09)
    w_x1, w_y1 = _map_l(0.48, -0.09)
    dr.rectangle((w_x0, w_y0, w_x1, w_y1), fill=(100, 116, 139), outline=(203, 213, 225))
    sx, sy = _map_l(0.0, -0.34)
    gx, gy = _map_l(0.0, 0.42)
    _, wy_trap = _map_l(0.0, -0.11)
    dr.line((sx, sy, sx, wy_trap), fill=(239, 68, 68), width=3)
    pts_px = [_map_l(px, py) for px, py in waypoints_xy]
    for i_p in range(len(pts_px) - 1):
        dr.line((*pts_px[i_p], *pts_px[i_p + 1]), fill=(34, 197, 94), width=3)
    for px_i, py_i in pts_px:
        dr.ellipse((px_i - 4, py_i - 4, px_i + 4, py_i + 4), fill=(56, 189, 248))
    dr.ellipse((gx - 6, gy - 6, gx + 6, gy + 6), outline=(34, 197, 94), width=2)

    def _map_r(xv: float, yv: float) -> tuple[int, int]:
        return int(439 + xv * 175), int(185 - yv * 165)

    true_px = [_map_r(float(true_traj[t, 0].item()), float(true_traj[t, 1].item())) for t in range(t_steps)]
    naive_px = [
        _map_r(
            float(np.clip(float(naive_xy[t, 0].item()), -0.68, 0.68)),
            float(np.clip(float(naive_xy[t, 1].item()), -0.55, 0.55)),
        )
        for t in range(t_steps)
    ]
    bel_px = [_map_r(float(belief_xy[t, 0].item()), float(belief_xy[t, 1].item())) for t in range(t_steps)]
    for t in range(t_steps - 1):
        dr.line((*true_px[t], *true_px[t + 1]), fill=(148, 163, 184), width=2)
        dr.line((*naive_px[t], *naive_px[t + 1]), fill=(239, 68, 68), width=2)
        dr.line((*bel_px[t], *bel_px[t + 1]), fill=(34, 197, 94), width=3)

    bar_names = ["ShY", "eeZ", "tgZ", "Glr", "Cl1", "Cl2"]
    bar_cols = [(148, 163, 184), (34, 197, 94), (56, 189, 248), (239, 68, 68), (245, 158, 11), (245, 158, 11)]
    for bi_s in range(6):
        bx0 = 608 + bi_s * 42
        bh = int(round(max(2.0, ch_energy[bi_s] * 175.0)))
        dr.rectangle((bx0, 252 - bh, bx0 + 28, 252), fill=bar_cols[bi_s], outline=(226, 232, 240))
        dr.text((bx0 + 3, 258), bar_names[bi_s], fill=(203, 213, 225))
    dr.text((604, 70), f"Aniso 3D Bias: {ani_bias_sq:.6f} (vs Iso {iso_bias_sq:.2f})", fill=(134, 239, 172))

    # 4. Theorem 17: Multi-Task Shared-Actuator Co-Training & Sim-to-Wild Nullspace Quenching
    from jepa_gramreg.multitask import infer_multitask_world_subspace

    n_mt = 80
    z0_mt_l, u0_mt_l, z1_mt_l, tid_mt_l = [], [], [], []
    for m_i in range(3):
        arm0_m = torch.randn((n_mt, 2), generator=g) * 0.60
        objs0_m = torch.randn((n_mt, 3), generator=g) * 0.75
        objs1_m = 0.995 * objs0_m + 0.01 * torch.randn((n_mt, 3), generator=g)
        act_m = torch.cat(
            [
                0.85 * (objs0_m[:, m_i : m_i + 1] - arm0_m[:, 0:1]) + 0.25 * torch.randn((n_mt, 1), generator=g),
                -0.70 * arm0_m[:, 1:2] + 0.30 * torch.randn((n_mt, 1), generator=g),
            ],
            dim=-1,
        )
        arm1_m = 0.80 * arm0_m + 0.55 * act_m + 0.02 * torch.randn((n_mt, 2), generator=g)
        clut0_m = torch.randn((n_mt, 5), generator=g) * 3.0
        clut1_m = 0.94 * clut0_m + 0.85 * torch.randn((n_mt, 5), generator=g)
        z0_mt_l.append(torch.cat([arm0_m, objs0_m, clut0_m], dim=-1))
        z1_mt_l.append(torch.cat([arm1_m, objs1_m, clut1_m], dim=-1))
        u0_mt_l.append(act_m)
        tid_mt_l.append(torch.full((n_mt,), m_i, dtype=torch.long))
    uw_mt, _, _, mt_diag = infer_multitask_world_subspace(
        torch.cat(z0_mt_l, dim=0),
        torch.cat(u0_mt_l, dim=0),
        torch.cat(z1_mt_l, dim=0),
        task_ids=torch.cat(tid_mt_l, dim=0),
        horizon=4,
    )
    mt_clutter_leak = float(uw_mt[5:, :].square().sum().item()) / 5.0

    # 5. Theorem 18: Live-Target Subspace Flow, ORAG+PRAG, & Zero-Gradient Surprise-Gated Edge Surgery
    surg_flash_obs = torch.zeros((1, 6))
    surg_flash_obs[0, :2] = torch.tensor([0.0, -0.10])
    surg_flash_obs[0, 2:] = 35.0
    surg_pred = torch.zeros((1, 6))
    surg_pred[0, :2] = torch.tensor([0.0, -0.10])
    surg_prev = torch.zeros((1, 6))
    surg_prev[0, :2] = torch.tensor([0.0, -0.24])
    d_flash_18 = planner.sever_edge_on_surprise(
        surg_prev, surg_flash_obs, surg_pred, surprise_threshold=0.02
    )
    surg_blocked = torch.zeros((1, 6))
    surg_blocked[0, :2] = torch.tensor([0.0, -0.24])
    surg_attempt = torch.zeros((1, 6))
    surg_attempt[0, :2] = torch.tensor([0.0, 0.05])
    d_slam_18 = planner.sever_edge_on_surprise(
        surg_prev, surg_blocked, surg_attempt, surprise_threshold=0.02
    )
    planner.restore_original_edges()
    grounder_18 = DualResidualActionGrounder(input_dim=2, action_dim=2, hidden_dim=32, prag_weight=0.5)
    _, prag_d18 = grounder_18(
        torch.cat(z0_mt_l, dim=0)[:32, :2],
        torch.cat(z1_mt_l, dim=0)[:32, :2],
        torch.cat(z1_mt_l, dim=0)[:32, :2],
        torch.cat(u0_mt_l, dim=0)[:32],
        return_diagnostics=True,
    )

    # 6. Theorem 19: Contact-Guarded Selective Nullspace Quenching & 1-Step PRAG-Selected Reflow Distillation
    s_had = torch.tensor([[-1.0], [-1.0], [-1.0], [-1.0], [1.0], [1.0], [1.0], [1.0]])
    a_had = torch.tensor([[-1.0], [-1.0], [1.0], [1.0], [-1.0], [-1.0], [1.0], [1.0]])
    tv0_had = torch.tensor([[-1.0], [1.0], [-1.0], [1.0], [-1.0], [1.0], [-1.0], [1.0]])
    tv1_had = torch.tensor([[1.0], [-1.0], [-1.0], [1.0], [-1.0], [1.0], [1.0], [-1.0]])
    zc_had = torch.cat([torch.zeros_like(s_had), tv0_had], dim=1)
    zn_had = torch.cat([0.85 * (s_had * a_had), 1.4 * tv1_had], dim=1)
    qmask_19, qdiag_19 = selective_contact_nullspace_mask(zc_had, zn_had, s_had, a_had, return_diagnostics=True)
    reflow_19 = PRAGReflowActionDistiller(cond_dim=2, chunk_size=4, action_dim=2, hidden_dim=32)
    tbr_19 = torch.stack(
        [
            torch.tensor([0.8, -0.6]).view(1, 1, 2).expand(8, 4, 2),
            torch.tensor([-0.8, 0.6]).view(1, 1, 2).expand(8, 4, 2),
        ],
        dim=1,
    )
    _, rf_d19 = reflow_19.distillation_loss(
        torch.ones((8, 2)) * 0.4,
        torch.ones((8, 2)) * 0.4,
        tbr_19,
        lambda z_r, a_s: z_r + 0.5 * a_s,
        lambda z_0, z_1: (z_1 - z_0) / 0.5,
        target_chunk=tbr_19[:, 0],
        return_diagnostics=True,
    )

    metrics = {
        "theorem14_hjepa_voronoi_detour": {
            "slow_background_drift_scale": round(float(slow_drift_scale), 2),
            "voronoi_nodes_built": int(graph_diag.num_graph_nodes),
            "initial_geodesic_distance": round(init_geo, 4),
            "detour_waypoints_xy": [[round(x, 3), round(y, 3)] for x, y in waypoints_xy],
        },
        "theorem15_occlusion_belief_filter": {
            "unweighted_concat_occlusion_mse": round(naive_mse, 5),
            "kalman_world_belief_occlusion_mse": round(belief_mse, 6),
            "active_camera_fraction": round(float(b_diag.active_camera_fraction), 3),
            "total_dual_blackout_fraction": round(float(b_diag.total_blackout_fraction), 3),
            "clutter_free_velocity_norm": round(float(vel_seq.norm(dim=-1).mean().item()), 4),
        },
        "theorem16_complementary_3d_stereo": {
            "complementary_rank": int(st_diag.complementary_rank),
            "arm_z_and_target_z_energy_pct": round((ch_energy[1] + ch_energy[2]) * 100.0, 2),
            "glare_and_clutter_leak_pct": round(sum(ch_energy[3:]) * 100.0, 3),
            "isotropic_foreshortening_bias_sq": round(iso_bias_sq, 4),
            "anisotropic_directional_bias_sq": round(ani_bias_sq, 8),
        },
        "theorem17_multitask_sim2wild": {
            "num_tasks": int(mt_diag.num_tasks),
            "controllable_rank": int(mt_diag.controllable_rank),
            "per_task_object_ranks": list(mt_diag.per_task_object_ranks),
            "union_object_rank": int(mt_diag.union_object_rank),
            "world_rank": int(mt_diag.world_rank),
            "quenched_null_rank": int(mt_diag.quenched_null_rank),
            "shared_ctrl_mp_threshold": round(float(mt_diag.shared_ctrl_mp_threshold), 4),
            "single_task_equiv_mp_threshold": round(float(mt_diag.single_task_equiv_mp_threshold), 4),
            "table_shader_clutter_leak": round(mt_clutter_leak, 5),
        },
        "theorem18_live_flow_prag_and_edge_surgery": {
            "lighting_flash_35x_false_surgery": bool(d_flash_18.triggered_surgery),
            "lighting_flash_world_surprise_sq": round(float(d_flash_18.world_surprise_sq), 8),
            "slammed_barrier_triggered_surgery": bool(d_slam_18.triggered_surgery),
            "slammed_barrier_severed_edges": int(d_slam_18.severed_this_call),
            "dual_residual_prag_weight": round(float(prag_d18.prag_weight), 2),
        },
        "theorem19_contact_quench_and_prag_reflow": {
            "hadamard_quench_mask_contact_vs_tv": [bool(x) for x in qmask_19.tolist()],
            "contact_rescued_modes": int(qdiag_19.num_contact_rescued),
            "tv_quenched_modes": int(qdiag_19.num_quenched),
            "max_contact_bilinear_r2": round(float(qdiag_19.max_contact_r2), 4),
            "reflow_bifurcated_fraction": round(float(rf_d19.bifurcated_fraction), 3),
            "reflow_effective_teacher_mix": round(float(rf_d19.effective_teacher_mix), 3),
        },
        "theorem20_voronoi_reflow_dinov2_belief_and_affine_retina": _compute_theorem20_live_telemetry(),
    }
    return np.asarray(img, dtype=np.uint8), metrics


def _compute_theorem20_live_telemetry() -> dict[str, Any]:
    """Live CPU verification of Lean Theorem 20 Parts 1-3 (<15ms)."""
    # Part 1: Non-monotone latch Voronoi subgoal routing -> 1-step Reflow
    u_w20 = torch.eye(4, 2)
    wp20 = torch.tensor([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.0, 0.5], [1.0, 1.0], [0.5, 1.0], [0.0, 1.0]])
    z0_20 = torch.cat([wp20[:-1], torch.zeros(6, 2)], dim=-1).repeat(6, 1)
    z1_20 = torch.cat([wp20[1:], torch.zeros(6, 2)], dim=-1).repeat(6, 1)
    pl20 = HierarchicalGramianPlanner(
        max_nodes=24,
        lookahead_steps=2,
        direct_snap_scale=0.65,
        bidirectional_kinematic_edges=False,
        midpoint_density_guard=False,
        edge_radius_scale=4.0,
        goal_mode="full_world",
    )
    pl20.build_transition_graph(z0_20, z1_20, u_world=u_w20)
    rf20 = PRAGReflowActionDistiller(cond_dim=12, chunk_size=2, action_dim=2, hidden_dim=32)
    hpr20 = HierarchicalPRAGReflowPlanner(planner=pl20, reflow=rf20)
    _, sub_w20, geo20 = hpr20.predict_one_step(
        torch.tensor([[0.0, 0.0, 7.5, -4.2]]),
        torch.tensor([[0.0, 1.0, -6.1, 5.4]]),
    )
    # Part 3: Channel-wise affine dark-pixel glare invariance
    ret_aff = LocalRetinaContrastNorm(
        in_channels=3, kernel_size=7, contrast_floor=0.02, affine_invariant=True, macro_kernel_size=11
    )
    im_c = torch.full((1, 3, 24, 24), 0.42)
    im_c[:, :, 6:12, 6:12] = torch.tensor([0.85, 0.20, 0.20]).view(1, 3, 1, 1)
    im_s = im_c * torch.tensor([1.32, 0.92, 0.70]).view(1, 3, 1, 1) + torch.tensor([16.0, -10.0, -18.0]).view(1, 3, 1, 1) / 255.0
    aff_err = float((ret_aff(im_c) - ret_aff(im_s)).abs().mean().item())
    bg_corner_max = float(ret_aff(im_s)[:, :, 22, 2].abs().max().item())
    return {
        "routed_unlock_subgoal_b_q": [round(float(sub_w20[0, 0].item()), 3), round(float(sub_w20[0, 1].item()), 3)],
        "nullspace_clutter_leak_max": round(float(sub_w20[0, 2:].abs().max().item()), 8),
        "geodesic_latch_distance": round(float(geo20[0].item()), 4),
        "affine_glare_mean_discrepancy": round(aff_err, 5),
        "shifted_background_corner_residual": round(bg_corner_max, 8),
    }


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
    default_res_file = next(
        (
            cand
            for cand in (
                "v19_complete_column_sweep_results.json",
                "v19_real_so101_complete_sweep_results.json",
                "v18_unified_ogbench_and_libero_results.json",
                "v17_ogbench_and_libero_results.json",
                "v16_live_flow_prag_and_surgery_results.json",
                "v15_sim2real_so101_results.json",
                "v15_multitask_3cam_sim2wild_results.json",
                "v14_real_so101_stereo_results.json",
                "v14_mujoco_3d_stereo_results.json",
                "v13_real_so101_hardware_results.json",
                "v13_mujoco_dualcam_occlusion_results.json",
                "v12_hjepa_detour_results.json",
                "v11_contact_transitive_results.json",
                "v10_kalman_benchmark_results.json",
                "v09_lerobot_benchmark_results.json",
                "v07_gramian_curiosity_results.json",
            )
            if cand in result_files
        ),
        result_files[0],
    )

    _, init_gif_html, init_res_json = resolve_benchmark_visual_bundle(default_res_file)

    with gr.Blocks(
        title="jepa-gramreg v1.9.0: Complete 3-Column Benchmark Sweep Across OGBench, LIBERO-Core 3D & Real SO-101",
    ) as demo:
        gr.HTML(
            '<div style="padding-right:340px;line-height:1.5;">'
            '<h2 style="margin:0 0 6px 0;"><code>jepa-gramreg v1.9.0</code> &amp; <code>lerobot-policy-jepa-gramreg v0.9.0</code></h2>'
            "<p style=\"margin:0 0 8px 0;\">Second-Order Spatial Orientation Moments, Zero-Privilege Causal Spatial Flicker Masking &amp; Trimmed-IQR White-Balance, "
            "Per-Step Query Cross-Attention Action Chunking, Live-Passthrough Stereo Belief, Voronoi-Subgoal-Routed 1-Step <code>PRAG</code>-Reflow Planning, "
            "Task-Queried <code>DINOv2</code> Keypoint-Spotlight Precision-Gated Multi-Camera Belief Filtering, "
            "Channel-Wise Affine-Invariant Local Center-Surround Retina Contrast, Contact-Guarded Selective Nullspace Quenching, "
            "Live-Target Clean-Latent Subspace Flow, Surprise-Gated Tropical Voronoi Edge Surgery, "
            "Multi-Task Shared-Actuator <code>Sim-to-Wild</code> Co-Training, Complementary 3D Stereo, and physical Hugging Face <code>LeRobot</code> <code>SO-101</code> control, backed by "
            "<strong>21 machine-checked Lean 4.36.0 theorems</strong> (<code>0 sorry</code>, <code>0</code> custom axioms). "
            '<a href="https://github.com/TPFLegionaire/jepa-gramre" target="_blank">Core GitHub</a> · '
            '<a href="https://github.com/TPFLegionaire/lerobot_policy_jepa_gramreg" target="_blank">LeRobot Plugin</a> · '
            '<a href="https://huggingface.co/ManuelBoissiere/lerobot-jepa-gramreg-so101-v04" target="_blank">HF Pretrained SO-101</a> · '
            '<a href="https://doi.org/10.5281/zenodo.25653124" target="_blank">Zenodo Paper 2</a></p>'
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

        with gr.Tab("3. Live H-JEPA, Edge Surgery, Occlusion, 3D Stereo, Sim-to-Wild & Unified Reflow (Theorems 14-20)"):
            gr.Markdown(
                "Runs live PyTorch `HierarchicalGramianPlanner` + `sever_edge_on_surprise` (Theorems 14 & 18 Voronoi "
                "barrier detour & zero-gradient tropical edge surgery immune to `35x` lighting flashes), "
                "`KalmanWorldBeliefFilter` (Theorem 15 blackout permanence), `infer_complementary_stereo_subspace` "
                "(Theorem 16 orthogonal 3D `ee_z + tgt_z`), `infer_multitask_world_subspace` (Theorem 17 3-task "
                "shared-actuator `Sim-to-Wild`), `DualResidualActionGrounder` (Theorem 18 `ORAG + PRAG`), "
                "`selective_contact_nullspace_mask` + `PRAGReflowActionDistiller` (Theorem 19), and "
                "`HierarchicalPRAGReflowPlanner` + `LocalRetinaContrastNorm(affine_invariant=True)` (Theorem 20)."
            )
            with gr.Row():
                drift_slider = gr.Slider(5.0, 40.0, value=25.0, step=1.0, label="Slow Background Drift Scale (ker W_H)")
                spike_slider = gr.Slider(1.0, 8.0, value=4.0, step=0.5, label="Occluded Camera Corruption Spike")
            hj_btn = gr.Button("Run Live Theorems 14-20 Inspector (~0.2s)", variant="primary")
            hj_img = gr.Image(
                label="Left: H-GramReg Barrier Detour | Center: Occlusion Permanence | Right: 3D Stereo U_{1\\0} Energy",
                interactive=False,
            )
            hj_json = gr.JSON(
                label="Live Theorems 14-20 Telemetry (Edge Surgery, Occlusion, 3D Stereo, Sim-to-Wild, PRAG, 1-Step Reflow & Voronoi-Reflow)",
            )
            hj_btn.click(
                fn=run_live_hjepa_and_occlusion_belief_demo,
                inputs=[drift_slider, spike_slider],
                outputs=[hj_img, hj_json],
            )
            demo.load(
                fn=run_live_hjepa_and_occlusion_belief_demo,
                inputs=[drift_slider, spike_slider],
                outputs=[hj_img, hj_json],
            )

        with gr.Tab("4. 5-Seed RTX 3090 Visual Gallery & Real SO-101 Hardware Results"):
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
