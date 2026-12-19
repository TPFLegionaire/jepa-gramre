"""Interactive Gradio / Hugging Face Space application for `jepa-gramreg` v0.5.0.

Allows researchers to:
  1. Render live video-distracted 3D MuJoCo (`dm_control: cartpole-balance`, `reacher-easy`)
     or 2D rigid-body `pymunk` `PushT` frames with >90% uncontrollable background clutter.
  2. Run `DINOv2ControlAdapter` (`vit_small_patch14_dinov2.lvd142m`, `Apache-2.0`) and compare
     `SpatialSoftmax` + spotlight-attended sub-patch readout against standard `1x1 AvgPool`.
  3. Inspect live Controllability-Gramian (`SupplyCoupledBalancedGramReg`) singular spectra
     versus isotropic `SIGReg` (`Sigma_z = I_D`) under shifted-background goal images.
  4. Browse reproducible 5-seed (`11, 23, 37, 53, 71`) benchmark metrics and rollout GIFs.

Run locally:
    python app/gradio_space_app.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_gramreg import (
    DINOv2ControlAdapter,
    SupplyCoupledBalancedGramReg,
    compute_gramian_spectrum_fast,
    estimate_linear_dynamics_ridge,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_V05_PATH = REPO_ROOT / "results" / "v05_dinov2_benchmark_results.json"
DEFAULT_RES = 140  # 10x10 DINOv2-S/14 patch grid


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
    if env_name in ("dm_control: cartpole-balance", "dm_control: reacher-easy"):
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

    # Fallback / 2D rigid-body PushT frame renderer (PIL)
    from PIL import Image, ImageDraw

    canvas = Image.fromarray(bg.copy(), mode="RGB")
    draw = ImageDraw.Draw(canvas)
    cx, cy = res * 0.52, res * 0.50
    ang = float(tilt_or_angle)
    ca, sa = math.cos(ang), math.sin(ang)

    def _rot_pts(pts: list[tuple[float, float]], ox: float, oy: float, c: float, s: float) -> list[tuple[float, float]]:
        return [(ox + x * c - y * s, oy + x * s + y * c) for x, y in pts]

    s = res / 140.0
    stem = [(-7 * s, -4 * s), (7 * s, -4 * s), (7 * s, 22 * s), (-7 * s, 22 * s)]
    bar = [(-20 * s, -16 * s), (20 * s, -16 * s), (20 * s, -4 * s), (-20 * s, -4 * s)]
    # Goal outline at center (angle 0)
    draw.polygon(_rot_pts(bar, res * 0.5, res * 0.5, 1.0, 0.0), outline=(34, 197, 94), width=2)
    draw.polygon(_rot_pts(stem, res * 0.5, res * 0.5, 1.0, 0.0), outline=(34, 197, 94), width=2)
    # Rigid T-block
    draw.polygon(_rot_pts(bar, cx, cy, ca, sa), fill=(37, 99, 235), outline=(255, 255, 255))
    draw.polygon(_rot_pts(stem, cx, cy, ca, sa), fill=(37, 99, 235), outline=(255, 255, 255))
    # Kinematic red circular pusher
    px, py = cx - 22 * s, cy + 12 * s
    r_p = 7 * s
    draw.ellipse((px - r_p, py - r_p, px + r_p, py + r_p), fill=(239, 68, 68), outline=(255, 255, 255))
    arr = np.asarray(canvas, dtype=np.uint8).copy()
    fg_approx = (np.abs(arr.astype(np.int16) - bg.astype(np.int16)).sum(axis=-1) > 15)
    bg_pct = (1.0 - float(fg_approx.mean())) * 100.0
    return arr, bg_pct


def compute_attention_overlay_and_gramian_summary(
    rgb_u8: np.ndarray,
    adapter: DINOv2ControlAdapter,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute max-keypoint SpatialSoftmax overlay and synthetic vs controllable Gramian diagnostics."""
    from PIL import Image

    device = next(adapter.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(rgb_u8).copy()).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
    with torch.no_grad():
        toks = adapter.extract_tokens(x)
        h_pre, attn, hw = adapter.adapter.encode_pre_projector_with_attention(toks)
        z_pos = adapter.adapter.projector(h_pre)

    # Max attention across keypoints -> [H_grid, W_grid] heatmap upsampled to [H, W]
    heat_grid = attn[0].amax(dim=0).reshape(hw[0], hw[1]).detach().cpu().numpy()
    heat_norm = (heat_grid - heat_grid.min()) / max(float(heat_grid.max() - heat_grid.min()), 1.0e-6)
    heat_img = Image.fromarray((heat_norm * 255.0).astype(np.uint8)).resize(
        (rgb_u8.shape[1], rgb_u8.shape[0]), resample=Image.Resampling.BILINEAR
    )
    h_u8 = np.asarray(heat_img, dtype=np.float32) / 255.0

    # Blend warm spotlight overlay over darkened RGB frame
    overlay = rgb_u8.astype(np.float32) * (0.35 + 0.65 * h_u8[:, :, None])
    overlay[:, :, 0] = np.clip(overlay[:, :, 0] + 145.0 * (h_u8 ** 1.5), 0.0, 255.0)
    overlay[:, :, 1] = np.clip(overlay[:, :, 1] + 55.0 * (h_u8 ** 2.0), 0.0, 255.0)

    # Contrast against a 6D plant with 2 controllable modes + 4 uncontrollable distractor modes (W_H = 0)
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
    gram_reg = SupplyCoupledBalancedGramReg(horizon=5, nullspace_weight=0.60, supply_weight=0.35)
    _, gram_logs = gram_reg(z_syn.float(), a_syn.float(), z_next_syn.float(), return_diagnostics=True)

    summary = {
        "patch_grid": f"{hw[0]}x{hw[1]} ({hw[0] * hw[1]} spatial patches, 1 CLS stripped)",
        "control_latent_norm": round(float(z_pos.norm().item()), 4),
        "gramian_eigenvalues_desc": [round(float(v), 5) for v in reversed(eig_g.tolist())],
        "sigreg_isotropic_target": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "dynamics_fit_r2": round(float(r2_dyn), 4),
        "gramian_effective_rank": round(float(gram_logs.gramreg_diag.effective_rank), 3),
        "controllable_rank": int(gram_logs.gramreg_diag.controllable_rank),
    }
    return overlay.astype(np.uint8), summary


def load_cached_v05_results() -> dict[str, Any]:
    """Load `results/v05_dinov2_benchmark_results.json` if present."""
    if RESULTS_V05_PATH.exists():
        return json.loads(RESULTS_V05_PATH.read_text(encoding="utf-8"))
    return {"status": "Run `python benchmarks/v05_dinov2_community_benchmarks.py` to populate 5-seed metrics."}


_CACHED_ADAPTER: DINOv2ControlAdapter | None = None


def _get_or_load_dinov2_adapter(accept_license: bool, use_pretrained: bool = True) -> DINOv2ControlAdapter:
    global _CACHED_ADAPTER
    if not accept_license:
        raise PermissionError(
            "Check 'Accept Meta DINOv2 Apache-2.0 upstream checkpoint license' before loading pretrained weights."
        )
    if _CACHED_ADAPTER is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _CACHED_ADAPTER = DINOv2ControlAdapter.from_pretrained(
            "vit_small_patch14_dinov2.lvd142m",
            upstream_license="Apache-2.0",
            accept_upstream_license=True,
            pretrained=use_pretrained,
            unfreeze_last_n_blocks=0,
            latent_dim=4,
        ).to(device).eval()
    return _CACHED_ADAPTER


def build_gradio_blocks() -> Any:
    """Construct the Gradio Blocks UI (callable without starting an HTTP server)."""
    import gradio as gr

    with gr.Blocks(title="jepa-gramreg v0.5.0 — Controllability-Gramian DINOv2 World Model Explorer") as demo:
        gr.Markdown(
            "## `jepa-gramreg` v0.5.0 — Pretrained `DINOv2-S/14` Control Under >90% Video Distractors\n"
            "Compare **spatial keypoint + sub-patch value readout + `SupplyCoupledBalancedGramReg`** against "
            "isotropic `SIGReg` (`Sigma_z = I_D`) on 3D MuJoCo `dm_control` and 2D rigid-body `PushT`."
        )

        with gr.Tab("Live DINOv2 Keypoint & Gramian Inspector"):
            with gr.Row():
                env_choice = gr.Dropdown(
                    choices=[
                        "dm_control: cartpole-balance",
                        "dm_control: reacher-easy",
                        "pymunk: PushT rigid-body",
                    ],
                    value="dm_control: cartpole-balance",
                    label="Community Benchmark Environment",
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
                raw_img = gr.Image(label="Distracted Camera Input (>90% Uncontrollable Pixels)")
                attn_img = gr.Image(label="DINOv2 SpatialSoftmax Keypoint Spotlight Overlay")
            diag_json = gr.JSON(label="Controllability-Gramian Spectrum vs Isotropic SIGReg Target")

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

        with gr.Tab("5-Seed RTX 3090 Benchmark Results (v0.5.0)"):
            gr.JSON(value=load_cached_v05_results(), label="results/v05_dinov2_benchmark_results.json")

    return demo


def main() -> None:
    demo = build_gradio_blocks()
    demo.launch()


if __name__ == "__main__":
    main()
