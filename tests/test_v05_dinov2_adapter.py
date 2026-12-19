"""Unit tests for v0.5.0 DINOv2/DINOv3 prefix-token handling and DINOv2ControlAdapter."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import jepa_gramreg as jg
from jepa_gramreg import (
    DINOv2ControlAdapter,
    PretrainedViTGramRegAdapter,
    extract_spatial_patch_tokens,
)


class _MockDINOBackbone(nn.Module):
    """Offline mock mimicking `timm` DINOv2 (`1` CLS + `8x8` patches) or DINOv3 (`1` CLS + `4` reg + `16x16`)."""

    def __init__(self, embed_dim: int = 64, num_prefix_tokens: int = 1, patch_size: int = 14) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_prefix_tokens = num_prefix_tokens
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.prefix = nn.Parameter(torch.randn(1, num_prefix_tokens, embed_dim) * 0.02)
        self.blocks = nn.ModuleList([nn.Linear(embed_dim, embed_dim) for _ in range(4)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)
        pref = self.prefix.expand(x.shape[0], -1, -1).to(dtype=patches.dtype)
        toks = torch.cat([pref, patches], dim=1)
        for blk in self.blocks:
            toks = toks + 0.1 * blk(toks)
        return self.norm(toks)


def test_version_is_at_least_050() -> None:
    assert tuple(int(x) for x in jg.__version__.split(".")) >= (0, 5, 0)


def test_extract_spatial_patch_tokens_strips_cls_and_registers_cleanly() -> None:
    """Encodes WHY prefix stripping is mandatory on real DINOv2/DINOv3 backbones:
    Passing `[CLS] + 4 registers + 256 patches = 261 tokens` into a 2D spatial grid without stripping
    corrupts every patch row/column alignment.
    """
    # DINOv2 at 112x112: 1 CLS + 64 spatial = 65 tokens
    tok_v2 = torch.randn(3, 65, 384)
    sp_v2, hw_v2 = extract_spatial_patch_tokens(tok_v2, num_prefix_tokens=1)
    assert sp_v2.shape == (3, 64, 384)
    assert hw_v2 == (8, 8)

    # DINOv3 at 224x224: 1 CLS + 4 registers + 256 spatial = 261 tokens
    tok_v3 = torch.randn(2, 261, 1024)
    sp_v3, hw_v3 = extract_spatial_patch_tokens(tok_v3, num_prefix_tokens=5)
    assert sp_v3.shape == (2, 256, 1024)
    assert hw_v3 == (16, 16)

    # Misconfigured prefix count must fail loud instead of silently reshaping garbage
    with pytest.raises(ValueError):
        extract_spatial_patch_tokens(tok_v3, num_prefix_tokens=1)


def test_pretrained_vit_adapter_handles_dinov3_register_tokens_and_patch_loss() -> None:
    adapter = PretrainedViTGramRegAdapter(
        token_dim=64,
        latent_dim=4,
        spatial_channels=12,
        num_prefix_tokens=5,
        context_weight=0.50,
    )
    stu = torch.randn(4, 5 + 64, 64, requires_grad=True)
    tea = torch.randn(4, 5 + 64, 64)
    mask = torch.zeros(4, 64, dtype=torch.bool)
    mask[:, :32] = True

    z = adapter(stu)
    p_loss, logs = adapter.compute_patch_anchor_loss(stu, tea, mask)
    (z.pow(2).mean() + p_loss).backward()

    assert z.shape == (4, 4)
    assert logs["loss/patch_masked"] > 0.0 and logs["loss/patch_visible"] > 0.0
    assert stu.grad is not None and torch.isfinite(stu.grad).all()
    # Prefix tokens are stripped before spatial keypoint pooling and patch loss!
    assert float(stu.grad[:, :5, :].abs().max().item()) == 0.0


def test_dinov2_control_adapter_frame_pair_and_license_gate() -> None:
    # Restricted license on custom third-party weights must require explicit opt-in
    with pytest.raises(PermissionError):
        DINOv2ControlAdapter.from_pretrained(
            "custom_nc_vit",
            upstream_license="CC-BY-NC-4.0",
            accept_upstream_license=False,
            pretrained=False,
        )

    mock_bb = _MockDINOBackbone(embed_dim=64, num_prefix_tokens=1, patch_size=14)
    ctrl_adapter = DINOv2ControlAdapter(
        mock_bb,
        token_dim=64,
        latent_dim=4,
        num_prefix_tokens=1,
        spatial_channels=12,
        velocity_scale=4.0,
    )
    img0 = torch.rand(3, 3, 112, 112)
    img1 = torch.rand(3, 3, 112, 112)
    pair6 = torch.cat([img0, img1], dim=1)

    z_single = ctrl_adapter(img0)
    z_pair = ctrl_adapter(pair6)
    assert z_single.shape == (3, 4)
    assert z_pair.shape == (3, 8)


def test_attended_value_readout_distinguishes_subpatch_orientation_while_ignoring_background() -> None:
    """Encodes WHY `attended_value_dim > 0` is essential for 14x14 DINOv2 patches:
    Two images whose foreground object occupies the EXACT same patch cell `(row=3, col=4)` with
    opposite sub-patch tilt angles produce identical `(exp_x, exp_y)` spatial expectations, so a
    coordinate-only readout (`attended_value_dim=0`) loses sub-patch orientation, whereas spotlight
    value pooling recovers the sub-patch feature while rejecting 98% background clutter.
    """
    torch.manual_seed(7)
    ad_coords_only = PretrainedViTGramRegAdapter(
        token_dim=16, latent_dim=4, spatial_channels=4, attended_value_dim=0, num_prefix_tokens=1, softmax_temp=0.05
    )
    ad_with_values = PretrainedViTGramRegAdapter(
        token_dim=16, latent_dim=4, spatial_channels=4, attended_value_dim=4, num_prefix_tokens=1, softmax_temp=0.05
    )

    # Align token_filter key direction to channel 0 (foreground beacon), value_filter to channel 1 (sub-patch tilt)
    with torch.no_grad():
        for ad in (ad_coords_only, ad_with_values):
            ad.token_filter[1].weight.zero_()
            ad.token_filter[1].bias.zero_()
            ad.token_filter[1].weight[:, 0] = 5.0
        assert ad_with_values.value_filter is not None
        ad_with_values.value_filter[1].weight.zero_()
        ad_with_values.value_filter[1].bias.zero_()
        ad_with_values.value_filter[1].weight[0, 1] = 3.0

    # Two 8x8 patch grids (1 CLS + 64 patches) with DIFFERENT random clutter on 63 background patches,
    # and the foreground pole at the SAME patch index 28 with opposite sub-patch tilt (+1.5 vs -1.5 in dim 1)
    tok_left = torch.randn(1, 65, 16) * 0.1
    tok_right = torch.randn(1, 65, 16) * 0.1
    tok_left[0, 1 + 28, 0] = 8.0
    tok_right[0, 1 + 28, 0] = 8.0
    tok_left[0, 1 + 28, 1] = -2.5
    tok_right[0, 1 + 28, 1] = +2.5

    h_coord_l = ad_coords_only.encode_pre_projector(tok_left)
    h_coord_r = ad_coords_only.encode_pre_projector(tok_right)
    h_val_l, attn_l, hw = ad_with_values.encode_pre_projector_with_attention(tok_left)
    h_val_r, _, _ = ad_with_values.encode_pre_projector_with_attention(tok_right)

    assert hw == (8, 8)
    assert float(attn_l[0, 0, 28].item()) > 0.90  # Spotlight locks onto foreground patch 28
    # Coordinate-only readout cannot separate opposite sub-patch tilts at the same patch index:
    assert float((h_coord_r[:, :8] - h_coord_l[:, :8]).abs().max().item()) < 0.05
    # Attended-value readout cleanly separates the sub-patch tilt (+ vs -):
    assert float((h_val_r - h_val_l).abs().max().item()) > 0.50


def test_gradio_space_app_helpers_separate_controllable_from_nullspace_modes() -> None:
    """Smoke-tests `app/gradio_space_app.py` offline (mock backbone) and verifies WHY the Gramian
    inspector distinguishes 2 controllable modes from 4 uncontrollable distractor modes (unlike SIGReg).
    """
    import importlib.util
    from pathlib import Path
    import pytest

    pytest.importorskip("PIL")

    app_path = Path(__file__).resolve().parents[1] / "app" / "gradio_space_app.py"
    spec = importlib.util.spec_from_file_location("gradio_space_app", app_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rgb, bg_pct = mod.render_environment_frame("pymunk: PushT rigid-body", scene_id=3, phase=0.8, tilt_or_angle=0.2, res=112)
    assert rgb.shape == (112, 112, 3) and rgb.dtype.name == "uint8"
    assert bg_pct > 70.0

    mock_bb = _MockDINOBackbone(embed_dim=64, num_prefix_tokens=1, patch_size=14)
    ctrl_ad = DINOv2ControlAdapter(mock_bb, token_dim=64, latent_dim=4, spatial_channels=6, attended_value_dim=4)
    overlay, diag = mod.compute_attention_overlay_and_gramian_summary(rgb, ctrl_ad)

    assert overlay.shape == (112, 112, 3)
    eigs = diag["gramian_eigenvalues_desc"]
    assert len(eigs) == 6
    # Top 2 modes are genuinely controllable (>0.15); bottom 4 distractor modes are near zero (<0.01)
    assert eigs[0] > 0.15 and eigs[1] > 0.15
    assert max(eigs[2:]) < 0.01


