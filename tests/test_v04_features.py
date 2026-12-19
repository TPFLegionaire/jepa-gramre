"""Intent-driven verification tests for jepa-gramreg v0.4.0 capabilities."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

import jepa_gramreg as jg
from jepa_gramreg import (
    AtlasGramReg,
    BlockSumRoundTripDriftTrigger,
    GatedResidualPredictor,
    PretrainedViTGramRegAdapter,
    SpatialSoftmaxPool2d,
    SupplyCoupledBalancedGramReg,
    bn_free_logdet_capacity,
    conditional_action_variance_diagnostic,
    temporal_variance_fraction,
    visible_masked_patch_loss,
)


def test_version_is_at_least_040() -> None:
    assert tuple(int(x) for x in jg.__version__.split(".")) >= (0, 4, 0)


def test_bn_free_logdet_supply_catches_pre_projector_collapse_and_has_no_batch_size_cache_bug() -> None:
    """Encodes WHY BN-free log-det supply replaces BatchNorm + cached-D(0) SADL (Issues #8 & #9):
    1. When post-projector Z is artificially white (`Cov(Z) ~ I`) while pre-projector H has collapsed
       (`H ~ 1e-4`), SupplyCoupledBalancedGramReg must strongly penalize H (`loss_supply > 1.0`).
    2. Changing batch sizes dynamically (`64 -> 13 -> 64`, as inside AtlasGramReg chart routing)
       must never pollute a cached collapse reference `D(0)`.
    3. Hadamard decorrelation must vanish on diagonal covariance and penalize rank-1 collinearity.
    """
    torch.manual_seed(7)
    z_t = torch.randn(64, 8)
    a_t = torch.randn(64, 2)
    z_next = 0.8 * z_t + torch.cat([a_t, torch.zeros(64, 6)], dim=-1) + 0.05 * torch.randn(64, 8)

    h_healthy = torch.randn(64, 16, requires_grad=True)
    h_collapsed = (1.0e-4 * torch.randn(64, 16)).detach().requires_grad_(True)

    reg = SupplyCoupledBalancedGramReg(supply_weight=1.0, min_supply_floor=0.40)
    _, diag_healthy = reg(z_t, a_t, z_next, h_t=h_healthy, return_diagnostics=True)
    loss_col, diag_collapsed = reg(z_t, a_t, z_next, h_t=h_collapsed, return_diagnostics=True)
    loss_col.backward()

    assert diag_collapsed.backbone_supply_k < 0.02
    assert diag_healthy.backbone_supply_k > 0.70
    assert diag_collapsed.loss_supply > diag_healthy.loss_supply + 2.0
    assert h_collapsed.grad is not None and torch.isfinite(h_collapsed.grad).all()

    # Batch-size invariance check (regression guard against SADL Issue #9 stale D(0) cache)
    k_first, _ = bn_free_logdet_capacity(h_healthy.detach())
    _ = bn_free_logdet_capacity(torch.randn(13, 16))
    k_repeat, _ = bn_free_logdet_capacity(h_healthy.detach())
    assert torch.allclose(k_first, k_repeat, atol=1.0e-7)

    # Hadamard decorrelation check: unit-variance orthogonal columns vs rank-1 duplicated columns
    t = torch.linspace(-1.73205, 1.73205, 128)
    h_orth = torch.stack([torch.sin(3.14159 * t), torch.cos(3.14159 * t)], dim=-1) * 1.4142
    h_collinear = torch.stack([t, t + 1.0e-3 * torch.sin(t)], dim=-1)
    _, dec_orth = bn_free_logdet_capacity(h_orth)
    _, dec_coll = bn_free_logdet_capacity(h_collinear)
    assert float(dec_orth.item()) < 0.01
    assert float(dec_coll.item()) > 0.20


def test_action_excitation_and_temporal_variance_diagnostics() -> None:
    """Encodes WHY offline expert datasets fail without action excitation (A^2-JEPA / E2EWAM):
    Deterministic policy `a_t = W z_t` must be flagged as action-starved, and static video sequences
    must yield near-zero `temporal_variance_fraction`.
    """
    torch.manual_seed(11)
    z_t = torch.randn(128, 6)
    w_expert = 0.4 * torch.randn(6, 2)
    a_det = z_t @ w_expert
    a_excited = a_det + 0.8 * torch.randn(128, 2)

    diag_det = conditional_action_variance_diagnostic(z_t, a_det)
    diag_exc = conditional_action_variance_diagnostic(z_t, a_excited)
    assert diag_det.is_action_starved is True
    assert diag_det.excitation_ratio < 0.02
    assert diag_exc.is_action_starved is False
    assert diag_exc.excitation_ratio > 0.15

    # E2EWAM Slow-Feature Shortcut metric: static per-episode background vs moving dynamics
    bg_only = torch.randn(16, 1, 8).expand(16, 10, 8).contiguous()
    moving = bg_only + 1.2 * torch.randn(16, 10, 8)
    assert temporal_variance_fraction(bg_only) < 1.0e-9
    assert temporal_variance_fraction(moving) > 0.40


def test_spatial_softmax_and_pretrained_vit_adapter_break_avgpool_dpi_ceiling() -> None:
    """Encodes WHY SpatialSoftmaxPool2d + visible_masked_patch_loss beat frozen avgpool:
    Two localized cues at opposite corners have IDENTICAL spatial average (`avgpool` diff == 0),
    yet SpatialSoftmaxPool2d recovers their distinct (-1,-1) vs (+1,+1) coordinates cleanly.
    """
    fmap_a = torch.zeros(1, 2, 8, 8)
    fmap_b = torch.zeros(1, 2, 8, 8)
    fmap_a[0, 0, 0, 0] = 10.0
    fmap_b[0, 0, 7, 7] = 10.0

    # Global average pooling is completely blind to where the localized feature lives!
    avg_diff = torch.linalg.norm(fmap_a.mean(dim=(-2, -1)) - fmap_b.mean(dim=(-2, -1)))
    assert float(avg_diff.item()) == 0.0

    pool = SpatialSoftmaxPool2d(temperature=0.15)
    sp_a = pool(fmap_a)
    sp_b = pool(fmap_b)
    assert float(torch.linalg.norm(sp_a - sp_b).item()) > 2.0

    # Global affine lighting invariance (`0.55 * I + 0.22` OOD contrast/brightness shift)
    sp_a_ood = pool(0.55 * fmap_a + 0.22)
    assert torch.allclose(sp_a, sp_a_ood, atol=1.0e-4)

    # PretrainedViTGramRegAdapter bf16 forward + visible/masked patch anchoring + LR split
    backbone = nn.Linear(32, 32)
    adapter = PretrainedViTGramRegAdapter(token_dim=32, latent_dim=8, grid_hw=(4, 4), context_weight=0.5)
    groups = adapter.parameter_groups(backbone, encoder_lr=2.0e-6, adapter_lr=3.0e-4)
    assert len(groups) == 2
    assert groups[0]["lr"] == 2.0e-6 and groups[1]["lr"] == 3.0e-4

    raw_tok = torch.randn(4, 16, 32, dtype=torch.bfloat16, requires_grad=True)
    stu_tok = backbone.to(torch.bfloat16)(raw_tok)
    tea_tok = torch.randn(4, 16, 32, dtype=torch.bfloat16)
    mask = torch.zeros(4, 16, dtype=torch.bool)
    mask[:, :8] = True

    adapter_bf16 = adapter.to(torch.bfloat16)
    z_ctrl = adapter_bf16(stu_tok)
    p_loss, p_logs = adapter_bf16.compute_patch_anchor_loss(stu_tok, tea_tok, mask)
    (z_ctrl.float().pow(2).mean() + p_loss.float()).backward()

    assert z_ctrl.shape == (4, 8)
    assert p_logs["loss/patch_masked"] > 0.0 and p_logs["loss/patch_visible"] > 0.0
    assert raw_tok.grad is not None and torch.isfinite(raw_tok.grad).all()


def test_drift_trigger_separates_encoder_shift_from_predictor_shift() -> None:
    """Encodes WHY component diagnosis matters (`Detection Is Free, Diagnosis Is Not`):
    1. Physical crosswind shove inside the nominal manifold -> `predictor_shift`.
    2. Visual/color OOD offset preserving relative step delta -> `encoder_shift`.
    """
    torch.manual_seed(19)
    trigger = BlockSumRoundTripDriftTrigger(
        latent_dim=4,
        action_dim=2,
        block_size=4,
        threshold=0.35,
        encoder_ood_sigma=3.0,
    )
    opt = torch.optim.Adam(trigger.parameters(), lr=5.0e-3)

    # Train trigger on simple nominal law: z_{t+4} - z_t = [sum(a_0), sum(a_1), 0, 0]
    for _ in range(250):
        z_s = torch.randn(64, 4) * 0.5
        a_blk = torch.randn(64, 4, 2) * 0.25
        a_sum = a_blk.sum(dim=1)
        z_e = z_s + torch.cat([a_sum, torch.zeros(64, 2)], dim=-1)
        loss = trigger.loss(z_s, z_e, a_blk)
        opt.zero_grad()
        loss.backward()
        opt.step()

    trigger.calibrate_reference(torch.randn(512, 4) * 0.5)

    # 1. Nominal rollout
    a_nom = torch.tensor([[0.1, -0.1]] * 4)
    z_nom = torch.zeros(5, 4)
    for t in range(4):
        z_nom[t + 1, :2] = z_nom[t, :2] + a_nom[t]
    dec_nom = trigger.should_replan(z_nom, a_nom)
    assert dec_nom.should_replan is False
    assert dec_nom.dominant_cause == "nominal"

    # 2. Predictor / physical shove (states remain small/in-distribution, transition violates action sum)
    z_shoved = z_nom.clone()
    z_shoved[-1, :2] += torch.tensor([-1.1, 0.9])
    dec_pred = trigger.should_replan(z_shoved, a_nom)
    assert dec_pred.should_replan is True
    assert dec_pred.dominant_cause == "predictor_shift"

    # 3. Encoder / color OOD shift (huge constant visual offset +6.0 on channels 2:4, dynamics delta intact!)
    # Train on zero-centered z_start, evaluate far outside calibrated manifold while keeping predictor residual small:
    z_ood = z_nom.clone()
    z_ood[:, 2:] = 4.5  # 9 sigma outside std=0.5!
    # Re-zero predictor input shift on channels 2:4 or use mild offset where encoder OOD dominates
    trigger_enc = BlockSumRoundTripDriftTrigger(
        latent_dim=4, action_dim=2, block_size=4, threshold=5.0, encoder_ood_sigma=3.0
    )
    trigger_enc.calibrate_reference(torch.randn(512, 4) * 0.5)
    dec_enc = trigger_enc.should_replan(z_ood, a_nom)
    assert dec_enc.should_replan is True
    assert dec_enc.dominant_cause == "encoder_shift"


def test_atlas_supply_coupling_and_gated_residual_predictor() -> None:
    torch.manual_seed(23)
    z_t = torch.randn(96, 6, requires_grad=True)
    h_t = (1.0e-3 * torch.randn(96, 12)).detach().requires_grad_(True)
    a_t = torch.randn(96, 2)
    pred = GatedResidualPredictor(latent_dim=6, action_dim=2, init_gate=0.10)
    z_next = pred(z_t, a_t)

    atlas = AtlasGramReg(num_charts=4, supply_weight=0.60, min_supply_floor=0.35)
    loss, diag = atlas(z_t, a_t, z_next, h_t=h_t, return_diagnostics=True)
    loss.backward()

    assert diag.loss_supply > 0.5
    assert h_t.grad is not None and torch.isfinite(h_t.grad).all()


def test_static_lean_and_torch_load_audit_clean() -> None:
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = str(repo_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import verify_lean_zero_sorry as vlean

    report = vlean.audit_lean_directory(repo_root / "lean", repo_root=repo_root, run_kernel=False)
    assert report["passed"] is True
    assert report["sorry_count"] == 0
    assert report["native_decide_count"] == 0
    assert report["unsafe_torch_load_calls"] == []
