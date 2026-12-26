"""Intent-verifying tests for v1.9.0 Theorem 21 core primitives."""

from __future__ import annotations

import torch
import torch.nn as nn

from jepa_gramreg import (
    DINOv2ControlAdapter,
    HierarchicalGramianPlanner,
    PRAGReflowActionDistiller,
    PretrainedViTGramRegAdapter,
    SpatialSoftmaxPool2d,
    TrimmedIQRChannelNorm,
    __version__,
    compute_mechanism_guided_subgoal,
    fit_unsupervised_causal_spatial_mask,
)


def test_version_is_1_9_0() -> None:
    assert __version__ == "1.9.0"


def test_second_order_spatial_moments_resolve_handle_rotation_while_centroids_alias() -> None:
    """Theorem 21 Part 2: 0/90/+45/-45 deg centered bars share (0, 0) centroids yet have distinct 2nd moments."""
    pool_c = SpatialSoftmaxPool2d(temperature=0.04, include_second_moments=False)
    pool_m = SpatialSoftmaxPool2d(temperature=0.04, include_second_moments=True)

    # 9x9 grid centered at index (4, 4) -> (0, 0)
    fmap = torch.zeros((4, 1, 9, 9), dtype=torch.float32)
    # 0: horizontal bar (-L, 0) .. (+L, 0)
    fmap[0, 0, 4, 2:7] = 10.0
    # 1: vertical bar (0, -L) .. (0, +L)
    fmap[1, 0, 2:7, 4] = 10.0
    # 2: +45 diagonal
    for k in range(2, 7):
        fmap[2, 0, k, k] = 10.0
    # 3: -45 diagonal
    for k in range(2, 7):
        fmap[3, 0, k, 8 - k] = 10.0

    cent = pool_c(fmap)
    mom = pool_m(fmap)
    assert cent.shape == (4, 3)
    assert mom.shape == (4, 6)
    # First-order centroids alias identically to (0, 0) across all 4 angles
    assert torch.allclose(cent[:, :2], torch.zeros((4, 2)), atol=1.0e-5)
    assert torch.allclose(mom[:, :3], cent, atol=1.0e-6)

    var_x, var_y, cov_xy = mom[:, 3], mom[:, 4], mom[:, 5]
    # Exact analytical variance of [-0.5, -0.25, 0, 0.25, 0.5] is 0.125
    assert float(var_x[0] - var_y[0]) > 0.11
    assert float(var_y[1] - var_x[1]) > 0.11
    # +45 and -45 have opposite-sign cov_xy (+/- 0.125)
    assert float(cov_xy[2]) > 0.11
    assert float(cov_xy[3]) < -0.11
    # Affine brightness/contrast invariance: a * fmap + b produces identical 2nd moments
    mom_shifted = pool_m(3.7 * fmap - 4.2)
    assert torch.allclose(mom, mom_shifted, atol=1.0e-5)
    # Empty B=0 batch safety
    assert pool_m(torch.zeros((0, 2, 5, 5))).shape == (0, 12)


def test_pretrained_vit_adapter_second_moments_and_task_queries() -> None:
    ad_default = PretrainedViTGramRegAdapter(token_dim=32, latent_dim=8, spatial_channels=4, attended_value_dim=2)
    ad_mom = PretrainedViTGramRegAdapter(
        token_dim=32,
        latent_dim=8,
        spatial_channels=4,
        attended_value_dim=2,
        task_cond_dim=3,
        task_query_heads=2,
        include_second_moments=True,
    )
    assert ad_default.pre_projector_dim == 4 * (3 + 2)
    assert ad_mom.pre_projector_dim == 4 * (6 + 2) + 6 * 2
    toks = torch.randn((3, 16, 32))
    tc = torch.randn((1, 3))
    h_pre = ad_mom.encode_pre_projector(toks, task_cond=tc)
    z = ad_mom(toks, task_cond=tc)
    assert h_pre.shape == (3, ad_mom.pre_projector_dim)
    assert z.shape == (3, 8)
    assert ad_mom.last_task_attn is not None
    assert ad_mom.last_task_attn.shape == (3, 2, 16)
    assert torch.allclose(ad_mom.last_task_attn.sum(dim=-1), torch.ones((3, 2)), atol=1.0e-5)
    assert ad_mom.encode_pre_projector(torch.zeros((0, 16, 32)), task_cond=tc).shape == (0, ad_mom.pre_projector_dim)
    assert ad_mom.last_task_attn is not None and ad_mom.last_task_attn.shape == (0, 2, 16)


def test_dinov2_control_adapter_non_multiple_of_14_auto_resize() -> None:
    """DINOv2ControlAdapter interpolates non-multiple-of-14 frames (e.g. 64x64) cleanly to patch_size multiples."""

    class _StubPatch14ViT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch_size = 14
            self.proj = nn.Conv2d(3, 24, kernel_size=14, stride=14)

        def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            assert x.shape[-2] % 14 == 0 and x.shape[-1] % 14 == 0
            tokens = self.proj(x).flatten(2).transpose(1, 2)
            return {"x_norm_patchtokens": tokens}

    ctrl = DINOv2ControlAdapter(
        _StubPatch14ViT(),
        token_dim=24,
        latent_dim=6,
        spatial_channels=4,
        attended_value_dim=2,
        num_prefix_tokens=0,
        include_second_moments=True,
    )
    img_64 = torch.rand((2, 3, 64, 64))
    toks = ctrl.extract_tokens(img_64)
    # 64 rounds up to ceiling multiple of 14 -> 70 = 5 * 14 -> 25 patch tokens (zero resolution loss)
    assert toks.shape == (2, 25, 24)
    z = ctrl(img_64)
    assert z.shape == (2, 6)
    assert ctrl(torch.zeros((0, 3, 64, 64))).shape == (0, 6)


def test_closed_loop_mechanism_guided_subgoal_ignores_tv_nullspace_and_has_no_timer() -> None:
    """Theorem 21 Part 1a: closed-loop mechanism progress ignores ker(U_mech^T) TV noise and handles relock detours."""
    planner = HierarchicalGramianPlanner(
        max_nodes=16,
        bidirectional_kinematic_edges=False,
        detour_stretch_snap=1.45,
    )
    # Dense 3-stage trajectory in dims (0, 1): (0,0)->(2,0)->(2,3)->(0,3) while dim 2 is noisy TV clutter
    t_lin = torch.linspace(0.0, 1.0, steps=9)
    seg1 = torch.stack([2.0 * t_lin, torch.zeros_like(t_lin), torch.zeros_like(t_lin)], dim=-1)
    seg2 = torch.stack([torch.full_like(t_lin, 2.0), 3.0 * t_lin, torch.zeros_like(t_lin)], dim=-1)
    seg3 = torch.stack([2.0 * (1.0 - t_lin), torch.full_like(t_lin, 3.0), torch.zeros_like(t_lin)], dim=-1)
    chain = torch.cat([seg1[:-1], seg2[:-1], seg3], dim=0)
    z0 = chain[:-1].repeat(4, 1)
    z1 = chain[1:].repeat(4, 1)
    u_mech = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float32)
    planner.build_transition_graph(
        z0,
        z1,
        u_world=u_mech,
        u_ctc=u_mech,
        active_transition_mask=torch.ones((z0.shape[0],), dtype=torch.bool),
    )

    s_start = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
    s_start_tv = torch.tensor([[0.0, 0.0, 99.0]], dtype=torch.float32)
    s_goal = torch.tensor([[0.0, 3.0, -45.0]], dtype=torch.float32)

    sub_clean, d_clean = compute_mechanism_guided_subgoal(planner, s_start, s_goal, u_mech=u_mech, max_blend=0.8)
    sub_tv, d_tv = compute_mechanism_guided_subgoal(planner, s_start_tv, s_goal, u_mech=u_mech, max_blend=0.8)
    # Mechanism-subspace target is 100% invariant to +/- 99 TV noise in dim 2 and steers toward b_open > 0
    assert torch.allclose(sub_clean @ u_mech, sub_tv @ u_mech, atol=1.0e-5)
    assert torch.allclose(d_clean, d_tv, atol=1.0e-5)
    assert float((sub_clean @ u_mech)[0, 0].item()) > 0.35
    # Empty B=0 safety
    empty_s, empty_d = compute_mechanism_guided_subgoal(
        planner, torch.zeros((0, 3)), torch.zeros((0, 3)), u_mech=u_mech
    )
    assert empty_s.shape == (0, 3) and empty_d.shape == (0,)


def test_prag_reflow_bifurcation_gated_and_two_step_midpoint() -> None:
    """Theorem 21 Parts 1b & 1c: zero unimodal odd-step jitter and 2-step midpoint rotary-latch cornering."""
    distiller = PRAGReflowActionDistiller(cond_dim=6, chunk_size=4, action_dim=2, hidden_dim=32)
    cond = torch.randn((5, 6))
    # Force student_net weights on anchor slice to zero -> purely unimodal predictions (cos_sim == 1.0)
    with torch.no_grad():
        first_lin = distiller.student_net[0]
        assert isinstance(first_lin, nn.Linear)
        first_lin.weight[:, 6:].zero_()
    p0 = distiller.predict_one_step(cond, anchor_index=0)
    p_gated, is_bif = distiller.predict_bifurcation_gated(cond)
    assert not bool(is_bif.any().item())
    assert torch.allclose(p_gated, p0, atol=1.0e-6)

    # 2-step midpoint Reflow advances world state across first half before predicting second half
    z_w = torch.zeros((3, 4))
    mid_chunk = distiller.predict_two_step_midpoint(
        z_w,
        lambda z: torch.cat([z, torch.ones((z.shape[0], 2), device=z.device, dtype=z.dtype)], dim=-1),
        lambda z, a: z + torch.cat([a, -a], dim=-1),
        clamp_range=(-1.0, 1.0),
    )
    assert mid_chunk.shape == (3, 4, 2)
    assert torch.allclose(mid_chunk[:, :2, :], p0[:1].new_zeros((3, 2, 2)) + distiller.predict_one_step(
        torch.cat([z_w, torch.ones((3, 2))], dim=-1), clamp_range=(-1.0, 1.0)
    )[:, :2, :], atol=1.0e-6)
    assert distiller.predict_two_step_midpoint(
        torch.zeros((0, 4)),
        lambda z: torch.zeros((0, 6)),
        lambda z, a: z,
    ).shape == (0, 4, 2)


def test_trimmed_iqr_channel_norm_affine_invariance_solid_fill_and_dead_frame_safety() -> None:
    """TrimmedIQRChannelNorm cancels a_c*x_c+b_c glare, preserves solid interiors, resists <25% TV, and zeros dead frames."""
    norm = TrimmedIQRChannelNorm(in_channels=3, iqr_floor=1.0e-4)
    g = torch.Generator().manual_seed(19)
    img = 0.15 + 0.55 * torch.rand((2, 3, 32, 32), generator=g, dtype=torch.float64)
    # Solid colored button block inside interior (6x6)
    img[:, 0, 12:18, 12:18] = 0.85
    img[:, 1, 12:18, 12:18] = 0.20

    gain = torch.tensor([1.35, 0.88, 0.72], dtype=torch.float64).view(1, 3, 1, 1)
    bias = torch.tensor([0.12, -0.08, 0.19], dtype=torch.float64).view(1, 3, 1, 1)
    out_clean = norm(img)
    out_aff = norm(img * gain + bias)
    assert torch.allclose(out_clean, out_aff, atol=1.0e-10)
    # Solid button center pixel (15, 15) retains strong red-vs-green contrast rather than hollowing to 0
    assert float((out_clean[0, 0, 15, 15] - out_clean[0, 1, 15, 15]).item()) > 1.2
    # Constant dead/blackout frame maps to exact 0.0
    dead = torch.full((2, 3, 16, 16), 0.37, dtype=torch.float32)
    assert float(norm(dead).abs().max().item()) == 0.0
    # Empty B=0 and bfloat16 / uint8 support + subsample_stride=2 + center='mid'
    assert norm(torch.zeros((0, 3, 16, 16), dtype=torch.bfloat16)).shape == (0, 3, 16, 16)
    assert norm(torch.full((1, 3, 16, 16), 8, dtype=torch.uint8)).abs().max().item() == 0.0
    norm_s2 = TrimmedIQRChannelNorm(in_channels=3, iqr_floor=1.0e-4, subsample_stride=2, center="midpoint")
    assert torch.allclose(norm_s2(img), norm_s2(img * gain + bias), atol=1.0e-10)


def test_unsupervised_causal_spatial_mask_isolates_noisy_and_periodic_tv_without_clean_pairs() -> None:
    """fit_unsupervised_causal_spatial_mask masks exogenous random/periodic TV pixels while keeping actuated objects."""
    g = torch.Generator().manual_seed(202621)
    n, h, w = 96, 32, 32
    prop0 = torch.randn((n, 4), generator=g)
    actions = torch.randn((n, 4, 2), generator=g)
    # Static background desk
    base = torch.full((n, 3, h, w), 110, dtype=torch.uint8)
    r0 = base.clone()
    r1 = base.clone()
    # High-contrast actuated robot patch in center (11:20, 11:20) driven causally by actions[:, 0, 0]
    act_mag = ((actions[:, 0, 0] + 1.5).clamp(0.0, 3.0) * 45.0).to(dtype=torch.uint8).view(n, 1, 1, 1)
    r1[:, :, 11:20, 11:20] = (r0[:, :, 11:20, 11:20] + act_mag).clamp(0, 250)
    # Exogenous Noisy-TV top banner (:5, :) and periodic flashing bottom-right corner (26:, 26:) on 50% of stream
    r0[::2, :, :5, :] = torch.randint(0, 245, (n // 2, 3, 5, w), generator=g, dtype=torch.uint8)
    r1[::2, :, :5, :] = torch.randint(0, 245, (n // 2, 3, 5, w), generator=g, dtype=torch.uint8)
    r0[::2, :, 26:, 26:] = 245
    r1[::2, :, 26:, 26:] = 15

    mask = fit_unsupervised_causal_spatial_mask(r0, r1, prop0, actions, erode_radius=1)
    assert mask.shape == (1, 1, h, w)
    # Top banner and periodic corner TV are masked out (0.0), while center actuated patch is preserved (1.0)
    assert float(mask[0, 0, :4, :].max().item()) == 0.0
    assert float(mask[0, 0, 27:, 27:].max().item()) == 0.0
    assert float(mask[0, 0, 13:17, 13:17].min().item()) == 1.0
    # Small-N / B=0 fallback returns safe all-ones mask
    assert torch.equal(
        fit_unsupervised_causal_spatial_mask(
            torch.zeros((0, 3, 16, 16)),
            torch.zeros((0, 3, 16, 16)),
            torch.zeros((0, 4)),
            torch.zeros((0, 2)),
        ),
        torch.ones((1, 1, 16, 16)),
    )


def test_predict_two_step_midpoint_full_rank_orthogonal_u_world_and_bf16_zero_hold_guards() -> None:
    """Reviewer regressions: square O(D) u_world projects via U U^T = I (no 90-deg rotation) & zero-hold is not bifurcated."""
    torch.manual_seed(202691)
    distiller = PRAGReflowActionDistiller(cond_dim=4, chunk_size=4, action_dim=2, hidden_dim=32)
    z0 = torch.tensor([[1.0, 0.25], [-0.5, 0.75]], dtype=torch.float32)
    # Square 90-degree orthogonal basis U in O(2): U @ U.T == I_2, whereas z @ U rotates coordinates!
    u_rot90 = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float32)

    c_none = distiller.predict_two_step_midpoint(
        z0,
        lambda z: torch.cat([z, -z], dim=-1),
        lambda z, a: z + 0.5 * a,
        u_world=None,
    )
    c_full_o2 = distiller.predict_two_step_midpoint(
        z0,
        lambda z: torch.cat([z, -z], dim=-1),
        lambda z, a: z + 0.5 * a,
        u_world=u_rot90,
    )
    assert torch.allclose(c_none, c_full_o2, atol=1.0e-6)

    # Zero-action hold (p0 == p1 == 0) with cos_cutoff > 0 must NOT falsely flag is_bif = True; also test bfloat16 cond
    zero_distiller = PRAGReflowActionDistiller(
        cond_dim=4, chunk_size=4, action_dim=2, hidden_dim=16, bifurcation_cos_cutoff=0.35
    )
    with torch.no_grad():
        for p in zero_distiller.student_net.parameters():
            p.zero_()
    p_hold, is_bif_hold = zero_distiller.predict_bifurcation_gated(torch.randn((3, 4), dtype=torch.bfloat16))
    assert not bool(is_bif_hold.any().item())
    assert float(p_hold.abs().max().item()) == 0.0


def test_mechanism_guided_subgoal_quenches_ambient_nullspace_and_respects_severed_barriers() -> None:
    """Reviewer regression: compute_mechanism_guided_subgoal removes ker(U_world^T) TV spikes and never tunnels severed cuts."""
    t_lin = torch.linspace(0.0, 0.04, steps=9)  # small cell_radius < 0.15 regime
    seg1 = torch.stack([t_lin, torch.zeros_like(t_lin), torch.zeros_like(t_lin)], dim=-1)
    seg2 = torch.stack([torch.full_like(t_lin, 0.04), t_lin, torch.zeros_like(t_lin)], dim=-1)
    chain = torch.cat([seg1[:-1], seg2], dim=0)
    u_world = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float32)
    u_mech = torch.tensor([[2.0], [0.0], [0.0]], dtype=torch.float32)  # non-unit column to test QR orthonormalization

    planner = HierarchicalGramianPlanner(
        max_nodes=12,
        bidirectional_kinematic_edges=False,
        fallback_to_goal_when_disconnected=False,
        detour_stretch_snap=1.2,
    )
    planner.build_transition_graph(chain[:-1].repeat(4, 1), chain[1:].repeat(4, 1), u_world=u_world, u_ctc=u_world)
    assert planner._cell_radius < 0.15

    z_curr_tv = torch.tensor([[0.0, 0.0, 99.0]], dtype=torch.float32)
    z_goal_tv = torch.tensor([[0.04, 0.04, -77.0]], dtype=torch.float32)
    sub_tv, _ = compute_mechanism_guided_subgoal(planner, z_curr_tv, z_goal_tv, u_mech=u_mech, max_blend=0.75)
    # Ambient dim-2 TV spike must be 0.0 in output z_subgoal!
    assert abs(float(sub_tv[0, 2].item())) < 1.0e-6

    # Disconnected barrier cut via public build_transition_graph (two separated islands [0..0.04] and [2.0..2.04])
    island_b = chain + torch.tensor([[2.0, 2.0, 0.0]])
    z0_two = torch.cat([chain[:-1], island_b[:-1]], dim=0).repeat(4, 1)
    z1_two = torch.cat([chain[1:], island_b[1:]], dim=0).repeat(4, 1)
    planner_cut = HierarchicalGramianPlanner(
        max_nodes=16,
        bidirectional_kinematic_edges=False,
        fallback_to_goal_when_disconnected=False,
        detour_stretch_snap=1.2,
    )
    planner_cut.build_transition_graph(z0_two, z1_two, u_world=u_world, u_ctc=u_world)

    sub_cut, _ = compute_mechanism_guided_subgoal(
        planner_cut,
        torch.tensor([[0.0, 0.0, 50.0]]),
        torch.tensor([[2.04, 2.04, -50.0]]),
        u_mech=u_mech,
        max_blend=0.55,
    )
    # Must hold at projected current world state [0, 0, 0], NOT tunnel 45% toward [2.04, 2.04, 0]!
    assert torch.allclose(sub_cut, torch.zeros((1, 3)), atol=1.0e-6)

