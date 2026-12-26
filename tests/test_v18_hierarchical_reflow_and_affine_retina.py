"""Unit and intent tests for jepa-gramreg v1.8.0 (Lean Theorem 20):
  1. Voronoi-Subgoal-Routed 1-Step PRAG-Reflow (`HierarchicalPRAGReflowPlanner`, `route_subgoal_latent`,
     `sample_hindsight_waypoint_indices`, Theorem 20 Part 1)
  2. Batched Multi-Camera DINOv2 Keypoint-Spotlight Readout & Blackout Gating
     (`DINOv2ControlAdapter.encode_multicam_with_gates`, Theorem 20 Part 2)
  3. Channel-Wise Affine-Invariant Local Center-Surround Contrast
     (`LocalRetinaContrastNorm(affine_invariant=True)`, Theorem 20 Part 3)
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import jepa_gramreg
from jepa_gramreg import (
    DINOv2ControlAdapter,
    HierarchicalGramianPlanner,
    HierarchicalPRAGReflowPlanner,
    LocalRetinaContrastNorm,
    PRAGReflowActionDistiller,
    PretrainedViTGramRegAdapter,
    sample_hindsight_waypoint_indices,
)


def test_v18_version_exports_and_lean_theorem20_declaration() -> None:
    assert tuple(int(x) for x in jepa_gramreg.__version__.split(".")) >= (1, 8, 0)
    for sym in (
        "HierarchicalPRAGReflowPlanner",
        "sample_hindsight_waypoint_indices",
        "DINOv2ControlAdapter",
        "LocalRetinaContrastNorm",
    ):
        assert hasattr(jepa_gramreg, sym), f"Missing v1.8.0 export {sym}"

    decl_tsv = Path(__file__).resolve().parents[1] / "lean" / "declarations.tsv"
    lines = [ln.strip() for ln in decl_tsv.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 19  # header + 18 audited declarations (Theorems 1..20)
    assert "theorem20_subgoal_reflow_dino_belief_proof" in lines[-1]
    assert lines[-1].endswith("propext,Quot.sound")


def test_affine_local_retina_contrast_norm_dark_pixel_offset_and_dead_frame_invariance() -> None:
    """Verify Theorem 20 Part 3:
    Channel-wise affine photometric shift x'_c = a_c * x_c + b_c (tint + additive dark-pixel glare)
    cancels additive offsets identically on background patches, preserves colored object edges,
    outputs exact 0.0 on dead blackout frames, and passes float64 gradcheck + bf16."""
    torch.manual_seed(1801)
    retina_aff = LocalRetinaContrastNorm(
        in_channels=3,
        kernel_size=7,
        contrast_floor=0.015,
        affine_invariant=True,
        macro_kernel_size=15,
    )
    retina_legacy = LocalRetinaContrastNorm(in_channels=3, kernel_size=7, contrast_floor=0.015)

    # Clean 32x32 table (0.45 gray) with a red cube at [6:13, 6:13] and blue button at [19:25, 19:25]
    img_clean = torch.full((1, 3, 32, 32), 0.45, dtype=torch.float32)
    img_clean[:, :, 6:13, 6:13] = torch.tensor([0.82, 0.20, 0.20]).view(1, 3, 1, 1)
    img_clean[:, :, 19:25, 19:25] = torch.tensor([0.18, 0.24, 0.84]).view(1, 3, 1, 1)

    gain = torch.tensor([1.32, 0.92, 0.70], dtype=torch.float32).view(1, 3, 1, 1)
    offset = torch.tensor([16.0 / 255.0, -10.0 / 255.0, -18.0 / 255.0], dtype=torch.float32).view(1, 3, 1, 1)
    img_shifted = gain * img_clean + offset

    out_clean = retina_aff(img_clean)
    out_shifted = retina_aff(img_shifted)
    assert out_clean.shape == (1, 9, 32, 32)

    # Background corner [0, :, 30, 2] far from objects must be exact 0.0 under both clean and shifted!
    assert float(out_clean[:, :, 30, 2].abs().max().item()) == 0.0
    assert float(out_shifted[:, :, 30, 2].abs().max().item()) == 0.0

    # Affine-invariant representation discrepancy must be >= 8x smaller than legacy raw-RGB passthrough
    aff_diff = float((out_clean - out_shifted).abs().mean().item())
    leg_diff = float((retina_legacy(img_clean) - retina_legacy(img_shifted)).abs().mean().item())
    assert aff_diff < 0.035, f"Expected tiny affine discrepancy, got {aff_diff}"
    assert leg_diff > 8.0 * aff_diff

    # Dead / blackout constant frame and NaN safety -> exact 0.0 across all 9 channels
    dead = torch.full((2, 3, 32, 32), 8.0 / 255.0, dtype=torch.float32)
    assert float(retina_aff(dead).abs().max().item()) == 0.0

    nan_img = dead.clone()
    nan_img[0, 1, 5, 5] = float("nan")
    assert torch.isfinite(retina_aff(nan_img)).all()

    # bfloat16 and float64 gradcheck
    bf_out = retina_aff(img_clean.to(torch.bfloat16))
    assert bf_out.dtype == torch.bfloat16 and torch.isfinite(bf_out).all()

    x64 = (0.35 + 0.25 * torch.rand((1, 3, 9, 9), dtype=torch.float64)).requires_grad_(True)
    retina64 = LocalRetinaContrastNorm(
        in_channels=3, kernel_size=3, contrast_floor=0.05, affine_invariant=True, macro_kernel_size=5
    )
    assert torch.autograd.gradcheck(lambda z: retina64(z).sum(), (x64,), eps=1.0e-6, atol=1.0e-4)

    with pytest.raises(ValueError, match="macro_kernel_size"):
        LocalRetinaContrastNorm(in_channels=3, affine_invariant=True, macro_kernel_size=4)


def test_sample_hindsight_waypoint_indices_never_crosses_episode_boundaries() -> None:
    """Verify multi-horizon hindsight waypoint sampling stays strictly inside each episode segment."""
    ep_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 0, 0, 0], dtype=torch.long)
    batch_ix = torch.arange(10, dtype=torch.long)
    gen = torch.Generator().manual_seed(1802)

    for _ in range(25):
        wp_ix, is_term = sample_hindsight_waypoint_indices(
            ep_ids,
            batch_ix,
            horizons=(2, 5, 9),
            terminal_prob=0.30,
            generator=gen,
        )
        assert wp_ix.shape == (10,) and is_term.shape == (10,)
        # Segment 0: indices 0..3; Segment 1: indices 4..6; Segment 2 (reused ep_id 0!): indices 7..9
        assert bool((wp_ix[:4] <= 3).all() and (wp_ix[:4] >= batch_ix[:4]).all())
        assert bool((wp_ix[4:7] <= 6).all() and (wp_ix[4:7] >= batch_ix[4:7]).all())
        assert bool((wp_ix[7:] <= 9).all() and (wp_ix[7:] >= batch_ix[7:]).all())
        assert is_term[3].item() is True and is_term[6].item() is True and is_term[9].item() is True

    empty_wp, empty_t = sample_hindsight_waypoint_indices(ep_ids, torch.zeros((0,), dtype=torch.long))
    assert empty_wp.shape == (0,) and empty_t.shape == (0,)
    with pytest.raises(ValueError, match="out of bounds"):
        sample_hindsight_waypoint_indices(ep_ids, torch.tensor([10], dtype=torch.long))


def test_voronoi_subgoal_routed_prag_reflow_solves_nonmonotone_latch_loop() -> None:
    """Verify Theorem 20 Part 1:
    In an interlocking latch-drawer environment where start=(b=0, q=0) and terminal goal=(b=0, q=1)
    share the relocked button state b=0 (and q cannot move while b==0), direct terminal-goal 1-step
    Reflow remains trapped at q=0, whereas HierarchicalPRAGReflowPlanner solves unlock->open->relock
    in 3 O(1) 1-step Reflow calls under large ker W_H clutter."""
    torch.manual_seed(1803)
    d_amb = 8
    u_world = torch.eye(d_amb, 2, dtype=torch.float32)  # coords 0=b_latch, 1=q_drw; coords 2..7 = clutter

    # Offline witnessed transitions along unlock -> open -> relock (zero lock-bypass transitions!)
    waypoints_2d = torch.tensor(
        [
            [0.0, 0.0],
            [0.5, 0.0],
            [1.0, 0.0],
            [1.0, 0.5],
            [1.0, 1.0],
            [0.5, 1.0],
            [0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    z0_list, z1_list, w_target_list, act_list = [], [], [], []
    for rep in range(32):
        for i in range(waypoints_2d.shape[0] - 1):
            p0 = waypoints_2d[i] + 0.015 * torch.randn(2)
            p1 = waypoints_2d[i + 1] + 0.015 * torch.randn(2)
            bg0 = 3.5 * torch.randn(d_amb - 2)
            bg1 = 3.5 * torch.randn(d_amb - 2)
            z0_list.append(torch.cat([p0, bg0]))
            z1_list.append(torch.cat([p1, bg1]))
            # Local hindsight target 1..2 steps ahead along the witnessed chain
            p_wp = waypoints_2d[min(i + 2, waypoints_2d.shape[0] - 1)]
            w_target_list.append(torch.cat([p_wp, 3.5 * torch.randn(d_amb - 2)]))
            act_list.append((waypoints_2d[i + 1] - waypoints_2d[i]).unsqueeze(0).expand(2, 2))

    z0_tr = torch.stack(z0_list, dim=0)
    z1_tr = torch.stack(z1_list, dim=0)
    zw_tr = torch.stack(w_target_list, dim=0)
    act_tr = torch.stack(act_list, dim=0)  # [N, chunk=2, act=2]

    planner = HierarchicalGramianPlanner(
        max_nodes=32,
        lookahead_steps=2,
        direct_snap_scale=0.65,
        bidirectional_kinematic_edges=False,
        midpoint_density_guard=False,
        edge_radius_scale=4.0,
        goal_mode="full_world",
    )
    diag = planner.build_transition_graph(z0_tr, z1_tr, u_world=u_world)
    assert diag.num_valid_edges >= 6

    reflow = PRAGReflowActionDistiller(cond_dim=3 * d_amb, chunk_size=2, action_dim=2, hidden_dim=96)
    hier_ctrl = HierarchicalPRAGReflowPlanner(planner=planner, reflow=reflow)

    def pred_fn(z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + F.pad(a, (0, d_amb - 2))

    def idm_fn(za: torch.Tensor, zb: torch.Tensor) -> torch.Tensor:
        return zb[:, :2] - za[:, :2]

    opt = torch.optim.AdamW(reflow.parameters(), lr=4.0e-3)
    cond_tr = hier_ctrl.compose_goal_conditioning(z0_tr, zw_tr)
    t_branches = torch.stack([act_tr, -act_tr], dim=1)
    for _ in range(140):
        loss = reflow.distillation_loss(
            cond_tr,
            hier_ctrl.project_world(z0_tr),
            t_branches,
            pred_fn,
            idm_fn,
            target_chunk=act_tr,
            u_world=u_world,
            teacher_mix=0.5,
            horizon=1,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    def step_interlocking_env(state_2d: torch.Tensor, u_2d: torch.Tensor) -> torch.Tensor:
        b_val = float(state_2d[0].item())
        q_val = float(state_2d[1].item())
        b_next = max(0.0, min(1.0, b_val + float(u_2d[0].item())))
        # Drawer mechanically locked until button exceeds latch threshold 0.35!
        q_next = q_val if b_val < 0.35 else max(0.0, min(1.0, q_val + float(u_2d[1].item())))
        return torch.tensor([b_next, q_next], dtype=torch.float32)

    s_goal_amb = torch.cat([torch.tensor([0.0, 1.0]), torch.full((d_amb - 2,), -4.2)]).unsqueeze(0)

    # 1) Direct terminal-goal 1-step policy proportional to (z_goal - z_curr) in U_world sees
    #    delta_b = 0.0 - 0.0 = 0.0 and remains physically locked at q = 0.0!
    state_dir = torch.tensor([0.0, 0.0])
    for _ in range(10):
        u_dir = 0.5 * (torch.tensor([0.0, 1.0]) - state_dir)
        state_dir = step_interlocking_env(state_dir, u_dir)
    assert float(state_dir[1].item()) == 0.0

    # 2) Roll out Voronoi-subgoal-routed 1-step PRAG-Reflow from locked (0, 0) under wild ker W_H clutter
    state_vor = torch.tensor([0.0, 0.0])
    for _ in range(10):
        z_obs = torch.cat([state_vor, 5.0 * torch.randn(d_amb - 2)]).unsqueeze(0)
        chunk_v, z_sub_w, _ = hier_ctrl.predict_one_step(z_obs, s_goal_amb, clamp_range=(-1.0, 1.0))
        # Confirm ker W_H clutter was completely annihilated on z_sub_w
        assert float(z_sub_w[:, 2:].abs().max().item()) < 1.0e-6
        state_vor = step_interlocking_env(state_vor, chunk_v[0, 0])

    assert abs(float(state_vor[0].item()) - 0.0) < 0.08, f"Expected relocked b~0, got {state_vor}"
    assert abs(float(state_vor[1].item()) - 1.0) < 0.08, f"Expected opened q~1, got {state_vor}"


class _MockPatchViT(nn.Module):
    """Deterministic lightweight ViT mock counting forward_features calls for multi-cam batch verification."""

    def __init__(self, patch_size: int = 14, embed_dim: int = 24) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_prefix_tokens = 1
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        with torch.no_grad():
            self.proj.weight.zero_()
            for c in range(3):
                self.proj.weight[c, c] = 1.0 / float(patch_size * patch_size)
        self.forward_calls = 0

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        patches = self.proj(x).flatten(2).transpose(1, 2)  # [B, N, D]
        cls_tok = patches.mean(dim=1, keepdim=True)
        return torch.cat([cls_tok, patches], dim=1)


def test_dinov2_multicam_spotlight_separates_swapped_objects_and_gates_blackouts() -> None:
    """Verify Theorem 20 Part 2:
    1. Global patch-mean pooling aliases swapped multi-object scenes (Bread left / Can right vs
       Can left / Bread right) onto identical vectors (0.0 L2 distance).
    2. DINOv2ControlAdapter.encode_multicam_with_gates separates the swapped scenes via SpatialSoftmax
       keypoints, executes only 1 batched ViT forward call for 2 cameras, and zeros dead blackout views."""
    torch.manual_seed(1804)
    vit = _MockPatchViT(patch_size=14, embed_dim=24)
    dino = DINOv2ControlAdapter(
        vit,
        token_dim=24,
        latent_dim=6,
        num_prefix_tokens=1,
        spatial_channels=6,
        attended_value_dim=4,
        softmax_temp=0.10,
    )
    cam_adapters = nn.ModuleList(
        [
            PretrainedViTGramRegAdapter(
                token_dim=24, latent_dim=6, spatial_channels=6, attended_value_dim=4, num_prefix_tokens=1, softmax_temp=0.10
            )
            for _ in range(2)
        ]
    )

    # Scene A: Red Bread at top-left patch [0:14, 0:14], Blue Can at bottom-right patch [70:84, 70:84]
    scene_a = torch.full((1, 3, 84, 84), 0.35, dtype=torch.float32)
    scene_a[:, :, 0:14, 0:14] = torch.tensor([0.95, 0.15, 0.15]).view(1, 3, 1, 1)
    scene_a[:, :, 70:84, 70:84] = torch.tensor([0.15, 0.15, 0.95]).view(1, 3, 1, 1)

    # Scene B: Swapped! Blue Can at top-left [0:14, 0:14], Red Bread at bottom-right [70:84, 70:84]
    scene_b = torch.full((1, 3, 84, 84), 0.35, dtype=torch.float32)
    scene_b[:, :, 0:14, 0:14] = torch.tensor([0.15, 0.15, 0.95]).view(1, 3, 1, 1)
    scene_b[:, :, 70:84, 70:84] = torch.tensor([0.95, 0.15, 0.15]).view(1, 3, 1, 1)

    # Global patch-mean pooling (DINO-WM) aliases Scene A and Scene B identically!
    toks_ab = dino.extract_tokens(torch.cat([scene_a, scene_b], dim=0))[:, 1:, :]
    global_mean_a, global_mean_b = toks_ab.mean(dim=1).chunk(2, dim=0)
    assert float((global_mean_a - global_mean_b).abs().max().item()) < 1.0e-6

    # Batched multi-cam spotlight readout with Camera 1 blacked out on sample 1
    cam0 = torch.cat([scene_a, scene_b], dim=0)
    cam1 = torch.cat([scene_b, torch.full_like(scene_b, 8.0 / 255.0)], dim=0)

    vit.forward_calls = 0
    h_cams, z_cams, gates = dino.encode_multicam_with_gates([cam0, cam1], cam_adapters=cam_adapters)
    assert vit.forward_calls == 1, f"Expected 1 batched ViT call for 2 cameras, got {vit.forward_calls}"
    assert h_cams.shape == (2, 2, 6 * (3 + 4))
    assert z_cams.shape == (2, 2, 6)
    assert gates.shape == (2, 2)

    # Spotlight features clearly separate Scene A vs Scene B on active Camera 0
    assert float((h_cams[0, 0] - h_cams[1, 0]).norm().item()) > 0.25
    # Blacked-out Camera 1 on sample 1 gets exact 0.0 gate and exact 0.0 feature vector
    assert float(gates[0, 0].item()) > 0.0 and float(gates[0, 1].item()) > 0.0
    assert float(gates[1, 1].item()) == 0.0
    assert float(h_cams[1, 1].abs().max().item()) == 0.0
    assert float(z_cams[1, 1].abs().max().item()) == 0.0


def test_infer_proprio_orthogonal_world_subspace_isolates_scene_modes_inside_u_world() -> None:
    """Verify infer_proprio_orthogonal_world_subspace strips ego-arm proprioception while keeping
    passive scene mechanism coordinates strictly inside U_world (zero ker W_H clutter leak)."""
    torch.manual_seed(1805)
    n_rows = 256
    arm_prop = torch.randn(n_rows, 3)
    scene_state = torch.randn(n_rows, 2)
    tv_clutter = 4.0 * torch.randn(n_rows, 3)

    # First 5 dims = U_world (3 arm + 2 scene); last 3 dims = ker W_H TV clutter
    z_t = torch.cat([1.5 * arm_prop + 0.4 * arm_prop.square(), scene_state, tv_clutter], dim=1)
    p_clean = torch.diag(torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]))

    u_macro = jepa_gramreg.infer_proprio_orthogonal_world_subspace(
        z_t,
        arm_prop,
        u_world=p_clean,
        max_macro_dim=2,
    )
    assert u_macro.shape == (8, 2)
    # Must have zero loading on ker W_H clutter (dims 5..7) and arm dims (0..2), concentrating on scene dims (3..4)
    assert float(u_macro[5:, :].abs().max().item()) < 1.0e-6
    assert float(u_macro[:3, :].norm().item()) < 0.12
    assert float(u_macro[3:5, :].norm().item()) > 1.38


def test_task_queried_dinov2_spotlight_selects_target_object_coordinates() -> None:
    """Verify PretrainedViTGramRegAdapter(task_cond_dim=2) spotlights the queried object (Red Bread vs Blue Can)
    on an identical multi-object image when only the 2D task token flips."""
    torch.manual_seed(1806)
    vit = _MockPatchViT(patch_size=14, embed_dim=24)
    ad = PretrainedViTGramRegAdapter(
        token_dim=24,
        latent_dim=8,
        spatial_channels=6,
        attended_value_dim=4,
        num_prefix_tokens=1,
        softmax_temp=0.05,
        task_cond_dim=2,
        task_query_heads=1,
    )
    # Scene with Red Bread at top-left (-1, -1) and Blue Can at bottom-right (+1, +1)
    scene = torch.full((1, 3, 84, 84), 0.30, dtype=torch.float32)
    scene[:, :, 0:14, 0:14] = torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1)
    scene[:, :, 70:84, 70:84] = torch.tensor([0.0, 0.0, 1.0]).view(1, 3, 1, 1)
    toks = vit.forward_features(scene)

    # Set deterministic linear task query mapping [1, 0] -> Red channel (+0, -2) and [0, 1] -> Blue channel (-0, +2)
    assert isinstance(ad.task_query_net, nn.Sequential)
    with torch.no_grad():
        for p in ad.task_query_net.parameters():
            p.zero_()
        lin0: nn.Linear = ad.task_query_net[0]  # type: ignore[assignment]
        lin2: nn.Linear = ad.task_query_net[2]  # type: ignore[assignment]
        lin0.weight[0, 0] = 1.0
        lin0.weight[1, 1] = 1.0
        lin2.weight[0, 0] = 1.0   # Red+
        lin2.weight[2, 0] = -1.0  # Blue-
        lin2.weight[2, 1] = 1.0   # Blue+
        lin2.weight[0, 1] = -1.0  # Red-

    h_bread = ad.encode_pre_projector(toks, task_cond=torch.tensor([[1.0, 0.0]]))
    h_can = ad.encode_pre_projector(toks, task_cond=torch.tensor([[0.0, 1.0]]))
    # Last 3 dims of h are [exp_x, exp_y, peak] of the task-queried SpatialSoftmax head
    kp_bread = h_bread[0, -3:-1]
    kp_can = h_can[0, -3:-1]
    assert float(kp_bread[0].item()) < -0.5 and float(kp_bread[1].item()) < -0.5
    assert float(kp_can[0].item()) > 0.5 and float(kp_can[1].item()) > 0.5

    with pytest.raises(ValueError, match="task_cond must be provided"):
        ad(toks)
    with pytest.raises(ValueError, match="task_cond_dim"):
        PretrainedViTGramRegAdapter(token_dim=24, latent_dim=8, task_cond_dim=-1)
    with pytest.raises(ValueError, match="task_query_heads"):
        PretrainedViTGramRegAdapter(token_dim=24, latent_dim=8, task_cond_dim=2, task_query_heads=0)


def test_detour_stretch_snap_preserves_exact_goal_on_monotone_legs_and_routes_detours() -> None:
    """Verify detour_stretch_snap preserves exact continuous terminal goal coordinates when geodesic stretch
    is below the threshold while still routing intermediate Voronoi waypoints on high-stretch latch loops."""
    waypoints = torch.tensor(
        [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.0, 0.5], [1.0, 1.0], [0.5, 1.0], [0.0, 1.0]],
        dtype=torch.float32,
    )
    z0 = waypoints[:-1].repeat(8, 1)
    z1 = waypoints[1:].repeat(8, 1)
    planner = HierarchicalGramianPlanner(
        max_nodes=16,
        lookahead_steps=2,
        direct_snap_scale=0.35,
        bidirectional_kinematic_edges=False,
        midpoint_density_guard=False,
        edge_radius_scale=4.0,
        detour_stretch_snap=1.80,
        goal_mode="full_world",
    )
    planner.build_transition_graph(z0, z1, u_world=torch.eye(2))

    # High-stretch non-monotone loop (0,0) -> (0,1): geodesic=3.0 vs direct=1.0 (stretch=3.0 > 1.80) -> routes unlock!
    sub_loop, _ = planner.route_subgoal_latent(torch.tensor([[0.0, 0.0]]), torch.tensor([[0.0, 0.98]]))
    assert float(sub_loop[0, 0].item()) > 0.45

    # Low-stretch monotone leg (0.02, 0.0) -> (0.97, 0.01): stretch ~ 1.0 <= 1.80 -> preserves exact continuous 0.97!
    exact_goal = torch.tensor([[0.97, 0.01]])
    sub_mono, _ = planner.route_subgoal_latent(torch.tensor([[0.02, 0.0]]), exact_goal)
    assert torch.allclose(sub_mono, exact_goal, atol=1.0e-6)

    with pytest.raises(ValueError, match="detour_stretch_snap"):
        HierarchicalGramianPlanner(detour_stretch_snap=0.8)
    with pytest.raises(ValueError, match="subgoal_blend"):
        HierarchicalGramianPlanner(subgoal_blend=0.0)


def test_infer_active_macro_mechanism_subspace_and_subgoal_blend() -> None:
    """Verify infer_active_macro_mechanism_subspace rejects static per-episode offsets and ker W_H clutter
    in favor of active within-episode mechanism transitions, and subgoal_blend convexly guides toward waypoints."""
    torch.manual_seed(1808)
    n_rows = 240
    arm_prop = torch.randn(n_rows, 2)
    # Static high-variance per-episode cube placement offset (0 macro transition innovation!)
    static_ep_offset = 6.0 * torch.repeat_interleave(torch.randn(12, 2), repeats=20, dim=0)
    # Active mechanism latch toggling across macro steps
    mech_t = torch.randn(n_rows, 2)
    mech_next = -mech_t + 0.1 * torch.randn(n_rows, 2)
    tv_t = 5.0 * torch.randn(n_rows, 2)
    tv_next = 5.0 * torch.randn(n_rows, 2)

    z_t = torch.cat([arm_prop, static_ep_offset, mech_t, tv_t], dim=1)
    z_macro = torch.cat([torch.randn(n_rows, 2), static_ep_offset, mech_next, tv_next], dim=1)
    p_clean = torch.diag(torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]))

    u_mech = jepa_gramreg.infer_active_macro_mechanism_subspace(
        z_t, z_macro, arm_prop, u_world=p_clean, max_macro_dim=2, proprio_orth_dim=4
    )
    assert u_mech.shape == (8, 2)
    # Zero TV clutter (dims 6..7), near-zero static offset (dims 2..3) & arm (dims 0..1), full energy on mech (4..5)
    assert float(u_mech[6:, :].abs().max().item()) < 1.0e-6
    assert float(u_mech[2:4, :].norm().item()) < 0.08
    assert float(u_mech[4:6, :].norm().item()) > 1.38

    # Verify subgoal_blend convexly interpolates between p_goal (0.0) and wp_coord (1.0)
    waypoints = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=torch.float32)
    pl_full = HierarchicalGramianPlanner(
        max_nodes=8, lookahead_steps=1, direct_snap_scale=0.2, bidirectional_kinematic_edges=False,
        midpoint_density_guard=False, edge_radius_scale=3.0, subgoal_blend=1.0, goal_mode="full_world",
    )
    pl_blend = HierarchicalGramianPlanner(
        max_nodes=8, lookahead_steps=1, direct_snap_scale=0.2, bidirectional_kinematic_edges=False,
        midpoint_density_guard=False, edge_radius_scale=3.0, subgoal_blend=0.30, goal_mode="full_world",
    )
    z0_g, z1_g = waypoints[:-1].repeat(8, 1), waypoints[1:].repeat(8, 1)
    pl_full.build_transition_graph(z0_g, z1_g, u_world=torch.eye(2))
    pl_blend.build_transition_graph(z0_g, z1_g, u_world=torch.eye(2))
    zc = torch.tensor([[0.0, 0.0]])
    zg = torch.tensor([[0.0, 0.96]])
    s_full, _ = pl_full.route_subgoal_latent(zc, zg)
    s_blend, _ = pl_blend.route_subgoal_latent(zc, zg)
    s_zero, _ = pl_blend.route_subgoal_latent(zc, zg, subgoal_blend=0.0)
    assert torch.allclose(s_blend, 0.70 * zg + 0.30 * s_full, atol=1.0e-5)
    assert torch.allclose(s_zero, zg, atol=1.0e-6)


def test_empty_batch_b0_mixed_dtype_task_broadcast_and_anchor_override_guards() -> None:
    """Verify B=0 empty batches, mixed-dtype + [1, C] task_cond broadcast on PretrainedViTGramRegAdapter,
    and NaN/Inf/shape validation on PRAGReflowActionDistiller anchor_override."""
    import warnings

    torch.manual_seed(1809)
    vit = _MockPatchViT(patch_size=14, embed_dim=24)
    dino = DINOv2ControlAdapter(
        vit, token_dim=24, latent_dim=6, num_prefix_tokens=1, spatial_channels=4, attended_value_dim=3
    )
    ad_tc = PretrainedViTGramRegAdapter(
        token_dim=24,
        latent_dim=6,
        spatial_channels=4,
        attended_value_dim=3,
        num_prefix_tokens=1,
        task_cond_dim=2,
        task_query_heads=2,
    )
    cams_b0 = [torch.zeros((0, 3, 56, 56), dtype=torch.bfloat16), torch.zeros((0, 3, 56, 56), dtype=torch.bfloat16)]
    with warnings.catch_warnings(record=True) as caught_w:
        warnings.simplefilter("always")
        h0, z0, g0 = dino.encode_multicam_with_gates(
            cams_b0,
            cam_adapters=nn.ModuleList([ad_tc, ad_tc]),
            task_cond=torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16),
        )
    assert not caught_w, f"Unexpected warnings on B=0: {[str(w.message) for w in caught_w]}"
    assert h0.shape == (0, 2, ad_tc.pre_projector_dim) and h0.dtype == torch.bfloat16
    assert z0.shape == (0, 2, 6) and z0.dtype == torch.bfloat16
    assert g0.shape == (0, 2) and g0.dtype == torch.bfloat16

    # Mixed-dtype bfloat16 & float64 tokens into float32 PretrainedViTGramRegAdapter with [1, 2] task_cond broadcast
    toks_b4 = torch.randn(4, 17, 24, dtype=torch.bfloat16)
    z_bf16 = ad_tc(toks_b4, task_cond=torch.tensor([[0.0, 1.0]], dtype=torch.float32))
    assert z_bf16.shape == (4, 6) and z_bf16.dtype == torch.bfloat16
    z_f64 = ad_tc(toks_b4.to(dtype=torch.float64), task_cond=torch.tensor([[0.0, 1.0]], dtype=torch.float64))
    assert z_f64.shape == (4, 6) and z_f64.dtype == torch.float64

    # B=0 through built HierarchicalGramianPlanner + HierarchicalPRAGReflowPlanner with single [1, D] goal
    waypoints = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    planner = HierarchicalGramianPlanner(max_nodes=8, lookahead_steps=1, midpoint_density_guard=False, edge_radius_scale=3.0)
    planner.build_transition_graph(waypoints[:-1].repeat(6, 1), waypoints[1:].repeat(6, 1), u_world=torch.eye(2))
    sub_b0, cost_b0 = planner.route_subgoal_latent(torch.zeros((0, 2)), torch.tensor([[1.0, 1.0]]))
    assert sub_b0.shape == (0, 2) and cost_b0.shape == (0,)
    sel_b0, scost_b0 = planner.select_subgoal(torch.zeros((0, 2)), torch.tensor([[1.0, 1.0]]))
    assert sel_b0.shape == (0, 2) and scost_b0.shape == (0,)

    rf = PRAGReflowActionDistiller(cond_dim=6, chunk_size=2, action_dim=2, hidden_dim=32)
    hp = HierarchicalPRAGReflowPlanner(planner, rf)
    act_b0, zsub_b0, gcost_b0 = hp.predict_one_step(torch.zeros((0, 2)), torch.tensor([[1.0, 1.0]]))
    assert act_b0.shape == (0, 2, 2) and zsub_b0.shape == (0, 2) and gcost_b0.shape == (0,)

    # anchor_override NaN/Inf and invalid shape checks + forward passthrough
    valid_c = torch.randn(3, 6)
    custom_anc = torch.tensor([[0.5, -0.5, 0.25, -0.25]])
    out_fwd = rf(valid_c, anchor_override=custom_anc)
    assert out_fwd.shape == (3, 2, 2) and torch.isfinite(out_fwd).all()
    with pytest.raises(ValueError, match="NaN or Inf"):
        rf.predict_one_step(valid_c, anchor_override=torch.tensor([[float("nan"), 0.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="anchor_override"):
        rf.predict_one_step(valid_c, anchor_override=torch.ones(3))





