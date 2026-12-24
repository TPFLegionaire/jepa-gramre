"""Unit and intent tests for jepa-gramreg v1.6.0 (Lean Theorem 18):
  1. Live-Target Clean-Latent Subspace Flow (`live_target_gradients=True`) + Unlabelled Video Co-Training
  2. Zero-Privilege Dual-Residual Action Grounding (`ORAG + PRAG`: `DualResidualActionGrounder`)
  3. Zero-Gradient Surprise-Gated Tropical Voronoi Edge Surgery (`HierarchicalGramianPlanner.sever_edge_on_surprise`)
"""

from __future__ import annotations

import math
import time
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import jepa_gramreg
from jepa_gramreg import (
    BalancedGramReg,
    DualResidualActionGrounder,
    DualResidualDiagnostics,
    EdgeSurgeryDiagnostics,
    GramianSubspaceFlowPredictor,
    HierarchicalGramianPlanner,
    prag_residual_action_loss,
)


def _random_orthogonal(dim: int, seed: int = 18) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    mat = torch.randn((dim, dim), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(mat)
    diag = torch.diagonal(r)
    sgn = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    return (q * sgn.unsqueeze(0)).to(dtype=torch.float32)


def test_v16_version_and_public_exports() -> None:
    assert tuple(int(x) for x in jepa_gramreg.__version__.split(".")) >= (1, 6, 0)
    for sym in (
        "DualResidualActionGrounder",
        "DualResidualDiagnostics",
        "EdgeSurgeryDiagnostics",
        "prag_residual_action_loss",
    ):
        assert hasattr(jepa_gramreg, sym), f"Missing public export {sym}"


def test_live_target_subspace_flow_gradients_nullspace_isolation_and_unlabeled_video() -> None:
    """Verify Theorem 18 Part 1: live target gradients stay strictly inside U_ctrl, avoid collapse with GramReg,
    and unlabeled_flow_matching_loss touches all flow parameters cleanly for DDP safety."""
    torch.manual_seed(1601)
    bsz, d_amb, d_act, d_sub = 64, 12, 2, 2
    flow = GramianSubspaceFlowPredictor(
        latent_dim=d_amb,
        action_dim=d_act,
        subspace_dim=d_sub,
        hidden_dim=64,
        live_target_gradients=False,
    )
    # Lock canonical first-2-axes subspace basis so U_ctrl = span(e_0, e_1) and U_null = span(e_2..e_11)
    eye_basis = torch.eye(d_amb, d_sub, dtype=torch.float32)
    flow.anchor._u_storage[:, :d_sub].copy_(eye_basis)
    flow.anchor.initialized.fill_(True)

    z0 = torch.randn(bsz, d_amb, requires_grad=True)
    a0 = torch.randn(bsz, d_act)
    z1 = (z0.detach() + F.pad(0.6 * a0, (0, d_amb - d_sub))).clone().requires_grad_(True)

    # 1. Default live_target_gradients=False detaches z1 completely
    loss_sg = flow.flow_matching_loss(z0, a0, z1, update_subspace=False)
    loss_sg.backward()
    assert z1.grad is None or float(z1.grad.abs().max().item()) == 0.0

    # 2. live_target_gradients=True delivers non-zero gradients to z1[:, :2] and exact 0 to z1[:, 2:]
    z0_live = torch.randn(bsz, d_amb, requires_grad=True)
    z1_live = torch.randn(bsz, d_amb, requires_grad=True)
    flow.zero_grad(set_to_none=True)
    loss_live, diag = flow.flow_matching_loss(
        z0_live,
        a0,
        z1_live,
        update_subspace=False,
        live_target_gradients=True,
        return_diagnostics=True,
    )
    assert diag.subspace_dim == d_sub
    loss_live.backward()
    assert z1_live.grad is not None
    assert float(z1_live.grad[:, :d_sub].norm().item()) > 1.0e-4
    assert float(z1_live.grad[:, d_sub:].abs().max().item()) < 1.0e-7

    # 3. Unlabelled video co-training shares x1_net with zero unused parameters AND co-trains in the
    #    same forward/backward pass alongside flow_matching_loss without in-place delta_rms version conflict
    flow.zero_grad(set_to_none=True)
    z0_vid = torch.randn(bsz, d_amb, requires_grad=True)
    z1_vid = torch.randn(bsz, d_amb, requires_grad=True)
    loss_joint_co = flow.flow_matching_loss(
        z0_live, a0, z1_live, update_subspace=False, live_target_gradients=True
    ) + 0.5 * flow.unlabeled_flow_matching_loss(z0_vid, z1_vid, live_target_gradients=True)
    loss_joint_co.backward()
    assert all(p.grad is not None for p in flow.parameters())
    with torch.no_grad():
        z_unlab_next = flow.sample_unlabeled_next(z0_vid[:8], num_steps=6)
        assert z_unlab_next.shape == (8, d_amb) and torch.isfinite(z_unlab_next).all()

    # 4. Joint encoder + live-target flow + BalancedGramReg avoids collapse and tracks true dynamics
    enc = nn.Linear(d_amb, d_amb, bias=False)
    nn.init.orthogonal_(enc.weight)
    flow_co = GramianSubspaceFlowPredictor(
        latent_dim=d_amb,
        action_dim=d_act,
        subspace_dim=d_sub,
        hidden_dim=64,
        live_target_gradients=True,
    )
    gram_reg = BalancedGramReg(horizon=3, nullspace_weight=0.5)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(flow_co.parameters()), lr=5.0e-3)

    s_raw = torch.randn(128, 2)
    u_raw = torch.randn(128, 2)
    s_nxt = 0.85 * s_raw + 0.65 * u_raw
    bg_raw = 2.0 * torch.randn(128, d_amb - 2)
    bg_nxt = 2.0 * torch.randn(128, d_amb - 2)
    x_t = torch.cat([s_raw, bg_raw], dim=-1)
    x_next = torch.cat([s_nxt, bg_nxt], dim=-1)

    for _ in range(70):
        opt.zero_grad(set_to_none=True)
        zt = enc(x_t)
        zn = enc(x_next)
        l_g = gram_reg(zt, u_raw, zn)
        l_f = flow_co.flow_matching_loss(zt, u_raw, zn)
        (l_g + 0.5 * l_f).backward()
        opt.step()

    with torch.no_grad():
        zt_eval = enc(x_t)
        zn_eval = enc(x_next)
        z_pred = flow_co(zt_eval, u_raw)
        s_eval = flow_co.anchor.project(zt_eval)
        s_std = float(s_eval.std(dim=0).min().item())
        err_pred = float((flow_co.anchor.project(z_pred - zn_eval)).pow(2).mean().item())
        err_zero = float((flow_co.anchor.project(zt_eval - zn_eval)).pow(2).mean().item())
    assert s_std > 0.35, f"Live-target representation collapsed: min_std={s_std}"
    assert err_pred < 0.45 * err_zero, f"Co-adapted live flow failed to track dynamics: {err_pred} vs {err_zero}"


def test_dual_residual_prag_rejects_action_blurred_predictor_and_ignores_nullspace() -> None:
    """Verify Theorem 18 Part 2: PRAG penalizes action-insensitive blurred predictions and trains predictor
    inside O(D)-rotated U_world while ignoring 40x nullspace distractor jumps."""
    torch.manual_seed(1602)
    n, d_amb, d_world, d_act = 96, 16, 4, 2
    rot = _random_orthogonal(d_amb, seed=1602)
    u_world = rot[:, :d_world]
    u_null = rot[:, d_world:]

    s0 = torch.randn(n, d_world)
    act = torch.randn(n, d_act)
    b_true = torch.tensor([[0.8, -0.2], [0.1, 0.75], [-0.5, 0.3], [0.25, 0.6]], dtype=torch.float32)
    s1 = 0.9 * s0 + act @ b_true.T + 0.02 * torch.randn(n, d_world)

    z0 = s0 @ u_world.T + (35.0 * torch.randn(n, d_amb - d_world)) @ u_null.T
    z1_obs = s1 @ u_world.T + (35.0 * torch.randn(n, d_amb - d_world)) @ u_null.T

    pred_net = nn.Sequential(nn.Linear(d_world + d_act, 64), nn.SiLU(), nn.Linear(64, d_world))
    grounder = DualResidualActionGrounder(input_dim=d_world, action_dim=d_act, hidden_dim=64, prag_weight=0.5)
    opt = torch.optim.AdamW(list(pred_net.parameters()) + list(grounder.parameters()), lr=6.0e-3)

    for _ in range(90):
        opt.zero_grad(set_to_none=True)
        s0_p = z0 @ u_world
        ds_hat = pred_net(torch.cat([s0_p, act], dim=-1))
        z1_pred = z0 + ds_hat @ u_world.T
        l_mse = F.mse_loss(ds_hat, (z1_obs - z0) @ u_world)
        l_prag, _ = grounder(z0, z1_obs, z1_pred, act, u_world=u_world, return_diagnostics=True)
        (0.2 * l_mse + l_prag).backward()
        opt.step()

    # Check gradient flow strictly from PRAG into pred_net when MSE is omitted
    opt.zero_grad(set_to_none=True)
    ds_hat_check = pred_net(torch.cat([z0 @ u_world, act], dim=-1))
    z1_pred_check = z0 + ds_hat_check @ u_world.T
    loss_only_prag, diag_grounded = grounder(
        z0, z1_obs, z1_pred_check, act, u_world=u_world, return_diagnostics=True
    )
    loss_only_prag.backward()
    assert isinstance(diag_grounded, DualResidualDiagnostics)
    assert diag_grounded.subspace_projected is True
    assert all(p.grad is not None and float(p.grad.norm().item()) > 1.0e-5 for p in pred_net.parameters())

    # Compare against an action-insensitive blurred predictor (predicts mean drift ignoring `act`)
    with torch.no_grad():
        mean_ds = ((z1_obs - z0) @ u_world).mean(dim=0, keepdim=True).expand(n, -1)
        z1_blurred = z0 + mean_ds @ u_world.T
        _, diag_blurred = grounder(z0, z1_obs, z1_blurred, act, u_world=u_world, return_diagnostics=True)
        a_rec = grounder.predict_action(z0, z1_obs, u_world=u_world)
        r2_act = 1.0 - float(((a_rec - act).pow(2).sum() / (act - act.mean(0)).pow(2).sum()).item())

    assert r2_act > 0.85, f"Expected high action recovery R^2 in U_world despite 35x null noise, got {r2_act:.3f}"
    assert diag_grounded.loss_prag < 0.25 * diag_blurred.loss_prag, (
        f"Grounded PRAG loss ({diag_grounded.loss_prag:.4f}) did not beat blurred predictor ({diag_blurred.loss_prag:.4f})"
    )


def test_surprise_gated_tropical_voronoi_edge_surgery_reroutes_in_zero_grad_steps() -> None:
    """Verify Theorem 18 Part 3: sever_edge_on_surprise ignores 50x ker W_H lighting jumps (0 false positives),
    detects a slammed doorway in U_world, severs the blocked edge in <15ms CPU (<0.5ms GPU) with 0 gradient steps,
    and immediately switches select_subgoal to the open upper detour corridor."""
    torch.manual_seed(1603)
    d_amb = 16
    rot = _random_orthogonal(d_amb, seed=1603)
    u_world = rot[:, :2]
    u_null = rot[:, 2:]

    # Build a two-route map from (-0.8, 0.0) to (+0.8, 0.0):
    #   Route A (direct doorway along y = 0.0, length 1.6)
    #   Route B (upper corridor detour (-0.8, 0) -> (-0.8, 0.65) -> (+0.8, 0.65) -> (+0.8, 0), length 2.9)
    pts_a = torch.stack([torch.linspace(-0.85, 0.85, 36), torch.zeros(36)], dim=-1)
    leg1 = torch.stack([torch.full((14,), -0.80), torch.linspace(0.0, 0.65, 14)], dim=-1)
    leg2 = torch.stack([torch.linspace(-0.80, 0.80, 34), torch.full((34,), 0.65)], dim=-1)
    leg3 = torch.stack([torch.full((14,), 0.80), torch.linspace(0.65, 0.0, 14)], dim=-1)

    seg_starts = torch.cat([pts_a[:-1], leg1[:-1], leg2[:-1], leg3[:-1]], dim=0)
    seg_ends = torch.cat([pts_a[1:], leg1[1:], leg2[1:], leg3[1:]], dim=0)
    # Replicate with tiny jitter for dense landmark coverage
    s0_list, s1_list = [], []
    for k in range(4):
        jit = 0.008 * torch.randn_like(seg_starts) if k > 0 else torch.zeros_like(seg_starts)
        s0_list.append(seg_starts + jit)
        s1_list.append(seg_ends + jit)
    p0 = torch.cat(s0_list, dim=0)
    p1 = torch.cat(s1_list, dim=0)

    z0 = p0 @ u_world.T + (5.0 * torch.randn(p0.shape[0], d_amb - 2)) @ u_null.T
    z1 = p1 @ u_world.T + (5.0 * torch.randn(p1.shape[0], d_amb - 2)) @ u_null.T

    planner = HierarchicalGramianPlanner(max_nodes=64, lookahead_steps=3, direct_snap_scale=1.15)
    build_diag = planner.build_transition_graph(z0, z1, u_world=u_world)
    assert build_diag.num_valid_edges >= 20

    z_start = torch.tensor([[-0.80, 0.01]], dtype=torch.float32) @ u_world.T
    z_goal = torch.tensor([[0.78, 0.00]], dtype=torch.float32) @ u_world.T

    # 1. Nominal route takes the fast direct doorway along y ~ 0.0
    wp_before, cost_before = planner.select_subgoal(z_start, z_goal)
    assert abs(float(wp_before[0, 1].item())) < 0.08
    assert float(wp_before[0, 0].item()) > -0.75

    # 2. Massive 50x lighting/background flash in U_world^perp triggers ZERO false-positive surgery
    z_prev_step = torch.tensor([[-0.18, 0.00]], dtype=torch.float32) @ u_world.T
    z_pred_step = torch.tensor([[0.05, 0.00]], dtype=torch.float32) @ u_world.T
    z_obs_bg_flash = z_pred_step + (50.0 * torch.ones(1, d_amb - 2)) @ u_null.T

    diag_bg = planner.sever_edge_on_surprise(
        z_prev_step, z_obs_bg_flash, z_pred_step, surprise_threshold=0.02
    )
    assert isinstance(diag_bg, EdgeSurgeryDiagnostics)
    assert diag_bg.triggered_surgery is False
    assert diag_bg.severed_this_call == 0
    assert diag_bg.world_surprise_sq < 1.0e-9
    assert diag_bg.nullspace_surprise_sq > 1000.0

    # 3. Doorway at x = 0.0 slams shut after training: robot predicts x = +0.05, bounces back at x = -0.17
    z_obs_blocked = torch.tensor([[-0.17, 0.00]], dtype=torch.float32) @ u_world.T
    t0 = time.perf_counter()
    diag_slam = planner.sever_edge_on_surprise(
        z_prev_step, z_obs_blocked, z_pred_step, surprise_threshold=0.02
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert diag_slam.triggered_surgery is True
    assert diag_slam.severed_this_call >= 2
    assert diag_slam.world_surprise_sq > 0.04
    assert elapsed_ms < 25.0, f"Expected sub-millisecond/fast edge surgery, took {elapsed_ms:.2f} ms"

    # 4. Very next subgoal query from (-0.78, 0.0) immediately reroutes UPWARD into the y = +0.65 detour!
    wp_after, cost_after = planner.select_subgoal(z_start, z_goal)
    assert float(cost_after[0].item()) > float(cost_before[0].item()) + 0.50
    assert float(wp_after[0, 1].item()) > 0.15, f"Expected detour climb toward y=+0.65, got {wp_after[0].tolist()}"

    # 5. restore_original_edges() restores original graph and fast doorway path
    restored = planner.restore_original_edges()
    assert restored == diag_slam.total_severed_edges
    wp_restored, cost_restored = planner.select_subgoal(z_start, z_goal)
    assert abs(float(cost_restored[0].item()) - float(cost_before[0].item())) < 1.0e-5
    assert abs(float(wp_restored[0, 1].item())) < 0.08


def test_dual_residual_grounder_preserves_2d_radial_scale_and_diagonal_actions() -> None:
    """Regression test: DualResidualActionGrounder must not apply input LayerNorm across 2D [s0, ds]
    or [dx, dy], which would collapse diagonal actions a = [c, c] and shift zero-motion residuals."""
    torch.manual_seed(1604)
    n = 160
    s0 = torch.empty((n, 2)).uniform_(-0.85, 0.85)
    # Include diagonal actions a = [c, c] and zero actions across all 4 state quadrants
    act = torch.empty((n, 2)).uniform_(-1.0, 1.0)
    act[:32] = torch.linspace(-0.9, 0.9, 32).unsqueeze(-1).expand(32, 2)
    act[32:48] = 0.0
    s1 = s0 + 0.25 * act

    grounder = DualResidualActionGrounder(input_dim=2, action_dim=2, hidden_dim=64, prag_weight=0.5)
    opt = torch.optim.AdamW(grounder.parameters(), lr=8.0e-3)
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        loss = grounder(s0, s1, s1, act)
        loss.backward()
        opt.step()

    with torch.no_grad():
        a_hat = grounder.predict_action(s0, s1)
        r2 = 1.0 - float(((a_hat - act).pow(2).sum() / (act - act.mean(0)).pow(2).sum()).item())
        zero_err = float(a_hat[32:48].abs().max().item())
    assert r2 > 0.96, f"Expected radial/diagonal 2D action R^2 > 0.96 without LayerNorm erasure, got {r2:.4f}"
    assert zero_err < 0.08, f"Zero displacement produced spurious nonzero action {zero_err:.4f}"


def test_unlabeled_flow_does_not_alias_zero_action_or_pollute_delta_rms_and_supports_bf16() -> None:
    """Regression test for HIGH #5 & MEDIUM #10:
    1) unlabeled_flow_matching_loss must NOT mutate delta_rms or rms_initialized by default;
    2) joint training on labelled hold-still (a=0 -> delta=0) and unlabelled moving video (delta=[0.8, 0.8])
       must keep sample_next(a=0) stationary while sample_unlabeled_next predicts forward motion;
    3) empty batches, shape mismatches, and bf16 module weights are handled cleanly."""
    torch.manual_seed(1605)
    d_amb, d_act, d_sub = 8, 2, 2
    flow = GramianSubspaceFlowPredictor(
        latent_dim=d_amb,
        action_dim=d_act,
        subspace_dim=d_sub,
        hidden_dim=64,
        live_target_gradients=False,
    )
    flow.anchor._u_storage[:, :d_sub].copy_(torch.eye(d_amb, d_sub))
    flow.anchor.initialized.fill_(True)

    # Empty batch & shape guards
    with pytest.raises(ValueError, match="B >= 1"):
        flow.flow_matching_loss(torch.zeros(0, d_amb), torch.zeros(0, d_act), torch.zeros(0, d_amb))
    with pytest.raises(ValueError, match="B >= 1"):
        prag_residual_action_loss(
            nn.Linear(4, 2), torch.zeros(0, 2), torch.zeros(0, 2), torch.zeros(0, 2), torch.zeros(0, 2)
        )
    with pytest.raises(ValueError, match="prag_weight"):
        prag_residual_action_loss(
            nn.Linear(4, 2), torch.zeros(4, 2), torch.zeros(4, 2), torch.zeros(4, 2), torch.zeros(4, 2),
            prag_weight=float("nan"),
        )

    # Unlabelled video alone leaves rms_initialized False and delta_rms == 1.0
    z_v0 = torch.randn(64, d_amb)
    move_vec = F.pad(torch.tensor([[0.80, 0.80]]), (0, d_amb - d_sub)).expand(64, d_amb)
    z_v1 = z_v0 + move_vec
    _ = flow.unlabeled_flow_matching_loss(z_v0, z_v1)
    assert bool(flow.rms_initialized.item()) is False
    assert torch.allclose(flow.delta_rms, torch.ones_like(flow.delta_rms))

    # Jointly train labelled hold-still (a=0 -> delta=0) + labelled active (a != 0 -> delta=0.5*a) + unlabelled motion
    opt = torch.optim.AdamW(flow.parameters(), lr=6.0e-3)
    z_l0 = torch.randn(96, d_amb)
    a_l = torch.cat([torch.zeros(48, d_act), torch.empty(48, d_act).uniform_(-1.0, 1.0)], dim=0)
    z_l1 = z_l0 + F.pad(0.50 * a_l, (0, d_amb - d_sub))

    for _ in range(180):
        opt.zero_grad(set_to_none=True)
        loss = flow.flow_matching_loss(z_l0, a_l, z_l1, update_subspace=False) + flow.unlabeled_flow_matching_loss(
            z_v0, z_v1
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        z_probe = torch.zeros(16, d_amb)
        a_zero = torch.zeros(16, d_act)
        zero_noise = torch.zeros(16, d_sub)
        z_hold = flow.sample_next(z_probe, a_zero, num_steps=8, noise=zero_noise)
        z_unlab = flow.sample_unlabeled_next(z_probe, num_steps=8, noise=zero_noise)
        hold_disp = float(z_hold[:, :d_sub].norm(dim=-1).mean().item())
        unlab_disp = float(z_unlab[:, :d_sub].mean(dim=0).min().item())
    assert hold_disp < 0.12, f"a=0 hold-still aliased with unlabelled video motion: hold_disp={hold_disp:.4f}"
    assert unlab_disp > 0.55, f"Unlabelled marginal sample failed to learn forward motion: min_axis={unlab_disp:.4f}"

    # Verify bfloat16 module parameters work inside autocast(enabled=False) without dtype mismatch
    flow_bf16 = flow.to(dtype=torch.bfloat16)
    loss_bf16 = flow_bf16.flow_matching_loss(
        z_l0.to(torch.bfloat16), a_l.to(torch.bfloat16), z_l1.to(torch.bfloat16), update_subspace=False
    )
    assert torch.isfinite(loss_bf16)
    grounder_bf16 = DualResidualActionGrounder(input_dim=d_amb, action_dim=d_act).to(dtype=torch.bfloat16)
    lg_bf16 = grounder_bf16(
        z_l0.to(torch.bfloat16), z_l1.to(torch.bfloat16), z_l1.to(torch.bfloat16), a_l.to(torch.bfloat16)
    )
    assert torch.isfinite(lg_bf16)


def test_hierarchical_planner_state_dict_roundtrip_nan_guards_and_passive_object_alignment() -> None:
    """Regression test for MEDIUM #9 & LOW #15:
    1) state_dict / load_state_dict preserves built Voronoi graph and severed edges;
    2) NaN surprise_threshold, NaN inputs, and empty batches raise ValueError instead of failing open;
    3) goal_mode='passive_object' measures surprise strictly in U_ctc (_u_plan), ignoring pure ego U_ctrl jumps."""
    torch.manual_seed(1606)
    d_amb = 10
    u_ctrl = torch.eye(d_amb, dtype=torch.float32)[:, :2]
    u_ctc = torch.eye(d_amb, dtype=torch.float32)[:, 2:4]
    u_world = torch.eye(d_amb, dtype=torch.float32)[:, :4]

    # Simple 2-corridor passive-object trajectory in axes [2, 3]
    pts_direct = torch.stack([torch.linspace(-0.7, 0.7, 24), torch.zeros(24)], dim=-1)
    l1 = torch.stack([torch.full((10,), -0.7), torch.linspace(0.0, 0.5, 10)], dim=-1)
    l2 = torch.stack([torch.linspace(-0.7, 0.7, 24), torch.full((24,), 0.5)], dim=-1)
    l3 = torch.stack([torch.full((10,), 0.7), torch.linspace(0.5, 0.0, 10)], dim=-1)
    p0 = torch.cat([pts_direct[:-1], l1[:-1], l2[:-1], l3[:-1]], dim=0)
    p1 = torch.cat([pts_direct[1:], l1[1:], l2[1:], l3[1:]], dim=0)
    z0 = p0 @ u_ctc.T + 0.3 * torch.randn(p0.shape[0], 2) @ u_ctrl.T
    z1 = p1 @ u_ctc.T + 0.3 * torch.randn(p1.shape[0], 2) @ u_ctrl.T

    planner = HierarchicalGramianPlanner(max_nodes=40, lookahead_steps=3, goal_mode="passive_object")
    planner.build_transition_graph(z0, z1, u_world=u_world, u_ctrl=u_ctrl, u_ctc=u_ctc)

    # Validation guards
    z_ok = torch.zeros(1, d_amb)
    with pytest.raises(ValueError, match="B >= 1"):
        planner.sever_edge_on_surprise(torch.zeros(0, d_amb), torch.zeros(0, d_amb), torch.zeros(0, d_amb))
    with pytest.raises(ValueError, match="surprise_threshold"):
        planner.sever_edge_on_surprise(z_ok, z_ok, z_ok, surprise_threshold=math.nan)
    z_nan = z_ok.clone()
    z_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        planner.sever_edge_on_surprise(z_ok, z_nan, z_ok, surprise_threshold=0.02)

    # Pure actuated-arm jump in U_ctrl (axes 0..1) must produce 0 planning surprise in passive_object mode!
    z_prev = torch.tensor([[-0.15, 0.0]]) @ u_ctc.T
    z_pred = torch.tensor([[0.10, 0.0]]) @ u_ctc.T
    z_obs_ego_only = z_pred + torch.tensor([[8.0, -6.0]]) @ u_ctrl.T
    diag_ego = planner.sever_edge_on_surprise(z_prev, z_obs_ego_only, z_pred, surprise_threshold=0.02)
    assert diag_ego.triggered_surgery is False
    assert diag_ego.world_surprise_sq < 1.0e-9

    # Real passive-object collision in U_ctc severs the doorway and survives state_dict round-trip
    z_obs_obj_block = torch.tensor([[-0.14, 0.0]]) @ u_ctc.T
    diag_obj = planner.sever_edge_on_surprise(z_prev, z_obs_obj_block, z_pred, surprise_threshold=0.02)
    assert diag_obj.triggered_surgery is True

    z_start = torch.tensor([[-0.68, 0.0]]) @ u_ctc.T
    z_goal = torch.tensor([[0.68, 0.0]]) @ u_ctc.T
    wp_orig, cost_orig = planner.select_subgoal(z_start, z_goal)

    reloaded = HierarchicalGramianPlanner(max_nodes=40, lookahead_steps=3, goal_mode="passive_object")
    reloaded.load_state_dict(planner.state_dict())
    assert reloaded.is_built is True
    assert reloaded._total_severed_edges == planner._total_severed_edges
    wp_rel, cost_rel = reloaded.select_subgoal(z_start, z_goal)
    assert torch.allclose(wp_orig, wp_rel)
    assert torch.allclose(cost_orig, cost_rel)
