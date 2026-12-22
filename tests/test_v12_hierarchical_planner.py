"""Unit tests for v1.2.0 HierarchicalGramianPlanner (H-JEPA, Theorem 14) and unified zero-contact auto-mode."""

from __future__ import annotations

import torch

from jepa_gramreg import (
    HierarchicalGramianPlanner,
    filter_macro_slow_modes_in_world,
    infer_contact_transitive_subspace,
)


def _step_u_barrier_world(xy: torch.Tensor, action: torch.Tensor, step_size: float = 0.14) -> torch.Tensor:
    """2D workspace with a horizontal barrier at y in [-0.06, +0.06] for x in [-0.52, +0.52]."""
    nxt = torch.clamp(xy + step_size * torch.clamp(action, -1.0, 1.0), -0.92, 0.92)
    # Block crossing or entering the barrier slab |y| < 0.065 when |x| < 0.52
    x0, y0 = xy[:, 0], xy[:, 1]
    x1, y1 = nxt[:, 0], nxt[:, 1]
    in_x_slab = (x1.abs() < 0.52) | ((x0.abs() < 0.50) & (x1.abs() < 0.50))
    crossed_up = (y0 <= -0.065) & (y1 > -0.065) & in_x_slab
    crossed_dn = (y0 >= 0.065) & (y1 < 0.065) & in_x_slab
    inside_side = (y0.abs() < 0.065) & (x1.abs() < 0.52)
    y_res = torch.where(crossed_up, torch.full_like(y1, -0.066), y1)
    y_res = torch.where(crossed_dn, torch.full_like(y_res, 0.066), y_res)
    x_res = torch.where(
        inside_side,
        torch.where(x0 >= 0.0, torch.clamp(x1, min=0.525), torch.clamp(x1, max=-0.525)),
        x1,
    )
    return torch.stack([x_res, y_res], dim=-1)


def test_filter_macro_slow_modes_quenches_ultra_slow_nullspace_and_is_od_invariant() -> None:
    """Theorem 14 Part 1: ultra-slow high-variance background drift in ker W_H receives 0 macro score."""
    g = torch.Generator().manual_seed(1201)
    n, d_amb = 512, 16
    s0 = torch.randn((n, 2), generator=g, dtype=torch.float64)
    s1 = 0.88 * s0 + 0.35 * torch.randn((n, 2), generator=g, dtype=torch.float64)
    # 14D uncontrollable slow drift (persistence R^2 ~ 0.998, 25x variance -> hijacks ambient H-JEPA!)
    bg0 = torch.randn((n, 14), generator=g, dtype=torch.float64) * 5.0
    bg1 = 0.999 * bg0 + 0.10 * torch.randn((n, 14), generator=g, dtype=torch.float64)

    raw0 = torch.cat([s0, bg0], dim=-1)
    raw1 = torch.cat([s1, bg1], dim=-1)
    u_true = torch.eye(d_amb, dtype=torch.float64)[:, :2]

    q_orth, _ = torch.linalg.qr(torch.randn((d_amb, d_amb), generator=g, dtype=torch.float64))
    z0_rot = raw0 @ q_orth
    z1_rot = raw1 @ q_orth
    u_rot = q_orth.T @ u_true

    u_m1, w_r2_1, null_r2_1 = filter_macro_slow_modes_in_world(raw0, raw1, u_true)
    u_m2, w_r2_2, null_r2_2 = filter_macro_slow_modes_in_world(z0_rot, z1_rot, u_rot)

    assert null_r2_1 > 0.99
    assert 0.60 < w_r2_1 < null_r2_1
    assert abs(w_r2_1 - w_r2_2) < 1.0e-11
    assert abs(null_r2_1 - null_r2_2) < 1.0e-11
    # Check O(16) covariance equivariance of sorted macro basis
    proj1 = u_m1 @ u_m1.T
    proj2 = q_orth @ (u_m2 @ u_m2.T) @ q_orth.T
    assert float((proj1 - proj2).abs().max().item()) < 1.0e-11


def test_hierarchical_planner_bypasses_thin_dead_end_wall_where_greedy_euclidean_stalls() -> None:
    """Theorem 14 Part 2: thin barrier blocks direct snap and routes around |x| > 0.52 to reach goal."""
    g = torch.Generator().manual_seed(1202)
    d_amb = 12
    q_orth, _ = torch.linalg.qr(torch.randn((d_amb, d_amb), generator=g, dtype=torch.float64))
    q_f = q_orth.to(dtype=torch.float32)

    # Sample reward-free random-play exploration transitions outside the barrier slab
    n_play = 2200
    xy0_raw = (torch.rand((n_play, 2), generator=g) * 2.0 - 1.0) * 0.86
    valid = ~((xy0_raw[:, 1].abs() < 0.07) & (xy0_raw[:, 0].abs() < 0.53))
    xy0 = xy0_raw[valid][:1600]
    n_use = xy0.shape[0]
    act = torch.rand((n_use, 2), generator=g) * 2.0 - 1.0
    xy1 = _step_u_barrier_world(xy0, act)

    bg0 = torch.randn((n_use, d_amb - 2), generator=g) * 4.5
    bg1 = 0.998 * bg0 + 0.15 * torch.randn((n_use, d_amb - 2), generator=g)
    z0 = torch.cat([xy0, bg0], dim=-1) @ q_f
    z1 = torch.cat([xy1, bg1], dim=-1) @ q_f
    u_world = q_f.T[:, :2]

    planner = HierarchicalGramianPlanner(
        max_nodes=128,
        lookahead_steps=3,
        direct_snap_scale=1.35,
        goal_mode="full_world",
    )
    diag = planner.build_transition_graph(z0, z1, u_world=u_world)
    assert diag.num_graph_nodes == min(128, n_use // 12)
    assert diag.detour_stretch_ratio > 1.02
    assert diag.ambient_nullspace_persistence_quenched > 0.98

    # Start directly below thin barrier (0, -0.16), goal directly above (0, +0.20): Euclidean dist is only 0.36!
    start_xy = torch.tensor([[0.0, -0.16]], dtype=torch.float32)
    goal_xy = torch.tensor([[0.0, 0.20]], dtype=torch.float32)
    z_start = torch.cat([start_xy, torch.randn((1, d_amb - 2), generator=g) * 6.0], dim=-1) @ q_f
    z_goal = torch.cat([goal_xy, torch.randn((1, d_amb - 2), generator=g) * 6.0 + 4.0], dim=-1) @ q_f

    wp0, geo0 = planner.select_subgoal(z_start, z_goal)
    # Must NOT tunnel straight across the thin wall to (0, +0.20); must steer laterally (|wp_x| > 0.18)
    assert float(geo0[0].item()) > 0.85
    assert float((wp0[0] - goal_xy[0]).norm().item()) > 0.20
    assert float(wp0[0, 0].abs().item()) > 0.18

    # Compare 28-step closed-loop execution: Greedy Euclidean vs HierarchicalGramianPlanner
    cur_greedy = start_xy.clone()
    cur_hier = start_xy.clone()
    for step_k in range(28):
        # Greedy monotone Euclidean descent pushes straight +y into the barrier dead-end!
        a_g = torch.clamp((goal_xy - cur_greedy) / 0.14, -1.0, 1.0)
        cur_greedy = _step_u_barrier_world(cur_greedy, a_g)

        z_cur_h = torch.cat(
            [cur_hier, torch.randn((1, d_amb - 2), generator=g) * 6.0 - 3.0 * (step_k % 2)],
            dim=-1,
        ) @ q_f
        sub_xy, _ = planner.select_subgoal(z_cur_h, z_goal)
        a_h = torch.clamp((sub_xy - cur_hier) / 0.14, -1.0, 1.0)
        cur_hier = _step_u_barrier_world(cur_hier, a_h)

    err_greedy = float((cur_greedy - goal_xy).norm().item())
    err_hier = float((cur_hier - goal_xy).norm().item())
    assert err_greedy > 0.25  # Trapped permanently at (0.0, -0.066)
    assert err_hier < 0.04    # Routed around |x| > 0.52 and docked cleanly!


def test_goal_ego_nuisance_masking_and_second_order_zero_contact_auto_fallback() -> None:
    """Theorem 14 Part 3 (goal ego-pose masking) + second-order Hankel rescue & zero-contact auto-mode."""
    g = torch.Generator().manual_seed(1203)
    # 1. Verify goal ego-pose masking in HierarchicalGramianPlanner
    d_amb = 8
    eye = torch.eye(d_amb)
    u_ctrl = eye[:, 0:2]
    u_ctc = eye[:, 2:4]
    u_world = eye[:, 0:4]
    n_tr = 256
    e0 = torch.randn((n_tr, 2), generator=g) * 0.5
    o0 = (torch.rand((n_tr, 2), generator=g) * 2.0 - 1.0) * 0.6
    o1 = torch.clamp(o0 + 0.12 * (torch.rand((n_tr, 2), generator=g) * 2.0 - 1.0), -0.8, 0.8)
    bg = torch.randn((n_tr, 4), generator=g) * 3.0
    z0 = torch.cat([e0, o0, bg], dim=-1)
    z1 = torch.cat([e0 + 0.1, o1, bg], dim=-1)

    planner = HierarchicalGramianPlanner(max_nodes=128, goal_mode="auto")
    planner.build_transition_graph(z0, z1, u_world=u_world, u_ctrl=u_ctrl, u_ctc=u_ctc)

    z_curr = torch.tensor([[0.1, -0.2, -0.4, -0.4, 2.0, -1.0, 0.5, 3.0]])
    z_goal_a = torch.tensor([[-0.95, -0.95, 0.35, 0.35, -4.0, 5.0, 1.0, -2.0]])
    z_goal_b = torch.tensor([[0.95, 0.95, 0.35, 0.35, 8.0, -7.0, -3.0, 4.0]])
    wp_a, cost_a = planner.select_subgoal(z_curr, z_goal_a)
    wp_b, cost_b = planner.select_subgoal(z_curr, z_goal_b)
    assert wp_a.shape == (1, 2)
    assert float((wp_a - wp_b).abs().max().item()) == 0.0
    assert float((cost_a - cost_b).abs().max().item()) == 0.0

    # 2. Verify contact-free second-order plant rescues integrated position while pruning glare & 0 passive rank
    n_f = 900
    pos0 = (torch.rand((n_f, 1), generator=g) * 2.0 - 1.0) * 0.9
    vel0 = (torch.rand((n_f, 1), generator=g) * 2.0 - 1.0) * 0.8
    act_f = (torch.rand((n_f, 1), generator=g) * 2.0 - 1.0)
    vel1 = 0.90 * vel0 + 0.75 * act_f + 0.005 * torch.randn((n_f, 1), generator=g)
    pos1 = pos0 + 0.08 * 0.5 * (vel0 + vel1) + 0.002 * torch.randn((n_f, 1), generator=g)
    v2_mu = (vel0 ** 2).mean(dim=0, keepdim=True)
    glare0 = 1.35 * vel0 + 1.25 * (vel0 ** 2 - v2_mu) + 0.05 * torch.randn((n_f, 1), generator=g)
    glare1 = 1.35 * vel1 + 1.25 * (vel1 ** 2 - v2_mu) + 0.05 * torch.randn((n_f, 1), generator=g)
    clut0 = torch.randn((n_f, 5), generator=g) * 3.5
    clut1 = 0.98 * clut0 + 0.40 * torch.randn((n_f, 5), generator=g)

    q8, _ = torch.linalg.qr(torch.randn((8, 8), generator=g))
    zf0 = torch.cat([pos0, vel0, glare0, clut0], dim=-1) @ q8
    zf1 = torch.cat([pos1, vel1, glare1, clut1], dim=-1) @ q8

    _, _, _, ctc_diag = infer_contact_transitive_subspace(zf0, act_f, zf1, horizon=6)
    assert ctc_diag.controllable_rank == 2
    assert ctc_diag.contact_transitive_rank == 0
    assert ctc_diag.world_rank == 2
    assert ctc_diag.holonomic_shadow_pruned_rank >= 1


def test_hierarchical_planner_disconnected_safe_halt_directed_edges_and_validation() -> None:
    """Verify disconnected graph safe halt (inf cost, last_reachable_mask=False), directed edges, QR, and bounds."""
    import math
    import pytest

    g = torch.Generator().manual_seed(1204)
    d_amb = 6
    # Two completely disconnected pockets: south y in [-0.8, -0.4] and north y in [+0.4, +0.8]
    s_south = torch.cat(
        [(torch.rand((60, 1), generator=g) * 0.6 - 0.3), -0.6 + 0.1 * torch.randn((60, 1), generator=g)],
        dim=-1,
    )
    s_south_next = s_south + 0.04 * torch.randn((60, 2), generator=g)
    s_north = torch.cat(
        [(torch.rand((60, 1), generator=g) * 0.6 - 0.3), 0.6 + 0.1 * torch.randn((60, 1), generator=g)],
        dim=-1,
    )
    s_north_next = s_north + 0.04 * torch.randn((60, 2), generator=g)

    z0 = torch.cat([torch.cat([s_south, s_north], dim=0), torch.randn((120, 4), generator=g)], dim=-1)
    z1 = torch.cat([torch.cat([s_south_next, s_north_next], dim=0), torch.randn((120, 4), generator=g)], dim=-1)

    # Non-orthonormal full-rank 2-column basis -> must auto-orthonormalize via QR without silently distorting metric
    u_non_orth = torch.zeros((d_amb, 2))
    u_non_orth[0, 0] = 2.5
    u_non_orth[0, 1] = 0.7
    u_non_orth[1, 1] = 1.8

    planner = HierarchicalGramianPlanner(
        max_nodes=24,
        bidirectional_kinematic_edges=False,
        fallback_to_goal_when_disconnected=False,
        goal_mode="full_world",
    )
    planner.build_transition_graph(z0, z1, u_world=u_non_orth)
    # Verify .to(dtype=...) moves internal cached tensors cleanly via _apply
    planner.to(dtype=torch.float64)
    assert planner._landmarks is not None and planner._landmarks.dtype == torch.float64

    z_cur = torch.tensor([[0.0, -0.6, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    z_goal_unreach = torch.tensor([[0.0, 0.6, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    wp, geo = planner.select_subgoal(z_cur, z_goal_unreach)
    assert math.isinf(float(geo[0].item()))
    assert planner.last_reachable_mask is not None
    assert bool(planner.last_reachable_mask[0].item()) is False
    # Safe halt: subgoal must remain at current projected state, NOT jump across the unbridged wall!
    cur_proj = z_cur.to(dtype=torch.float64) @ planner._u_plan
    assert torch.allclose(wp.to(dtype=torch.float64), cur_proj, atol=1.0e-5)

    # Verify directed one-way drop (bidirectional_kinematic_edges=False) blocks uphill reverse path
    x_chain0 = torch.linspace(-0.8, 0.6, 40).unsqueeze(-1)
    x_chain1 = x_chain0 + 0.12
    z_dir0 = torch.cat([x_chain0, torch.zeros((40, 5))], dim=-1)
    z_dir1 = torch.cat([x_chain1, torch.zeros((40, 5))], dim=-1)
    p_dir = HierarchicalGramianPlanner(
        max_nodes=10,
        bidirectional_kinematic_edges=False,
        direct_snap_scale=0.5,
        goal_mode="full_world",
    )
    p_dir.build_transition_graph(z_dir0, z_dir1, u_world=torch.eye(d_amb)[:, :1])
    _, geo_down = p_dir.select_subgoal(
        torch.tensor([[-0.75, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        torch.tensor([[0.65, 0.0, 0.0, 0.0, 0.0, 0.0]]),
    )
    _, geo_up = p_dir.select_subgoal(
        torch.tensor([[0.65, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        torch.tensor([[-0.75, 0.0, 0.0, 0.0, 0.0, 0.0]]),
    )
    assert math.isfinite(float(geo_down[0].item()))
    assert math.isinf(float(geo_up[0].item()))

    # Verify min_contact_event_fraction bounds check
    for bad_frac in (-0.05, 1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_contact_event_fraction"):
            infer_contact_transitive_subspace(
                torch.randn(32, 4),
                torch.randn(32, 2),
                torch.randn(32, 4),
                min_contact_event_fraction=bad_frac,
            )

