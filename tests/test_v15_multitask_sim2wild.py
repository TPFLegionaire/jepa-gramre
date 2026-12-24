"""Intent-verifying tests for v1.5.0 Multi-Task Shared-Actuator Gramian Co-Training & Sim-to-Wild Invariance (Theorem 17)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import jepa_gramreg as jg
from jepa_gramreg.multitask import (
    MultiTaskSharedActuatorGramReg,
    infer_multitask_world_subspace,
)
from jepa_gramreg.numerics import bn_free_logdet_capacity
from jepa_gramreg.subspace_flow import infer_controllable_subspace


def test_version_v150_and_public_multitask_exports() -> None:
    assert tuple(int(x) for x in jg.__version__.split(".")) >= (1, 5, 0)
    assert hasattr(jg, "MultiTaskSubspaceDiagnostics")
    assert hasattr(jg, "MultiTaskGramRegDiagnostics")
    assert hasattr(jg, "MultiTaskSharedActuatorGramReg")
    assert hasattr(jg, "infer_multitask_world_subspace")
    assert hasattr(jg, "multitask_sim2wild_gramreg_loss")


def test_multitask_shared_actuator_cotraining_recovers_fine_joint_missed_by_single_task() -> None:
    """Theorem 17.1: Pooling M=6 tasks (6*48=288 transitions) shrinks the Wishart MP edge >4x, rescuing a weak fine joint."""
    g = torch.Generator().manual_seed(2026171)
    n_per_task = 48
    m_tasks = 6
    d_amb = 6

    z0_list = []
    u0_list = []
    z1_list = []
    tid_list = []

    # Orthonormal embedding into R^6 so test is O(D)-nontrivial (not axis-aligned!)
    q_rot, _ = torch.linalg.qr(torch.randn((d_amb, d_amb), generator=g, dtype=torch.float64))
    q_rot = q_rot.to(dtype=torch.float32)

    for m in range(m_tasks):
        # 2 strong coarse joints + 1 weak fine wrist/gripper joint whose 1-task SNR lies strictly below
        # the single-task N=48 Marchenko-Pastur edge, yet clears the M*N=288 pooled shared-actuator edge!
        arm0 = torch.randn((n_per_task, 3), generator=g) * 0.65
        act_bias = torch.tensor([[0.6 * (m - 2.0), -0.5 * (m - 2.0), 0.0]])
        act = torch.randn((n_per_task, 3), generator=g) * 1.0 + act_bias
        gains = torch.tensor([[0.75, 0.70, 0.072]])
        damping = torch.tensor([[0.75, 0.75, 0.60]])
        noise_arm = torch.randn((n_per_task, 3), generator=g) * torch.tensor([[0.04, 0.04, 0.18]])
        arm1 = arm0 * damping + (act - act_bias) * gains + noise_arm

        # Distinct per-task static fixture offsets + uncontrolled Sim-to-Wild table-shader noise!
        fixture_offset = torch.zeros((1, d_amb))
        fixture_offset[0, 3 + (m % 3)] = 6.0 * ((-1.0) ** m)
        clutter0 = torch.randn((n_per_task, d_amb - 3), generator=g) * 1.5
        clutter1 = 0.10 * clutter0 + torch.randn((n_per_task, d_amb - 3), generator=g) * 1.48

        raw0 = torch.cat([arm0, clutter0], dim=-1) + fixture_offset
        raw1 = torch.cat([arm1, clutter1], dim=-1) + fixture_offset
        z0_list.append(raw0 @ q_rot.T)
        z1_list.append(raw1 @ q_rot.T)
        u0_list.append(act)
        tid_list.append(torch.full((n_per_task,), m, dtype=torch.long))

    q_fine = q_rot[:, 2:3]  # True ambient direction of the 3rd fine wrist/gripper joint

    # Single-task (N=48) fails to clear the finite-sample Marchenko-Pastur edge on the 3rd fine joint!
    u_single, single_diag = infer_controllable_subspace(z0_list[0], u0_list[0], z1_list[0], horizon=1)
    single_fine_align = float((u_single.T @ q_fine).norm().item())
    assert single_diag.inferred_rank == 2, f"Expected single-task N=48 to miss fine 3rd joint, got {single_diag}"
    assert single_fine_align < 0.30, f"Expected single-task basis to miss fine joint, got align={single_fine_align:.3f}"

    # 6-Task Shared-Actuator Co-Training (6*48 = 288 transitions, per-task fixture offsets centered) recovers all 3 joints!
    z0_all = torch.cat(z0_list, dim=0)
    u0_all = torch.cat(u0_list, dim=0)
    z1_all = torch.cat(z1_list, dim=0)
    tid_all = torch.cat(tid_list, dim=0)

    _, u_ctrl_mt, _, mt_diag = infer_multitask_world_subspace(
        z0_all,
        u0_all,
        z1_all,
        task_ids=tid_all,
        horizon=1,
    )
    assert mt_diag.controllable_rank == 3, f"Expected 6-task co-training to recover all 3 joints, got {mt_diag}"
    assert mt_diag.shared_ctrl_mp_threshold < 0.25 * mt_diag.single_task_equiv_mp_threshold

    mt_fine_align = float((u_ctrl_mt.T @ q_fine).norm().item())
    assert mt_fine_align > 0.85, f"Expected 6-task co-training to recover fine joint, got align={mt_fine_align:.3f}"


def test_per_task_object_observability_union_preserves_undiluted_task_objects_and_rejects_table_clutter() -> None:
    """Theorem 17.2-17.3: Task 0 attends Object A, Task 1 attends Object B, Task 2 attends Object C; union recovers all 3 and rejects clutter."""
    g = torch.Generator().manual_seed(2026172)
    n_m = 160
    d_amb = 14
    q_rot, _ = torch.linalg.qr(torch.randn((d_amb, d_amb), generator=g, dtype=torch.float64))
    q_rot = q_rot.to(dtype=torch.float32)

    z0_parts, u0_parts, z1_parts, tid_parts = [], [], [], []
    for m in range(3):
        arm0 = torch.randn((n_m, 2), generator=g) * 0.6
        # Three distinct resting pre-contact objects (B_obj = 0!)
        objs0 = torch.randn((n_m, 3), generator=g) * 0.8
        objs1 = 0.995 * objs0 + 0.01 * torch.randn((n_m, 3), generator=g)
        # Task m steers arm toward Object m ONLY (leaving the other 2 objects ignored during Task m!)
        target_m = objs0[:, m : m + 1]
        act = torch.cat(
            [
                0.85 * (target_m - arm0[:, 0:1]) + 0.25 * torch.randn((n_m, 1), generator=g),
                -0.70 * arm0[:, 1:2] + 0.30 * torch.randn((n_m, 1), generator=g),
            ],
            dim=-1,
        )
        arm1 = 0.80 * arm0 + 0.55 * act + 0.02 * torch.randn((n_m, 2), generator=g)
        # 9 high-variance Sim-to-Wild table-color / shader / backdrop clutter dimensions (B=0, O_H=0 in every task!)
        clut0 = torch.randn((n_m, d_amb - 5), generator=g) * 3.2
        clut1 = 0.95 * clut0 + 0.85 * torch.randn((n_m, d_amb - 5), generator=g)

        z0_parts.append(torch.cat([arm0, objs0, clut0], dim=-1) @ q_rot.T)
        z1_parts.append(torch.cat([arm1, objs1, clut1], dim=-1) @ q_rot.T)
        u0_parts.append(act)
        tid_parts.append(torch.full((n_m,), m, dtype=torch.long))

    u_world, u_ctrl, u_obj, diag = infer_multitask_world_subspace(
        torch.cat(z0_parts, dim=0),
        torch.cat(u0_parts, dim=0),
        torch.cat(z1_parts, dim=0),
        task_ids=torch.cat(tid_parts, dim=0),
        horizon=4,
    )
    assert diag.controllable_rank == 2
    assert diag.per_task_object_ranks == (1, 1, 1), f"Expected 1 distinct object per task, got {diag}"
    assert diag.union_object_rank == 3, f"Expected 3-object orthogonal union, got {diag}"
    assert diag.world_rank == 5

    # Clutter energy leakage into U_world must be near zero (< 0.05)
    true_clutter_basis = q_rot[:, 5:]
    clutter_leak = float((u_world.T @ true_clutter_basis).square().sum().item()) / float(true_clutter_basis.shape[1])
    assert clutter_leak < 0.04, f"Sim-to-Wild clutter leaked into U_world: {clutter_leak:.4f}"


def test_sim_to_wild_gramreg_quenches_digital_twin_table_color_shortcut_where_sadl_overfits() -> None:
    """Theorem 17.3: Action-blind SADL retains digital-twin table color correlations and collapses under table color swap; MultiTaskSharedActuatorGramReg stays invariant."""
    torch.manual_seed(2026173)
    g = torch.Generator().manual_seed(2026173)
    n = 320
    # Physical state: 2D arm + 2D block; Digital-Twin Sim Table has constant white shader offset + collinear tint
    arm0 = torch.randn((n, 2), generator=g) * 0.7
    obj0 = torch.randn((n, 2), generator=g) * 0.7
    act = 0.8 * (obj0 - arm0) + 0.35 * torch.randn((n, 2), generator=g)
    arm1 = 0.82 * arm0 + 0.50 * act + 0.02 * torch.randn((n, 2), generator=g)
    obj1 = 0.99 * obj0 + 0.01 * torch.randn((n, 2), generator=g)

    # Simulated digital-twin table features (Theorem 17.3 & Theorem 13):
    # (a) 2 constant white-table color channels (s_table = +2.5 in sim -> -3.5 dark blue/wood in wild!),
    # (b) 2 quadratic ego-holonomic table glare channels psi(arm) = arm^2,
    # (c) 2 high-variance uncontrolled background shader channels!
    white_table0 = torch.full((n, 2), 2.5) + 0.02 * torch.randn((n, 2), generator=g)
    white_table1 = white_table0 + 0.005 * torch.randn((n, 2), generator=g)
    ego_glare0 = 1.25 * (arm0 ** 2) + 0.02 * torch.randn((n, 2), generator=g)
    ego_glare1 = 1.25 * (arm1 ** 2) + 0.02 * torch.randn((n, 2), generator=g)
    bg_tex0 = torch.randn((n, 2), generator=g) * 3.0
    bg_tex1 = 0.95 * bg_tex0 + 0.75 * torch.randn((n, 2), generator=g)
    sim_table0 = torch.cat([white_table0, ego_glare0, bg_tex0], dim=-1)
    sim_table1 = torch.cat([white_table1, ego_glare1, bg_tex1], dim=-1)
    h0_sim = torch.cat([arm0, obj0, sim_table0], dim=-1)
    h1_sim = torch.cat([arm1, obj1, sim_table1], dim=-1)
    tids = torch.zeros((n,), dtype=torch.long)

    # Target in sim has non-zero baseline offset (+1.5, -1.2), which digital-twin BC/SADL absorbs into constant white_table (+2.5)!
    target_sim = (obj0 - arm0) + torch.tensor([[1.5, -1.2]])

    # 1) Action-blind SADL projector (matched bias=True, 180 steps, and identical split LR / weight_decay!)
    proj_sadl = nn.Linear(10, 8, bias=True)
    readout_sadl = nn.Linear(8, 2, bias=True)
    opt_sadl = torch.optim.AdamW(
        [
            {"params": proj_sadl.parameters(), "lr": 2.0e-2, "weight_decay": 1.0e-2},
            {"params": readout_sadl.parameters(), "lr": 1.5e-2, "weight_decay": 1.0e-2},
        ],
    )
    for _ in range(180):
        opt_sadl.zero_grad()
        z0_s = proj_sadl(h0_sim)
        cap_k, dec_l = bn_free_logdet_capacity(z0_s)
        loss_s = ((readout_sadl(z0_s) - target_sim).square().mean()) + 0.6 * ((1.0 - cap_k) ** 2 + dec_l)
        loss_s.backward()
        opt_sadl.step()

    # 2) MultiTaskSharedActuatorGramReg pre-projector anchor alignment + U_world readout (identical bias=True, 180 steps, LR, & weight_decay!)
    proj_gram = nn.Linear(10, 8, bias=True)
    readout_gram = nn.Linear(8, 2, bias=True)
    reg_mt = MultiTaskSharedActuatorGramReg(horizon=4, window_size=0, supply_weight=0.0)
    opt_gram = torch.optim.AdamW(
        [
            {"params": proj_gram.parameters(), "lr": 2.0e-2, "weight_decay": 1.0e-2},
            {"params": readout_gram.parameters(), "lr": 1.5e-2, "weight_decay": 1.0e-2},
        ],
    )
    u_w_last = torch.eye(8)
    for _ in range(180):
        opt_gram.zero_grad()
        z0_g = proj_gram(h0_sim)
        z1_g = proj_gram(h1_sim)
        l_g, diag_g = reg_mt(z0_g, act, z1_g, task_ids=tids, h_t=h0_sim, h_next=h1_sim, return_diagnostics=True)
        u_w_last = torch.eye(8)[:, : max(1, diag_g.world_rank)]
        z0_proj = (z0_g.detach() @ u_w_last) @ u_w_last.T
        l_ro = (readout_gram(z0_proj) - target_sim).square().mean()
        (l_g + l_ro).backward()
        opt_gram.step()

    # Evaluate zero-shot Sim-to-Wild when white table (+2.5) swaps to dark blue table (-3.5), glare flips, and texture shifts!
    h0_wild = h0_sim.clone()
    h0_wild[:, 4:6] = -3.5
    h0_wild[:, 6:8] = -ego_glare0
    h0_wild[:, 8:10] = h0_sim[:, 8:10] + 8.0

    with torch.no_grad():
        z_sadl_clean = proj_sadl(h0_sim)
        z_sadl_wild = proj_sadl(h0_wild)
        sadl_latent_drift = float((z_sadl_wild - z_sadl_clean).norm(dim=-1).mean().item())
        sadl_clean_mse = float((readout_sadl(z_sadl_clean) - target_sim).square().mean().item())
        sadl_wild_mse = float((readout_sadl(z_sadl_wild) - target_sim).square().mean().item())

        z_gram_clean = (proj_gram(h0_sim) @ u_w_last) @ u_w_last.T
        z_gram_wild = (proj_gram(h0_wild) @ u_w_last) @ u_w_last.T
        gram_latent_drift = float((z_gram_wild - z_gram_clean).norm(dim=-1).mean().item())
        gram_wild_mse = float((readout_gram(z_gram_wild) - target_sim).square().mean().item())

    # Theorem 17.3(a): Digital-twin illusion (SADL looks great on matched white table, then collapses on wild table swap!)
    assert sadl_clean_mse < 0.05, f"Expected SADL to succeed on clean matched digital twin, got {sadl_clean_mse}"
    assert sadl_latent_drift > 5.0, f"Expected action-blind SADL latent to drift strongly under Sim-to-Wild shift, got {sadl_latent_drift}"
    assert sadl_wild_mse > 1.5, f"Expected action-blind SADL readout to fail under Sim-to-Wild table swap, got {sadl_wild_mse}"
    assert gram_latent_drift < 0.12 * sadl_latent_drift, (
        f"Expected >8x Sim-to-Wild latent drift suppression vs SADL, got {gram_latent_drift:.3f} vs {sadl_latent_drift:.3f}"
    )
    assert gram_wild_mse < 0.025 * sadl_wild_mse and gram_wild_mse < 0.18, (
        f"Expected >40x lower Sim-to-Wild readout MSE vs SADL (<0.18), got {gram_wild_mse:.4f} vs SADL={sadl_wild_mse:.4f}"
    )


def test_multitask_complementary_stereo_undiluted_observability_rescue() -> None:
    """Theorem 17.2 + Stereo: per-task observability rescue avoids (1/M)^2 dilution on 3D target Z heights."""
    from jepa_gramreg.belief import infer_complementary_stereo_subspace

    torch.manual_seed(20261704)
    n_per_task = 160
    m_tasks = 3
    n = n_per_task * m_tasks
    tids = torch.arange(m_tasks).repeat_interleave(n_per_task)

    # Overhead camera sees 2D XY of EE + 3 objects; side camera sees XY + 3D Z of EE + 3 objects + 4D wall clutter
    ee_xy = torch.randn(n, 2)
    ee_z = torch.randn(n, 1)
    obj_xy = torch.randn(n, 6)
    obj_z = torch.randn(n, 3)

    # Action in task m moves EE toward task m's object (including its 3D Z height!), leaving other 2 objects unreferenced
    a_xy = torch.zeros(n, 2)
    a_z = torch.zeros(n, 1)
    for m in range(m_tasks):
        sl = tids == m
        a_xy[sl] = 0.85 * (obj_xy[sl, 2 * m : 2 * m + 2] - ee_xy[sl]) + 0.15 * torch.randn(n_per_task, 2)
        a_z[sl] = 0.85 * (obj_z[sl, m : m + 1] - ee_z[sl]) + 0.15 * torch.randn(n_per_task, 1)
    act = torch.cat([a_xy, a_z], dim=-1)

    ee_xy1 = ee_xy + 0.65 * a_xy + 0.03 * torch.randn(n, 2)
    ee_z1 = ee_z + 0.65 * a_z + 0.03 * torch.randn(n, 1)
    obj_xy1 = obj_xy + 0.01 * torch.randn(n, 6)
    obj_z1 = obj_z + 0.01 * torch.randn(n, 3)

    clutter0 = 2.0 * torch.randn(n, 4)
    clutter1 = 0.4 * clutter0 + 1.8 * torch.randn(n, 4)

    prim0 = torch.cat([ee_xy, obj_xy], dim=-1)
    prim1 = torch.cat([ee_xy1, obj_xy1], dim=-1)
    aux0 = torch.cat([ee_xy, ee_z, obj_xy, obj_z, clutter0], dim=-1)
    aux1 = torch.cat([ee_xy1, ee_z1, obj_xy1, obj_z1, clutter1], dim=-1)

    # Without task_ids, cross-task (1/3)^2 = 1/9 observability dilution misses some task target Z axes
    _, _, diag_pooled = infer_complementary_stereo_subspace(
        prim0, prim1, aux0, aux1, act, max_complementary_dim=5, task_ids=None
    )
    u_mt, _, diag_mt = infer_complementary_stereo_subspace(
        prim0, prim1, aux0, aux1, act, max_complementary_dim=5, task_ids=tids
    )

    # True complementary 3D stereo dimensions are [ee_z (idx 2), obj0_z (idx 9), obj1_z (idx 10), obj2_z (idx 11)] = 4 dims!
    assert diag_pooled.complementary_rank < 4, (
        f"Expected pooled task-blind observability dilution to miss >=1 task target Z axis, got {diag_pooled}"
    )
    assert diag_mt.complementary_rank == 4, (
        f"Expected exact 4D stereo rank (ee_z + 3 task target Zs, rejecting 4D clutter), got {diag_mt} (pooled={diag_pooled})"
    )
    clutter_leak = float(u_mt[12:, :].norm().item())
    assert clutter_leak < 0.12, f"Expected near-zero clutter leak into stereo subspace, got {clutter_leak:.3f}"


def test_multitask_validation_and_single_window_update_guard() -> None:
    """Reject negative task_ids across core/stereo APIs and honor update_window=False without double insertion."""
    from jepa_gramreg.belief import infer_complementary_stereo_subspace

    z0 = torch.randn(32, 6)
    a0 = torch.randn(32, 2)
    z1 = torch.randn(32, 6)
    bad_tids = torch.zeros(32, dtype=torch.long)
    bad_tids[3] = -1

    with pytest.raises(ValueError, match="non-negative"):
        infer_multitask_world_subspace(z0, a0, z1, task_ids=bad_tids)
    with pytest.raises(ValueError, match="non-negative"):
        infer_complementary_stereo_subspace(z0, z1, z0, z1, a0, task_ids=bad_tids)

    reg = MultiTaskSharedActuatorGramReg(window_size=128)
    reg.train()
    good_tids = torch.zeros(20, dtype=torch.long)
    reg._update_and_get_window(z0[:20], a0[:20], z1[:20], good_tids)
    assert reg._buf_z0 is not None and int(reg._buf_z0.shape[0]) == 20
    _ = reg(z0[:20], a0[:20], z1[:20], task_ids=good_tids, update_window=False)
    assert int(reg._buf_z0.shape[0]) == 20, "update_window=False must not double-insert rows after DDP gather!"


