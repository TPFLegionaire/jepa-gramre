"""Intent-driven verification tests for v1.0.0 Kalman Minimal-Realization Duality (`Theorem 12`)."""

from __future__ import annotations

import torch
import torch.nn as nn

import jepa_gramreg as jg
from jepa_gramreg import (
    KalmanMinimalGramReg,
    LeRobotGramRegWorldModel,
    SupplyCoupledBalancedGramReg,
    infer_controllable_subspace,
    infer_kalman_task_subspace,
)


def test_version_is_at_least_100() -> None:
    assert tuple(int(x) for x in jg.__version__.split(".")) >= (1, 0, 0)


def test_infer_kalman_task_subspace_rescues_precontact_passive_object_under_od_mixing() -> None:
    """Encodes WHY Theorem 12 (`infer_kalman_task_subspace`) is essential for pre-contact manipulation:
    Before a robot gripper touches a resting peg or socket on a table, moving the arm joints does NOT
    move the resting peg (`B_peg = 0`, `q_peg_{t+1} = q_peg_t`), so pure Controllability Gramian (`W_H`)
    discards the peg (`rank = 2`). Because the demonstrator/policy steers the arm toward the peg
    (`a_t ~ q_peg - s_arm`), `infer_kalman_task_subspace` (`W_H + O_H`) recovers both `2D` arm joints
    and `2D` resting peg (`minimal_task_rank = 4`) while rejecting `12D` `25x`-variance background clutter,
    invariantly under arbitrary `O(16)` orthogonal rotations.
    """
    torch.manual_seed(2026)
    n, d_amb = 512, 16

    s_arm0 = torch.randn(n, 2) * 0.8
    q_peg0 = torch.randn(n, 2) * 0.7  # Resting tabletop manipuland: zero pre-contact motor derivative!
    q_bg0 = torch.randn(n, 12) * 4.0  # 25x higher variance independent background video clutter

    # Policy steers toward resting peg with exploratory motor excitation
    a_t = 0.85 * (q_peg0 - s_arm0) + 0.45 * torch.randn(n, 2)
    s_arm1 = 0.75 * s_arm0 + 0.55 * a_t + 0.06 * torch.randn(n, 2)
    q_peg1 = 0.92 * q_peg0 + 0.18 * torch.randn(n, 2)  # B_peg = 0 prior to contact + DINOv2 encoder noise!
    q_bg1 = 0.60 * q_bg0 + 3.2 * torch.randn(n, 12)

    z0_canon = torch.cat([s_arm0, q_peg0, q_bg0], dim=-1)
    z1_canon = torch.cat([s_arm1, q_peg1, q_bg1], dim=-1)

    q_rot, _ = torch.linalg.qr(torch.randn(d_amb, d_amb, dtype=torch.float64))
    qf = q_rot.to(dtype=torch.float32)
    z0_rot = z0_canon @ qf
    z1_rot = z1_canon @ qf

    true_arm_basis = qf[:2, :].T  # [16, 2]
    true_peg_basis = qf[2:4, :].T  # [16, 2]
    true_bg_basis = qf[4:, :].T  # [16, 12]

    # 1. Pure Controllability (`v0.8`/`v0.9`) sees only 2D actuated arm, missing resting 2D peg:
    u_ctrl_only, c_diag = infer_controllable_subspace(z0_rot, a_t, z1_rot, horizon=4)
    assert c_diag.inferred_rank == 2
    peg_capture_ctrl_only = float((torch.linalg.norm(true_peg_basis.T @ u_ctrl_only) ** 2 / 2.0).item())
    assert peg_capture_ctrl_only < 0.05

    # 2. Kalman Minimal-Realization (`v1.0.0`) rescues 2D resting peg AND rejects 12D 25x clutter:
    u_task, u_ctrl, u_obs, k_diag = infer_kalman_task_subspace(z0_rot, a_t, z1_rot, horizon=4)
    assert k_diag.controllable_rank == 2
    assert k_diag.observable_rank == 2
    assert k_diag.minimal_task_rank == 4
    assert u_task.shape == (16, 4) and u_ctrl.shape == (16, 2) and u_obs.shape == (16, 2)

    arm_capture = float((torch.linalg.norm(true_arm_basis.T @ u_task) ** 2 / 2.0).item())
    peg_capture = float((torch.linalg.norm(true_peg_basis.T @ u_task) ** 2 / 2.0).item())
    bg_leakage = float((torch.linalg.norm(true_bg_basis.T @ u_task) ** 2 / 4.0).item())
    assert arm_capture > 0.96
    assert peg_capture > 0.94
    assert bg_leakage < 0.06

    # 3. Exact float64 O(16) rotational invariance of canonical observability eigenvalues & projector:
    z0_rot64 = z0_canon.double() @ q_rot
    z1_rot64 = z1_canon.double() @ q_rot
    u_task_rot64, _, _, k_diag64 = infer_kalman_task_subspace(z0_rot64, a_t.double(), z1_rot64, horizon=4)
    u_task_canon, _, _, k_diag_canon = infer_kalman_task_subspace(
        z0_canon.double(), a_t.double(), z1_canon.double(), horizon=4
    )
    for r_a, r_b in zip(k_diag64.obs_canonical_r2_desc, k_diag_canon.obs_canonical_r2_desc):
        assert abs(r_a - r_b) < 1.0e-12
    p_rot = u_task_rot64 @ u_task_rot64.T
    p_expected = q_rot.T @ (u_task_canon @ u_task_canon.T) @ q_rot
    assert float(torch.linalg.norm(p_rot - p_expected).item()) < 1.0e-11


def test_kalman_minimal_gramreg_preserves_precontact_object_while_quenching_nullspace() -> None:
    """Verifies `KalmanMinimalGramReg` keeps `O(1)` variance on both actuated joints and pre-contact
    manipulands while quenching `ker W_H n ker O_H` clutter (whereas pure `W_H` quenches the manipuland).
    """
    torch.manual_seed(104)
    n, d_amb = 256, 10
    s_arm = torch.randn(n, 2) * 0.5
    q_peg = torch.randn(n, 2) * 0.5
    q_bg = torch.randn(n, 6) * 0.5
    a_t = 0.9 * (q_peg - s_arm) + 0.35 * torch.randn(n, 2)

    z_pure = torch.cat([s_arm, q_peg, q_bg], dim=-1).clone().requires_grad_(True)
    z_kalm = torch.cat([s_arm, q_peg, q_bg], dim=-1).clone().requires_grad_(True)

    reg_pure = SupplyCoupledBalancedGramReg(
        horizon=3, nullspace_weight=0.80, supply_weight=0.0, min_var_per_ctrl_dim=0.85
    )
    reg_kalm = KalmanMinimalGramReg(
        horizon=3, nullspace_weight=0.80, supply_weight=0.0, min_var_per_ctrl_dim=0.85, obs_var_weight=0.85
    )

    opt_p = torch.optim.Adam([z_pure], lr=0.08)
    opt_k = torch.optim.Adam([z_kalm], lr=0.08)

    for _ in range(40):
        opt_p.zero_grad()
        zn_p = torch.cat([0.6 * z_pure[:, :2] + 0.5 * a_t, z_pure[:, 2:4], 0.3 * z_pure[:, 4:].detach()], dim=-1)
        reg_pure(z_pure, a_t, zn_p).backward()
        opt_p.step()

        opt_k.zero_grad()
        zn_k = torch.cat([0.6 * z_kalm[:, :2] + 0.5 * a_t, z_kalm[:, 2:4], 0.3 * z_kalm[:, 4:].detach()], dim=-1)
        loss_k, diag_k = reg_kalm(z_kalm, a_t, zn_k, return_diagnostics=True)
        loss_k.backward()
        opt_k.step()

    assert diag_k.controllable_rank == 2
    assert diag_k.observable_object_rank == 2
    assert diag_k.minimal_task_rank == 4

    pure_peg_var = float(z_pure.detach()[:, 2:4].var(dim=0).mean().item())
    kalm_arm_var = float(z_kalm.detach()[:, :2].var(dim=0).mean().item())
    kalm_peg_var = float(z_kalm.detach()[:, 2:4].var(dim=0).mean().item())
    kalm_bg_var = float(z_kalm.detach()[:, 4:].var(dim=0).mean().item())

    # Pure W_H quenches the resting peg (<0.12), whereas KalmanMinimalGramReg preserves it (>0.45) and quenches clutter (<0.05)!
    assert pure_peg_var < 0.12
    assert kalm_arm_var > 0.45
    assert kalm_peg_var > 0.45
    assert kalm_bg_var < 0.05


def test_lerobot_world_model_v10_kalman_task_basis_persists_across_state_dict() -> None:
    """Verifies `LeRobotGramRegWorldModel` (`v1.0.0`) updates and persists `task_basis` in `state_dict`."""
    torch.manual_seed(55)
    enc = nn.Sequential(nn.Flatten(), nn.Linear(3 * 14 * 14, 8))
    wm = LeRobotGramRegWorldModel(
        lambda x: (enc(x), enc(x)),
        latent_dim=8,
        action_dim=2,
        subspace_dim=None,
        hidden_dim=32,
        use_kalman_minimum_realization=True,
    )
    imgs0 = torch.rand(32, 3, 14, 14)
    imgs1 = torch.clamp(imgs0 + 0.1 * torch.randn(32, 3, 14, 14), 0.0, 1.0)
    acts = torch.randn(32, 2) * 50.0 + 250.0
    out = wm.forward_transitions(imgs0, acts, imgs1)
    assert torch.isfinite(out.loss)
    assert bool(wm.task_basis_initialized.item())
    assert 1 <= int(wm.active_task_dim.item()) <= 8

    wm2 = LeRobotGramRegWorldModel(
        lambda x: (enc(x), enc(x)),
        latent_dim=8,
        action_dim=2,
        subspace_dim=None,
        hidden_dim=32,
        use_kalman_minimum_realization=True,
    )
    wm2.load_state_dict(wm.state_dict())
    assert int(wm2.active_task_dim.item()) == int(wm.active_task_dim.item())
    assert torch.allclose(wm2.task_basis, wm.task_basis)


def test_kalman_minimal_gramreg_full_complement_when_mh_strictly_less_than_d() -> None:
    """Regression test for `m * H < D` (`2 * 3 = 6 < 20`):
    Resting pre-contact Peg + Socket (`4D`, `B = 0`) live strictly outside the 6-column Krylov
    controllability span `[B, AB, A^2 B]` under noisy `O(20)` dynamics. `KalmanMinimalGramReg`
    must inspect the full `(D - d_ctrl) = 18`-dimensional SVD complement `U_ctrl^perp` (not merely
    `6 - d_ctrl` Krylov residual columns) to recover `ctrl = 2, obs = 4, minimal_task_rank = 6`.
    """
    torch.manual_seed(31415)
    n, d_amb = 512, 20
    q_mix, _ = torch.linalg.qr(torch.randn(d_amb, d_amb, dtype=torch.float64))
    qf = q_mix.float()

    arm0 = torch.randn(n, 2) * 0.9
    peg0 = torch.randn(n, 2) * 0.8
    sock0 = torch.randn(n, 2) * 0.8
    bg0 = torch.randn(n, 14) * 2.2

    stage = (torch.arange(n) % 2).float().unsqueeze(-1)
    tgt = torch.where(stage < 0.5, peg0, sock0)
    act = 0.9 * (tgt - arm0) + 0.25 * torch.randn(n, 2)
    obs_aux = act * (2.0 * stage - 1.0)

    arm1 = 0.8 * arm0 + 0.5 * act + 0.03 * torch.randn(n, 2)
    peg1 = 0.94 * peg0 + 0.14 * torch.randn(n, 2)
    sock1 = 0.94 * sock0 + 0.14 * torch.randn(n, 2)
    bg1 = 0.82 * bg0 + 1.3 * torch.randn(n, 14)

    z0 = (torch.cat([arm0, peg0, sock0, bg0], dim=-1) @ qf).requires_grad_(True)
    z1 = torch.cat([arm1, peg1, sock1, bg1], dim=-1) @ qf

    kr = KalmanMinimalGramReg(horizon=3, nullspace_weight=0.80, obs_mp_safety=1.30, force_cpu_eigh=True)
    loss, diag = kr(z0, act, z1, obs_targets=obs_aux, return_diagnostics=True)
    loss.backward()
    assert z0.grad is not None and torch.isfinite(z0.grad).all()
    assert diag.controllable_rank == 2
    assert diag.observable_object_rank == 4
    assert diag.minimal_task_rank == 6
    assert diag.quenched_null_rank == 14


def test_lerobot_v101_ctrl_vs_task_basis_ddp_and_v09_checkpoint_compat() -> None:
    """Covers reviewer audit findings:
    1. `refresh_task_basis` matches `KalmanMinimalGramReg` Lyapunov dead-zone whitening (`d_ctrl = 2 < d_task = 4`),
       persists both `ctrl_basis` and `task_basis`, and supports both `horizon=1` (`ctrl_basis`) and `horizon=2` (`task_basis`) CEM.
    2. `use_kalman_minimum_realization=False` leaves zero unused `requires_grad=True` parameters (DDP-safe).
    3. Uninitialized `subspace_flow.anchor` (`subspace_dim=None`) does not truncate latents in `plan_action_cem`.
    4. `v0.9.0`-style `state_dict` (missing `ctrl_basis_full`, `task_basis_full`, `obs_action_head.*`) loads cleanly.
    """
    torch.manual_seed(404)
    enc_pure = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 10))
    wm_pure = LeRobotGramRegWorldModel(
        lambda x: (enc_pure(x), enc_pure(x)),
        latent_dim=10,
        action_dim=2,
        subspace_dim=None,
        hidden_dim=32,
        enable_subspace_flow=True,
        use_kalman_minimum_realization=False,
    )
    wm_pure.encoder_module = enc_pure
    assert wm_pure.obs_action_head is None

    # Before any forward pass, uninitialized subspace_flow.anchor must NOT truncate latents:
    im_pair = torch.rand(2, 3, 8, 8)
    act_pre = wm_pure.plan_action_cem(im_pair[:1], im_pair[1:], horizon=1, num_samples=16)
    assert act_pre.shape == (1, 2) and torch.isfinite(act_pre).all()

    # Every trainable parameter receives a non-None gradient in a standard forward/backward step (DDP-safe):
    imgs0 = torch.rand(32, 3, 8, 8)
    imgs1 = torch.clamp(imgs0 + 0.1 * torch.randn(32, 3, 8, 8), 0.0, 1.0)
    acts = torch.randn(32, 2) * 40.0 + 250.0
    out_p = wm_pure.forward_transitions(imgs0, acts, imgs1)
    out_p.loss.backward()
    for name, p in wm_pure.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Unused trainable parameter under DDP: {name}"

    # Distinct ctrl_basis (rank=2) vs task_basis (rank=4) on pre-contact passive object transitions:
    wm_k = LeRobotGramRegWorldModel(
        lambda x: (enc_pure(x), enc_pure(x)),
        latent_dim=10,
        action_dim=2,
        subspace_dim=None,
        hidden_dim=32,
        enable_subspace_flow=False,
        use_kalman_minimum_realization=True,
    )
    n_s = 256
    s_arm = torch.randn(n_s, 2) * 0.8
    q_peg = torch.randn(n_s, 2) * 0.8
    q_bg = torch.randn(n_s, 6) * 0.03  # Semi-quenched null channels: tests Lyapunov dead-zone parity!
    u_act = 0.9 * (q_peg - s_arm) + 0.35 * torch.randn(n_s, 2)
    z0_s = torch.cat([s_arm, q_peg, q_bg], dim=-1)
    z1_s = torch.cat(
        [
            0.75 * s_arm + 0.55 * u_act + 0.04 * torch.randn(n_s, 2),
            0.94 * q_peg + 0.12 * torch.randn(n_s, 2),
            0.30 * q_bg + 0.01 * torch.randn(n_s, 6),
        ],
        dim=-1,
    )
    d_task = wm_k.refresh_task_basis(z0_s, u_act, z1_s)
    assert d_task == 4
    assert wm_k.ctrl_basis.shape == (10, 2)
    assert wm_k.task_basis.shape == (10, 4)

    a_h1 = wm_k.plan_action_cem(im_pair[:1], im_pair[1:], horizon=1, num_samples=16)
    a_h2 = wm_k.plan_action_cem(im_pair[:1], im_pair[1:], horizon=2, num_samples=16)
    assert a_h1.shape == (1, 2) and a_h2.shape == (1, 2)

    # Simulate loading a v0.9.0 state_dict lacking v1.0+ basis buffers and obs_action_head:
    v09_sd = {
        k: v
        for k, v in wm_k.state_dict().items()
        if not k.startswith(("ctrl_basis", "active_ctrl", "task_basis", "active_task", "obs_action_head"))
    }
    wm_loaded = LeRobotGramRegWorldModel(
        lambda x: (enc_pure(x), enc_pure(x)),
        latent_dim=10,
        action_dim=2,
        subspace_dim=None,
        hidden_dim=32,
        enable_subspace_flow=False,
        use_kalman_minimum_realization=True,
    )
    wm_loaded.load_state_dict(v09_sd, strict=True)


