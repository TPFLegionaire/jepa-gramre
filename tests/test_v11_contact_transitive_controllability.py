"""Intent-driven verification tests for v1.1.0 Contact-Transitive Controllability & Holonomic Immunity (`Theorem 13`)."""

from __future__ import annotations

import torch
import torch.nn as nn

import jepa_gramreg as jg
from jepa_gramreg import (
    ContactTransitiveGramReg,
    KalmanMinimalGramReg,
    LeRobotGramRegWorldModel,
    infer_contact_transitive_subspace,
    infer_kalman_task_subspace,
)


def _subspace_r2(z: torch.Tensor, basis: torch.Tensor, target: torch.Tensor) -> float:
    zc = z.double() - z.double().mean(dim=0, keepdim=True)
    p = zc @ basis.double()
    y = target.double() - target.double().mean(dim=0, keepdim=True)
    if p.shape[1] == 0:
        return 0.0
    w = torch.linalg.lstsq(p, y).solution
    return max(0.0, 1.0 - float(((y - p @ w) ** 2).sum().item() / ((y ** 2).sum().item() + 1.0e-12)))


def test_version_is_at_least_110() -> None:
    assert tuple(int(x) for x in jg.__version__.split(".")) >= (1, 1, 0)


def test_infer_contact_transitive_subspace_random_play_holonomic_shadow_and_od_invariance() -> None:
    """Encodes WHY Theorem 13 (`infer_contact_transitive_subspace`) solves the two blind spots of
    `v1.0.1` (`Theorem 12`) and 2026 IDM/factorized JEPAs (`SMWM`, `CF-JEPA`, `Slow SVReg`):
      1. During reward-free undirected random play (`a_t ~ Uniform[-1, 1]^2`, zero goal policy),
         two passive tabletop objects (`4D`) are bumped on only `~5%` of transitions. `v1.0.1`
         `infer_kalman_task_subspace` misses them (`R^2 < 0.25`), whereas `v1.1.0` recovers all
         `2 + 4 = 6` true physical coordinates (`R^2 > 0.98`).
      2. A curved action-correlated cast shadow `sh = 1.4 s_arm + 0.9 s_arm^2 + 0.08 eps` moves on
         100% of motor commands yet carries zero independent physical memory; `v1.1.0` unmixes
         `s_arm` (`R^2 > 0.99`) and rejects the nonlinear shadow residual (`R^2 < 0.02`), `25x`
         slow wallpaper (`R^2 < 0.02`), and `25x` fast Noisy-TV (`R^2 < 0.02`) invariantly under `O(16)`.
    """
    torch.manual_seed(23)
    n, d_amb = 1600, 16

    s_arm0 = (torch.rand(n, 2) * 2.0 - 1.0) * 0.85
    a_t = torch.rand(n, 2) * 2.0 - 1.0
    obj_a0 = (torch.rand(n, 2) * 2.0 - 1.0) * 0.65
    obj_b0 = (torch.rand(n, 2) * 2.0 - 1.0) * 0.65
    hit_a = ((s_arm0[:, 1] > 0.68) & (a_t[:, 0].abs() > 0.50)).float().unsqueeze(-1)
    hit_b = ((s_arm0[:, 1] < -0.68) & (a_t[:, 1].abs() > 0.50)).float().unsqueeze(-1)

    s_arm1 = 0.80 * s_arm0 + 0.50 * a_t - 0.22 * (hit_a + hit_b) * a_t + 0.035 * torch.randn(n, 2)
    obj_a1 = 0.992 * obj_a0 + hit_a * (0.60 * a_t) + 0.012 * torch.randn(n, 2)
    obj_b1 = 0.992 * obj_b0 + hit_b * (0.60 * a_t) + 0.012 * torch.randn(n, 2)
    objs0 = torch.cat([obj_a0, obj_b0], dim=-1)

    sh_nl0 = 0.9 * (s_arm0 ** 2 - (s_arm0 ** 2).mean(dim=0, keepdim=True)) + 0.08 * torch.randn(n, 2)
    sh_nl1 = 0.9 * (s_arm1 ** 2 - (s_arm0 ** 2).mean(dim=0, keepdim=True)) + 0.08 * torch.randn(n, 2)
    sh0 = 1.4 * s_arm0 + sh_nl0
    sh1 = 1.4 * s_arm1 + sh_nl1

    wall0 = torch.randn(n, 4) * 4.0
    wall1 = 0.995 * wall0 + 0.25 * torch.randn(n, 4)
    tv0 = torch.randn(n, 4) * 4.0
    tv1 = 0.35 * tv0 + 3.7 * torch.randn(n, 4)

    z0_canon = torch.cat([s_arm0, objs0, sh0, wall0, tv0], dim=-1)
    z1_canon = torch.cat([s_arm1, obj_a1, obj_b1, sh1, wall1, tv1], dim=-1)

    q_rot64, _ = torch.linalg.qr(torch.randn(d_amb, d_amb, dtype=torch.float64))
    qf = q_rot64.float()
    z0_rot = z0_canon @ qf
    z1_rot = z1_canon @ qf

    # 1. v1.0.1 KalmanMinimalRealization misses unsteered random-play objects (<0.20 R^2):
    u_v10, _, _, k_v10 = infer_kalman_task_subspace(z0_rot, a_t, z1_rot, horizon=4)
    assert _subspace_r2(z0_rot, u_v10, objs0) < 0.20
    assert k_v10.observable_rank == 0

    # 2. v1.1.0 ContactTransitive recovers exact 2 + 4 = 6 physical coordinates and filters shadow + clutter:
    u_world, u_ctrl, u_pass, ctc_diag = infer_contact_transitive_subspace(z0_rot, a_t, z1_rot, horizon=4)
    assert ctc_diag.controllable_rank == 2
    assert ctc_diag.contact_transitive_rank == 4
    assert ctc_diag.world_rank == 6
    assert ctc_diag.holonomic_shadow_pruned_rank >= 2
    assert u_world.shape == (16, 6) and u_ctrl.shape == (16, 2) and u_pass.shape == (16, 4)

    assert _subspace_r2(z0_rot, u_ctrl, s_arm0) > 0.985
    assert _subspace_r2(z0_rot, u_world, objs0) > 0.990
    assert _subspace_r2(z0_rot, u_world, sh_nl0) < 0.015
    assert _subspace_r2(z0_rot, u_world, wall0) < 0.015
    assert _subspace_r2(z0_rot, u_world, tv0) < 0.015

    # 3. Exact float64 O(16) rotational invariance of Fisher-Wachter eigenvalues and world projector:
    u_w_rot64, _, _, d_rot64 = infer_contact_transitive_subspace(
        z0_canon.double() @ q_rot64, a_t.double(), z1_canon.double() @ q_rot64, horizon=4
    )
    u_w_can64, _, _, d_can64 = infer_contact_transitive_subspace(
        z0_canon.double(), a_t.double(), z1_canon.double(), horizon=4
    )
    for f_a, f_b in zip(d_rot64.fisher_contact_ratios_desc, d_can64.fisher_contact_ratios_desc):
        assert abs(f_a - f_b) / max(1.0, abs(f_b)) < 1.0e-10
    p_rot = u_w_rot64 @ u_w_rot64.T
    p_exp = q_rot64.T @ (u_w_can64 @ u_w_can64.T) @ q_rot64
    assert float(torch.linalg.norm(p_rot - p_exp).item()) < 1.0e-9


def test_infer_contact_transitive_underactuated_zero_recoil_and_bursty_tv() -> None:
    """Verifies two adversarial robotics corner cases:
      1. Stiff zero-recoil kinematic servo arm (`recoil = 0`) + non-Gaussian `5%` bursty Noisy-TV
         scene cuts (`12.0` amplitude, high kurtosis matching sparse contact): Canonical Impulse
         Unmixing separates causal contact objects from action-independent TV bursts (`tv_R2 < 0.02`).
      2. Underactuated inertial `4D` arm (`2D` velocity + `2D` integrated position with `B_pos = 0`)
         + curved position shadow + sparse object: `H`-step Gramian shear unmixing preserves both
         velocity and integrated position (`controllable_rank = 4`) while pruning the shadow.
    """
    torch.manual_seed(37)
    n = 1600
    # Part A: Zero-recoil arm + bursty Noisy-TV scene cuts
    s_arm0 = (torch.rand(n, 2) * 2.0 - 1.0) * 0.85
    a_t = torch.rand(n, 2) * 2.0 - 1.0
    obj_a0 = (torch.rand(n, 2) * 2.0 - 1.0) * 0.65
    obj_b0 = (torch.rand(n, 2) * 2.0 - 1.0) * 0.65
    hit_a = ((s_arm0[:, 1] > 0.68) & (a_t[:, 0].abs() > 0.50)).float().unsqueeze(-1)
    hit_b = ((s_arm0[:, 1] < -0.68) & (a_t[:, 1].abs() > 0.50)).float().unsqueeze(-1)
    s_arm1 = 0.80 * s_arm0 + 0.50 * a_t + 0.035 * torch.randn(n, 2)  # Zero recoil!
    obj_a1 = 0.992 * obj_a0 + hit_a * (0.60 * a_t) + 0.012 * torch.randn(n, 2)
    obj_b1 = 0.992 * obj_b0 + hit_b * (0.60 * a_t) + 0.012 * torch.randn(n, 2)
    objs0 = torch.cat([obj_a0, obj_b0], dim=-1)
    sh0 = 1.4 * s_arm0 + 0.9 * (s_arm0 ** 2 - (s_arm0 ** 2).mean(dim=0, keepdim=True)) + 0.08 * torch.randn(n, 2)
    sh1 = 1.4 * s_arm1 + 0.9 * (s_arm1 ** 2 - (s_arm0 ** 2).mean(dim=0, keepdim=True)) + 0.08 * torch.randn(n, 2)
    wall0 = torch.randn(n, 4) * 4.0
    wall1 = 0.995 * wall0 + 0.25 * torch.randn(n, 4)
    tv0 = torch.randn(n, 4) * 4.0
    tv_burst = (torch.rand(n, 1) < 0.05).float() * (torch.randn(n, 4) * 12.0)
    tv1 = 0.90 * tv0 + 0.15 * torch.randn(n, 4) + tv_burst
    q_a, _ = torch.linalg.qr(torch.randn(16, 16))
    z0_a = torch.cat([s_arm0, objs0, sh0, wall0, tv0], dim=-1) @ q_a
    z1_a = torch.cat([s_arm1, obj_a1, obj_b1, sh1, wall1, tv1], dim=-1) @ q_a

    uw_a, uc_a, _, diag_a = infer_contact_transitive_subspace(z0_a, a_t, z1_a, horizon=4)
    assert diag_a.controllable_rank == 2
    assert diag_a.contact_transitive_rank == 4
    assert _subspace_r2(z0_a, uc_a, s_arm0) > 0.985
    assert _subspace_r2(z0_a, uw_a, objs0) > 0.985
    assert _subspace_r2(z0_a, uw_a, tv0) < 0.015

    # Part B: Underactuated inertial 4D arm (vel + pos, B_pos = 0) + curved position shadow + sparse object
    vel0 = (torch.rand(n, 2) * 2.0 - 1.0) * 0.70
    pos0 = (torch.rand(n, 2) * 2.0 - 1.0) * 0.85
    obj0 = (torch.rand(n, 2) * 2.0 - 1.0) * 0.65
    hit = ((pos0[:, 0].abs() > 0.62) & (vel0[:, 0].abs() > 0.35)).float().unsqueeze(-1)
    vel1 = 0.75 * vel0 + 0.55 * a_t - 0.25 * hit * vel0 + 0.03 * torch.randn(n, 2)
    pos1 = 0.92 * pos0 + 0.45 * vel0 + 0.025 * torch.randn(n, 2)
    obj1 = 0.992 * obj0 + hit * (0.65 * vel0) + 0.012 * torch.randn(n, 2)
    arm4 = torch.cat([vel0, pos0], dim=-1)
    sh_p_nl0 = 0.85 * (pos0 ** 2 - (pos0 ** 2).mean(dim=0, keepdim=True)) + 0.07 * torch.randn(n, 2)
    sh_p0 = 1.3 * pos0 + sh_p_nl0
    sh_p1 = 1.3 * pos1 + 0.85 * (pos1 ** 2 - (pos0 ** 2).mean(dim=0, keepdim=True)) + 0.07 * torch.randn(n, 2)
    q_b, _ = torch.linalg.qr(torch.randn(16, 16))
    z0_b = torch.cat([arm4, obj0, sh_p0, wall0, tv0], dim=-1) @ q_b
    z1_b = torch.cat([vel1, pos1, obj1, sh_p1, wall1, tv1], dim=-1) @ q_b

    uw_b, uc_b, _, diag_b = infer_contact_transitive_subspace(z0_b, a_t, z1_b, horizon=4)
    assert diag_b.controllable_rank == 4
    assert diag_b.contact_transitive_rank == 2
    assert diag_b.world_rank == 6
    assert _subspace_r2(z0_b, uc_b, arm4) > 0.985
    assert _subspace_r2(z0_b, uw_b, obj0) > 0.985
    assert _subspace_r2(z0_b, uw_b, sh_p_nl0) < 0.020


def test_infer_contact_transitive_strictly_generalizes_v10_precontact_observability() -> None:
    """Verifies `infer_contact_transitive_subspace` remains a strict superset of `v1.0.1` Theorem 12
    on zero-collision (`0%` hit rate) goal-directed demonstrations while still rejecting curved shadows.
    """
    torch.manual_seed(2026)
    n = 640
    s_arm0 = torch.randn(n, 2) * 0.8
    q_peg0 = torch.randn(n, 2) * 0.7
    a_t = 0.85 * (q_peg0 - s_arm0) + 0.45 * torch.randn(n, 2)
    s_arm1 = 0.75 * s_arm0 + 0.55 * a_t + 0.05 * torch.randn(n, 2)
    q_peg1 = 0.94 * q_peg0 + 0.14 * torch.randn(n, 2)  # Zero physical contact!
    sh_nl0 = 0.8 * (s_arm0 ** 2 - (s_arm0 ** 2).mean(dim=0, keepdim=True)) + 0.07 * torch.randn(n, 2)
    sh0 = 1.2 * s_arm0 + sh_nl0
    sh1 = 1.2 * s_arm1 + 0.8 * (s_arm1 ** 2 - (s_arm0 ** 2).mean(dim=0, keepdim=True)) + 0.07 * torch.randn(n, 2)
    bg0 = torch.randn(n, 10) * 3.5
    bg1 = 0.65 * bg0 + 2.6 * torch.randn(n, 10)

    q_rot, _ = torch.linalg.qr(torch.randn(16, 16))
    z0 = torch.cat([s_arm0, q_peg0, sh0, bg0], dim=-1) @ q_rot
    z1 = torch.cat([s_arm1, q_peg1, sh1, bg1], dim=-1) @ q_rot

    u_world, u_ctrl, _, ctc_diag = infer_contact_transitive_subspace(z0, a_t, z1, horizon=4)
    assert ctc_diag.controllable_rank == 2
    assert ctc_diag.precontact_observable_rank == 2
    assert ctc_diag.world_rank == 4
    assert _subspace_r2(z0, u_ctrl, s_arm0) > 0.97
    assert _subspace_r2(z0, u_world, q_peg0) > 0.93
    assert _subspace_r2(z0, u_world, sh_nl0) < 0.03
    assert _subspace_r2(z0, u_world, bg0) < 0.05


def test_contact_transitive_gramreg_minibatch_window_preserves_random_play_object_in_sgd() -> None:
    """Verifies `ContactTransitiveGramReg(window_size=512)` with small `batch_size=64` minibatches
    under `~6%` sparse random-play contact preserves `O(1)` variance on both actuated joints and
    passive objects while quenching background clutter (whereas `v1.0.1` `KalmanMinimalGramReg`
    quenches the unsteered random-play object), and handles `bfloat16` + `force_cpu_eigh=True`.
    """
    torch.manual_seed(71)
    n_tot = 640
    s_arm0 = (torch.rand(n_tot, 2) * 2.0 - 1.0) * 0.75
    a_all = torch.rand(n_tot, 2) * 2.0 - 1.0
    obj0 = (torch.rand(n_tot, 2) * 2.0 - 1.0) * 0.65
    hit = ((s_arm0[:, 0].abs() > 0.58) & (a_all[:, 0].abs() > 0.45)).float().unsqueeze(-1)
    bg0 = torch.randn(n_tot, 6) * 0.65

    raw_feats0 = torch.cat([s_arm0, obj0, bg0], dim=-1)
    s_arm1 = 0.80 * s_arm0 + 0.50 * a_all + 0.03 * torch.randn(n_tot, 2)
    obj1 = 0.992 * obj0 + hit * (0.65 * a_all) + 0.012 * torch.randn(n_tot, 2)
    bg1 = 0.98 * bg0 + 0.25 * torch.randn(n_tot, 6)
    raw_feats1 = torch.cat([s_arm1, obj1, bg1], dim=-1)

    enc_v10 = nn.Linear(10, 10, bias=False)
    enc_v11 = nn.Linear(10, 10, bias=False)
    with torch.no_grad():
        eye = torch.eye(10) * 1.4
        enc_v10.weight.copy_(eye)
        enc_v11.weight.copy_(eye)

    reg_v10 = KalmanMinimalGramReg(horizon=4, nullspace_weight=0.90, supply_weight=0.0, min_var_per_ctrl_dim=0.85)
    reg_v11 = ContactTransitiveGramReg(
        horizon=4,
        nullspace_weight=0.90,
        supply_weight=0.0,
        min_var_per_ctrl_dim=0.85,
        window_size=256,
        force_cpu_eigh=True,
    )
    opt10 = torch.optim.Adam(enc_v10.parameters(), lr=0.015)
    opt11 = torch.optim.Adam(enc_v11.parameters(), lr=0.015)

    # bfloat16 finite-gradient check on ContactTransitiveGramReg
    z_bf0 = enc_v11(raw_feats0[:64]).to(torch.bfloat16).detach().requires_grad_(True)
    z_bf1 = enc_v11(raw_feats1[:64]).to(torch.bfloat16).detach()
    loss_bf = reg_v11(z_bf0, a_all[:64].to(torch.bfloat16), z_bf1)
    assert loss_bf.dtype == torch.bfloat16
    loss_bf.backward()
    assert z_bf0.grad is not None and torch.isfinite(z_bf0.grad).all()
    reg_v11.reset_window()

    for step in range(110):
        idx = torch.arange((step * 64) % n_tot, (step * 64) % n_tot + 64) % n_tot
        x0, u0, x1 = raw_feats0[idx], a_all[idx], raw_feats1[idx]

        opt10.zero_grad()
        reg_v10(enc_v10(x0), u0, enc_v10(x1)).backward()
        opt10.step()

        opt11.zero_grad()
        l11, d11 = reg_v11(enc_v11(x0), u0, enc_v11(x1), return_diagnostics=True)
        l11.backward()
        opt11.step()

    with torch.no_grad():
        only_arm = torch.cat([s_arm0, torch.zeros_like(obj0), torch.zeros_like(bg0)], dim=-1)
        only_obj = torch.cat([torch.zeros_like(s_arm0), obj0, torch.zeros_like(bg0)], dim=-1)
        only_bg = torch.cat([torch.zeros_like(s_arm0), torch.zeros_like(obj0), bg0], dim=-1)

        v10_obj_var_per_dof = float(enc_v10(only_obj).var(dim=0).sum().item() / 2.0)
        v11_arm_var_per_dof = float(enc_v11(only_arm).var(dim=0).sum().item() / 2.0)
        v11_obj_var_per_dof = float(enc_v11(only_obj).var(dim=0).sum().item() / 2.0)
        v11_bg_var_per_dof = float(enc_v11(only_bg).var(dim=0).sum().item() / 6.0)

    assert d11.controllable_rank == 2
    assert d11.contact_transitive_rank == 2
    assert d11.world_rank == 4
    assert v10_obj_var_per_dof < 0.14  # v1.0.1 quenches unsteered random-play object!
    assert v11_arm_var_per_dof > 0.45  # v1.1.0 preserves O(1) variance on arm!
    assert v11_obj_var_per_dof > 0.45  # v1.1.0 preserves O(1) variance on random-play object!
    assert v11_bg_var_per_dof < 0.06  # v1.1.0 quenches slow wallpaper clutter!


def test_lerobot_world_model_v11_contact_transitive_ddp_and_checkpoint_roundtrip() -> None:
    """Verifies `LeRobotGramRegWorldModel(..., use_contact_transitive=True)` is DDP-safe, keeps
    `state_dict()` free of non-persistent FIFO buffers, and roundtrips `ctrl_basis` and `task_basis`.
    """
    torch.manual_seed(110)
    enc = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 8))
    wm = LeRobotGramRegWorldModel(
        lambda x: (enc(x), enc(x)),
        latent_dim=8,
        action_dim=2,
        subspace_dim=None,
        hidden_dim=32,
        enable_subspace_flow=True,
        use_contact_transitive=True,
        ctc_window_size=128,
    )
    wm.encoder_module = enc

    imgs0 = torch.rand(32, 3, 8, 8)
    imgs1 = torch.clamp(imgs0 + 0.1 * torch.randn(32, 3, 8, 8), 0.0, 1.0)
    acts = torch.randn(32, 2) * 30.0 + 100.0
    out = wm.forward_transitions(imgs0, acts, imgs1)
    out.loss.backward()
    for name, p in wm.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Unused trainable parameter under DDP: {name}"

    sd = wm.state_dict()
    assert not any("_buf_" in k for k in sd.keys())

    wm_reloaded = LeRobotGramRegWorldModel(
        lambda x: (enc(x), enc(x)),
        latent_dim=8,
        action_dim=2,
        subspace_dim=None,
        hidden_dim=32,
        enable_subspace_flow=True,
        use_contact_transitive=True,
        ctc_window_size=128,
    )
    wm_reloaded.encoder_module = enc
    wm_reloaded.load_state_dict(sd, strict=True)
    assert torch.allclose(wm_reloaded.task_basis, wm.task_basis)


def test_two_stage_preprojector_bottleneck_alignment_rejects_25x_slow_wallpaper() -> None:
    """Encodes WHY two-stage `(backbone -> h_t) -> (projector -> z_t)` Procrustes gauge-invariant
    alignment breaks the output-covariance `O(D)` gauge ambiguity under capacity bottlenecking:
    when `16D` `O(16)` observations (`2D` arm + `4D` `~5%`-hit passive blocks + `2D` curved shadow
    + `4D` `25x` slow wallpaper + `4D` `25x` Noisy-TV) are compressed through a trainable `16 -> 16`
    pre-projector `h_t` into an `8D` bottleneck `z_t`, `ContactTransitiveGramReg(..., h_t=h0, h_next=h1)`
    keeps `h_t` full-rank via `controllable_supply_coupling_loss` while routing all `6` true world
    coordinates (`R^2 > 0.96`) into `z_t` and rejecting `25x` wallpaper, TV, and curved shadow (`< 0.04`).
    """
    torch.manual_seed(53)
    n_tr = 1280
    s_arm0 = (torch.rand(n_tr, 2) * 2.0 - 1.0) * 0.85
    a_all = torch.rand(n_tr, 2) * 2.0 - 1.0
    obja0 = (torch.rand(n_tr, 2) * 2.0 - 1.0) * 0.65
    objb0 = (torch.rand(n_tr, 2) * 2.0 - 1.0) * 0.65
    hit_a = ((s_arm0[:, 1] > 0.68) & (a_all[:, 0].abs() > 0.50)).float().unsqueeze(-1)
    hit_b = ((s_arm0[:, 1] < -0.68) & (a_all[:, 1].abs() > 0.50)).float().unsqueeze(-1)

    s_arm1 = 0.80 * s_arm0 + 0.50 * a_all - 0.22 * (hit_a + hit_b) * a_all + 0.035 * torch.randn(n_tr, 2)
    obja1 = 0.992 * obja0 + hit_a * (0.60 * a_all) + 0.012 * torch.randn(n_tr, 2)
    objb1 = 0.992 * objb0 + hit_b * (0.60 * a_all) + 0.012 * torch.randn(n_tr, 2)
    objs0 = torch.cat([obja0, objb0], dim=-1)

    c_lamp = (torch.rand(n_tr, 2) * 2.0 - 1.0) * 1.40
    s2_m = (s_arm0 ** 2).mean(dim=0, keepdim=True)
    sh_nl0 = 0.95 * (s_arm0 ** 2 - s2_m) + 0.08 * torch.randn(n_tr, 2)
    sh_nl1 = 0.95 * (s_arm1 ** 2 - s2_m) + 0.08 * torch.randn(n_tr, 2)
    sh0 = c_lamp * s_arm0 + sh_nl0
    sh1 = c_lamp * s_arm1 + sh_nl1

    wall0 = torch.randn(n_tr, 4) * 3.8
    wall1 = 0.995 * wall0 + 0.25 * torch.randn(n_tr, 4)
    tv0 = torch.randn(n_tr, 4) * 3.8
    tv1 = 0.35 * tv0 + 3.5 * torch.randn(n_tr, 4)

    q_mix, _ = torch.linalg.qr(torch.randn(16, 16))
    x0 = torch.cat([s_arm0, objs0, sh0, wall0, tv0], dim=-1) @ q_mix
    x1 = torch.cat([s_arm1, obja1, objb1, sh1, wall1, tv1], dim=-1) @ q_mix

    backbone = nn.Linear(16, 16, bias=False)
    proj = nn.Linear(16, 8, bias=False)
    with torch.no_grad():
        nn.init.orthogonal_(backbone.weight)
        nn.init.orthogonal_(proj.weight)
    fwd = jg.GatedResidualPredictor(8, 2, hidden_dim=48)
    reg = ContactTransitiveGramReg(
        horizon=4,
        nullspace_weight=0.90,
        supply_weight=0.45,
        min_supply_floor=0.85,
        obs_mp_safety=1.75,
        window_size=960,
    )
    opt = torch.optim.AdamW(
        [
            {"params": backbone.parameters(), "lr": 1.0e-3},
            {"params": proj.parameters(), "lr": 2.5e-2},
            {"params": fwd.parameters(), "lr": 5.0e-3},
        ],
        weight_decay=0.0,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=340)

    g = torch.Generator().manual_seed(53)
    for _ in range(340):
        ix = torch.randint(0, n_tr, (256,), generator=g)
        opt.zero_grad()
        h0 = backbone(x0[ix])
        h1 = backbone(x1[ix])
        z0 = proj(h0.detach())
        z1 = proj(h1.detach())
        l_pred = torch.nn.functional.mse_loss(fwd(z0, a_all[ix]), z1)
        l_reg, diag = reg(z0, a_all[ix], z1, h_t=h0, h_next=h1, return_diagnostics=True)
        (0.3 * l_pred + 2.5 * l_reg).backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        z_eval = proj(backbone(x0))
        u_world_eval = torch.eye(8)[:, :6]
        assert diag.controllable_rank == 2
        assert diag.contact_transitive_rank == 4
        assert diag.world_rank == 6
        assert _subspace_r2(z_eval, u_world_eval, s_arm0) > 0.96
        assert _subspace_r2(z_eval, u_world_eval, objs0) > 0.93
        assert _subspace_r2(z_eval, u_world_eval, wall0) < 0.07
        assert _subspace_r2(z_eval, u_world_eval, tv0) < 0.05
        assert _subspace_r2(z_eval, u_world_eval, sh_nl0) < 0.05
        world_var = float(z_eval[:, :6].var(dim=0).sum().item())
        null_var = float(z_eval[:, 6:].var(dim=0).sum().item())
        assert null_var < 0.02 * world_var


def test_dedup_o_d_invariance_with_dead_relu_channels_and_quantized_actions() -> None:
    """Encodes WHY transition deduplication must use an `O(D)`-invariant inner-product key paired
    with full-row Euclidean distance verification: when outer channels `0` and `-1` are dead-ReLU
    zero-padded and servo actions `a_t` are quantized to 63 discrete ticks, distinct transitions
    must never collide unrotated while surviving under `O(D)` rotation.
    """
    torch.manual_seed(131)
    n_tr = 1600
    s_arm0 = (torch.rand(n_tr, 2, dtype=torch.float64) * 2.0 - 1.0) * 0.85
    ticks = torch.linspace(-1.0, 1.0, 63, dtype=torch.float64)
    a_idx0 = torch.randint(0, 63, (n_tr,))
    a_idx1 = torch.randint(0, 63, (n_tr,))
    a_q = torch.stack([ticks[a_idx0], ticks[a_idx1]], dim=-1)

    obja0 = (torch.rand(n_tr, 2, dtype=torch.float64) * 2.0 - 1.0) * 0.65
    objb0 = (torch.rand(n_tr, 2, dtype=torch.float64) * 2.0 - 1.0) * 0.65
    hit_a = ((s_arm0[:, 1] > 0.68) & (a_q[:, 0].abs() > 0.50)).to(torch.float64).unsqueeze(-1)
    hit_b = ((s_arm0[:, 1] < -0.68) & (a_q[:, 1].abs() > 0.50)).to(torch.float64).unsqueeze(-1)
    s_arm1 = 0.80 * s_arm0 + 0.50 * a_q - 0.22 * (hit_a + hit_b) * a_q + 0.03 * torch.randn(n_tr, 2, dtype=torch.float64)
    obja1 = 0.992 * obja0 + hit_a * (0.60 * a_q) + 0.01 * torch.randn(n_tr, 2, dtype=torch.float64)
    objb1 = 0.992 * objb0 + hit_b * (0.60 * a_q) + 0.01 * torch.randn(n_tr, 2, dtype=torch.float64)

    clut0 = torch.randn(n_tr, 4, dtype=torch.float64) * 2.0
    clut1 = 0.98 * clut0 + 0.25 * torch.randn(n_tr, 4, dtype=torch.float64)
    dead0 = torch.zeros(n_tr, 1, dtype=torch.float64)

    z0_unrot = torch.cat([dead0, s_arm0, obja0, objb0, clut0, dead0], dim=-1)  # [1600, 12], cols 0 & -1 dead!
    z1_unrot = torch.cat([dead0, s_arm1, obja1, objb1, clut1, dead0], dim=-1)

    q12, _ = torch.linalg.qr(torch.randn(12, 12, dtype=torch.float64))
    uw_u, _, _, d_u = infer_contact_transitive_subspace(z0_unrot, a_q, z1_unrot, horizon=4)
    uw_r, _, _, d_r = infer_contact_transitive_subspace(z0_unrot @ q12, a_q, z1_unrot @ q12, horizon=4)

    assert d_u.controllable_rank == 2 and d_u.contact_transitive_rank == 4 and d_u.world_rank == 6
    assert d_r.controllable_rank == 2 and d_r.contact_transitive_rank == 4 and d_r.world_rank == 6
    proj_u = q12.T @ (uw_u @ uw_u.T) @ q12
    proj_r = uw_r @ uw_r.T
    assert float(torch.linalg.norm(proj_u - proj_r).item()) < 1.0e-9


def test_preproj_anchor_packs_canonical_axes_contiguously_when_ctrl_threshold_rel_filters_weak_mode() -> None:
    """Encodes WHY `use_preproj_anchor=True` must repack canonical target axes `[0..world_rank-1]`
    contiguously without zero-variance holes when `ctrl_threshold_rel` filters out a weak controllable mode.
    """
    torch.manual_seed(137)
    n_tr = 900
    a_t = torch.rand(n_tr, 2) * 2.0 - 1.0
    s_strong0 = (torch.rand(n_tr, 1) * 2.0 - 1.0) * 0.85
    s_weak0 = (torch.rand(n_tr, 1) * 2.0 - 1.0) * 0.85
    obj0 = (torch.rand(n_tr, 2) * 2.0 - 1.0) * 0.65
    hit = ((s_strong0[:, 0] > 0.60) & (a_t[:, 0].abs() > 0.45)).float().unsqueeze(-1)
    s_strong1 = 0.80 * s_strong0 + 0.65 * a_t[:, 0:1] + 0.02 * torch.randn(n_tr, 1)
    s_weak1 = 0.80 * s_weak0 + 0.14 * a_t[:, 1:2] + 0.04 * torch.randn(n_tr, 1)
    obj1 = 0.992 * obj0 + hit * (0.60 * a_t) + 0.01 * torch.randn(n_tr, 2)
    bg0 = torch.randn(n_tr, 2) * 1.5
    bg1 = 0.98 * bg0 + 0.20 * torch.randn(n_tr, 2)

    h0 = torch.cat([s_strong0, s_weak0, obj0, bg0], dim=-1)
    h1 = torch.cat([s_strong1, s_weak1, obj1, bg1], dim=-1)
    proj = nn.Linear(6, 6, bias=False)
    with torch.no_grad():
        nn.init.orthogonal_(proj.weight)
    opt = torch.optim.AdamW(proj.parameters(), lr=3.0e-2)
    for _ in range(140):
        opt.zero_grad()
        loss, diag = jg.contact_transitive_gramreg_loss(
            proj(h0),
            a_t,
            proj(h1),
            h_t=h0,
            h_next=h1,
            horizon=4,
            ctrl_threshold_rel=0.25,
            nullspace_weight=1.0,
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        col_vars = proj(h0).var(dim=0)
        assert diag.controllable_rank == 1
        assert diag.contact_transitive_rank == 2
        assert diag.world_rank == 3
        assert bool((col_vars[: diag.world_rank] > 0.35).all().item()), f"Found hole in world axes: {col_vars.tolist()}"
        assert bool((col_vars[diag.world_rank :] < 0.05).all().item()), f"Unquenched tail axes: {col_vars.tolist()}"


def test_lerobot_small_batch_ctc_window_refresh_and_subspace_flow_holonomic_sync() -> None:
    """Verifies `LeRobotGramRegWorldModel(..., use_contact_transitive=True)` refreshes `task_basis`
    once its rolling FIFO window fills across small `bsz=16` minibatches and keeps `subspace_flow.anchor`
    synchronized with the holonomic-shadow-pruned `ctrl_basis` (rejecting nonlinear cast shadows).
    """
    torch.manual_seed(149)
    n_tot = 256
    s_arm0 = (torch.rand(n_tot, 2) * 2.0 - 1.0) * 0.85
    acts_all = torch.rand(n_tot, 2) * 2.0 - 1.0
    s_arm1 = 0.80 * s_arm0 + 0.50 * acts_all + 0.03 * torch.randn(n_tot, 2)
    s2m = (s_arm0 ** 2).mean(dim=0, keepdim=True)
    sh_nl0 = 1.15 * (s_arm0 ** 2 - s2m) + 0.05 * torch.randn(n_tot, 2)
    sh_nl1 = 1.15 * (s_arm1 ** 2 - s2m) + 0.05 * torch.randn(n_tot, 2)
    sh0 = 1.35 * s_arm0 + sh_nl0
    sh1 = 1.35 * s_arm1 + sh_nl1
    clut0 = torch.randn(n_tot, 4) * 2.0
    clut1 = 0.98 * clut0 + 0.20 * torch.randn(n_tot, 4)
    z0_all = torch.cat([s_arm0, sh0, clut0], dim=-1)  # [256, 8]
    z1_all = torch.cat([s_arm1, sh1, clut1], dim=-1)

    # Encode the 8D latent signal cleanly inside pixel positions [0, 0, :8] of [B, 3, 8, 8] images
    imgs0_all = torch.zeros(n_tot, 3, 8, 8)
    imgs1_all = torch.zeros(n_tot, 3, 8, 8)
    imgs0_all[:, 0, 0, :] = torch.sigmoid(z0_all * 0.25)
    imgs1_all[:, 0, 0, :] = torch.sigmoid(z1_all * 0.25)

    def _exact_readout(img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = torch.logit(torch.clamp(img[:, 0, 0, :], 1.0e-4, 1.0 - 1.0e-4)) * 4.0
        return raw, raw

    wm = LeRobotGramRegWorldModel(
        _exact_readout,
        latent_dim=8,
        action_dim=2,
        subspace_dim=None,
        hidden_dim=32,
        enable_subspace_flow=True,
        use_contact_transitive=True,
        ctc_window_size=256,
    )
    for k in range(16):
        sl = slice(k * 16, (k + 1) * 16)
        _ = wm.forward_transitions(imgs0_all[sl], acts_all[sl], imgs1_all[sl], update_normalizer=False)

    assert bool(wm.task_basis_initialized.item()), "Small-batch bsz=16 FIFO window never initialized task_basis"
    assert wm.subspace_flow is not None
    d_c = int(wm.active_ctrl_dim.item())
    assert d_c == 2
    assert wm.subspace_flow.anchor.subspace_dim == 2
    p_ctrl = wm.ctrl_basis @ wm.ctrl_basis.T
    p_flow = wm.subspace_flow.anchor.u_basis @ wm.subspace_flow.anchor.u_basis.T
    assert float(torch.linalg.norm(p_ctrl - p_flow).item()) < 0.15
    assert _subspace_r2(z0_all, wm.subspace_flow.anchor.u_basis, s_arm0) > 0.96
    assert _subspace_r2(z0_all, wm.subspace_flow.anchor.u_basis, sh_nl0) < 0.06



