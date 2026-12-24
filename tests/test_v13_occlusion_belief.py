"""Unit and contract tests for v1.3.0 Multi-Camera Occlusion Belief Filtering (Theorem 15)."""

from __future__ import annotations

import torch

from jepa_gramreg import (
    KalmanWorldBeliefFilter,
    compute_camera_image_gate,
    compute_spatial_softmax_precision,
)


def test_camera_image_and_spatial_precision_gates_zero_on_blackout_and_nan() -> None:
    """Dead/blacked-out, constant MEAN_STD-shifted, uniform-attention, and NaN frames must yield exact 0.0 gate."""
    # 1. Blacked-out camera (all zeros) vs constant MEAN_STD-shifted frame (-1.82 everywhere) vs crisp object spot
    black = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    const_shifted = torch.full((1, 3, 32, 32), -1.82, dtype=torch.float32)
    nan_frame = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    nan_frame[0, 0, 10, 10] = float("nan")

    active = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    active[0, :, 12:17, 18:23] = 1.0

    imgs = torch.cat([black, const_shifted, nan_frame, active], dim=0)
    img_gates = compute_camera_image_gate(imgs)
    assert float(img_gates[0].item()) == 0.0
    assert float(img_gates[1].item()) == 0.0
    assert float(img_gates[2].item()) == 0.0
    assert float(img_gates[3].item()) > 0.85

    # 2. Uniform SpatialSoftmax attention vs peaked keypoint attention
    n_locs = 32 * 32
    unif_attn = torch.full((1, 8, n_locs), 1.0 / float(n_locs), dtype=torch.float32)
    peaked_attn = torch.full((1, 8, n_locs), 1.0e-5, dtype=torch.float32)
    peaked_attn[:, :, 520] = 1.0
    peaked_attn = peaked_attn / peaked_attn.sum(dim=-1, keepdim=True)

    g_unif = compute_spatial_softmax_precision(unif_attn, raw_image=active)
    g_peak_black = compute_spatial_softmax_precision(peaked_attn, raw_image=const_shifted)
    g_peak_active = compute_spatial_softmax_precision(peaked_attn, raw_image=active)

    assert float(g_unif.item()) == 0.0
    assert float(g_peak_black.item()) == 0.0
    assert float(g_peak_active.item()) > 0.85


def test_theorem15_single_camera_blackout_and_nan_immunity() -> None:
    """Theorem 15.2 & 15.3: zero-gated camera with huge corruption or NaN injects 0.0 error into posterior."""
    filt = KalmanWorldBeliefFilter(
        latent_dim=6,
        num_cameras=2,
        init_prior_precision=1.0,
        init_camera_precision=3.0,
        velocity_ema_beta=0.0,
        learnable_precisions=False,
    )
    # True world subspace spans first 2 axes; last 4 axes are ker W_H clutter
    u_world = torch.zeros((6, 2), dtype=torch.float32)
    u_world[0, 0] = 1.0
    u_world[1, 1] = 1.0

    w_true = torch.tensor([[1.5, -0.8, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    w_prior = torch.tensor([[1.3, -0.6, 9.0, -7.0, 0.0, 0.0]], dtype=torch.float32)  # eps_dyn = (-0.2, +0.2) + clutter

    # Cam 0 is occluded/corrupted (+5000 spike); Cam 1 (wrist) sees true world pose + huge ker W_H clutter
    cam1_clean = torch.tensor([[1.5, -0.8, 42.0, -19.0, 11.0, 5.0]], dtype=torch.float32)
    cam0_spike_a = torch.tensor([[5000.0, -9000.0, 100.0, 200.0, 300.0, 400.0]], dtype=torch.float32)
    cam0_spike_b = torch.full((1, 6), float("nan"), dtype=torch.float32)

    gates = torch.tensor([[0.0, 1.0]], dtype=torch.float32)

    w_a, _, tau_a = filt.fuse_single_step(
        torch.stack([cam0_spike_a, cam1_clean], dim=1),
        gates,
        w_prior=w_prior,
        world_basis=u_world,
    )
    w_b, _, _ = filt.fuse_single_step(
        torch.stack([cam0_spike_b, cam1_clean], dim=1),
        gates,
        w_prior=w_prior,
        world_basis=u_world,
    )
    w_ref, _, _ = filt.fuse_single_step(
        torch.stack([w_true, cam1_clean], dim=1),
        gates,
        w_prior=w_prior,
        world_basis=u_world,
    )

    # Exact invariance to Cam 0 corruption (+5000 or NaN) and exact ker W_H zeroing
    assert float(tau_a[0, 0].item()) == 0.0
    assert torch.allclose(w_a, w_ref, atol=1.0e-7)
    assert torch.allclose(w_b, w_ref, atol=1.0e-7)
    assert float(w_a[0, 2:].abs().max().item()) == 0.0

    # Strict posterior contraction vs open-loop dynamics error (Theorem 15.3)
    prior_world_err = float(((w_prior[:, :2] - w_true[:, :2]).square().sum()).item())
    post_world_err = float(((w_a[:, :2] - w_true[:, :2]).square().sum()).item())
    assert post_world_err < 0.20 * prior_world_err


def test_theorem15_total_occlusion_object_permanence_and_clutter_free_velocity() -> None:
    """Theorem 15.4 & 15.5: simultaneous dual-camera blackout coasts on causal dynamics and rejects clutter velocity."""
    filt = KalmanWorldBeliefFilter(
        latent_dim=4,
        num_cameras=2,
        init_prior_precision=2.0,
        init_camera_precision=4.0,
        velocity_ema_beta=0.0,
    )
    # Non-orthonormal basis spanning axes (0, 1) to verify internal QR orthonormalization too
    u_world_non_orth = torch.tensor(
        [[1.0, 0.4], [0.0, 1.2], [0.0, 0.0], [0.0, 0.0]],
        dtype=torch.float32,
    )

    def linear_pred(z: Tensor, a: Tensor) -> Tensor:
        out = z.clone()
        out[:, :2] = z[:, :2] + a
        return out

    # 4-step trajectory where frames t=1 and t=2 suffer TOTAL dual-camera blackout ("basketball behind pillar")
    true_xy = torch.tensor(
        [[[0.0, 0.0], [0.3, -0.2], [0.6, -0.4], [0.9, -0.6]]],
        dtype=torch.float32,
    )  # [1, 4, 2]
    actions = torch.tensor(
        [[[0.3, -0.2], [0.3, -0.2], [0.3, -0.2]]],
        dtype=torch.float32,
    )  # [1, 3, 2]

    # Moving background clutter on axes (2, 3) jumps wildly every frame
    clutter = torch.tensor(
        [[[10.0, -5.0], [-25.0, 30.0], [40.0, -60.0], [-15.0, 22.0]]],
        dtype=torch.float32,
    )
    clean_z = torch.cat([true_xy, clutter], dim=-1)  # [1, 4, 4]
    cam_seq = torch.stack([clean_z, clean_z], dim=2).clone()  # [1, 4, 2, 4]
    # Corrupt frames t=1 and t=2 with adversarial blackout / origin collapse [-99, +99]
    cam_seq[:, 1:3, :, :] = -99.0

    gates = torch.tensor(
        [[[1.0, 1.0], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0]]],
        dtype=torch.float32,
    )

    b_seq, v_seq, diag = filt.filter_sequence(
        cam_seq,
        gates,
        actions,
        linear_pred,
        world_basis=u_world_non_orth,
    )

    # Even during 100% dual-camera blackout at t=1 and t=2, object permanence tracks true_xy!
    assert torch.allclose(b_seq[:, :, :2], true_xy, atol=1.0e-5)
    assert float(b_seq[:, :, 2:].abs().max().item()) < 1.0e-6
    assert abs(diag.total_blackout_fraction - 0.5) < 1.0e-6

    # Clutter-free causal velocity memory equals [0.3, -0.2, 0.0, 0.0] for t >= 1 despite +/-60 clutter swings!
    expected_v = torch.tensor([0.3, -0.2, 0.0, 0.0], dtype=torch.float32)
    for t_i in (1, 2, 3):
        assert torch.allclose(v_seq[0, t_i], expected_v, atol=1.0e-5)

    # Also verify online step() + record_action() + dtype/device safety (bfloat16)
    filt_bf16 = filt.to(dtype=torch.bfloat16)
    filt_bf16.reset()
    for t_i in range(4):
        w_t, v_t, _ = filt_bf16.step(
            cam_seq[:, t_i].to(dtype=torch.bfloat16),
            gates[:, t_i].to(dtype=torch.bfloat16),
            predictor_fn=linear_pred,
            world_basis=u_world_non_orth,
        )
        assert w_t.dtype == torch.bfloat16
        if t_i < 3:
            filt_bf16.record_action(actions[:, t_i])
    assert torch.allclose(w_t.float()[:, :2], true_xy[:, -1], atol=2.0e-2)
    assert torch.allclose(v_t.float()[0, :2], expected_v[:2], atol=2.0e-2)


def test_gradio_space_v13_hjepa_and_occlusion_belief_tab_renders_cleanly() -> None:
    """Smoke-test Tab 3 of gradio_space_app.py (live Theorem 14 detour + Theorem 15 occlusion belief + Theorem 16 3D stereo)."""
    import importlib.util
    from pathlib import Path

    app_path = Path(__file__).resolve().parents[1] / "app" / "gradio_space_app.py"
    spec = importlib.util.spec_from_file_location("gradio_space_app_v13", app_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    img, metrics = mod.run_live_hjepa_and_occlusion_belief_demo(25.0, 4.0)
    assert img.shape == (300, 880, 3) and img.dtype.name == "uint8"
    t14 = metrics["theorem14_hjepa_voronoi_detour"]
    t15 = metrics["theorem15_occlusion_belief_filter"]
    t16 = metrics["theorem16_complementary_3d_stereo"]
    assert t14["voronoi_nodes_built"] >= 40
    # Waypoints must route laterally around the wall (outer grid columns |x| in {0.477, 0.550})
    # rather than tunneling straight through the x = 0 barrier (|x| < 0.45, |y| < 0.08).
    max_lat = max(abs(w[0]) for w in t14["detour_waypoints_xy"])
    assert max_lat >= 0.45
    assert all(not (abs(w[0]) < 0.45 and abs(w[1]) < 0.08) for w in t14["detour_waypoints_xy"])
    assert t15["kalman_world_belief_occlusion_mse"] < 1.0e-5
    assert t15["unweighted_concat_occlusion_mse"] > 0.5
    assert t16["complementary_rank"] == 2
    assert t16["arm_z_and_target_z_energy_pct"] > 95.0
    assert t16["anisotropic_directional_bias_sq"] == 0.0
    assert t16["isotropic_foreshortening_bias_sq"] > 0.5


def test_partial_env_mask_reset_nan_cleanup_and_t0_episode_semantics() -> None:
    """Partial reset(env_mask) must sanitize NaNs, survive mismatched _last_action, and enforce t=0 no-prior/0-vel."""
    import pytest

    filt = KalmanWorldBeliefFilter(
        latent_dim=4,
        num_cameras=2,
        init_prior_precision=1.0,
        init_camera_precision=2.0,
        velocity_ema_beta=0.0,
        learnable_precisions=False,
    )

    def shift_pred(z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + 1.0 + 0.0 * a.sum(dim=-1, keepdim=True)

    z_init = torch.full((2, 2, 4), 2.0, dtype=torch.float32)
    g_init = torch.ones((2, 2), dtype=torch.float32)
    filt.step(z_init, g_init, predictor_fn=shift_pred)
    # Inject adversarial NaN/Inf into env 0 and mismatched [1, 2] _last_action before partial reset([True, False])
    assert filt._belief_state is not None and filt._velocity_state is not None
    filt._belief_state[0] = float("nan")
    filt._velocity_state[0] = float("inf")
    filt._last_action = torch.ones((1, 2), dtype=torch.float32)

    filt.reset(torch.tensor([True, False]))
    assert torch.isfinite(filt._belief_state).all()
    assert torch.isfinite(filt._velocity_state).all()

    # Record action for active env 1 after reset; env 0 must STILL be treated as t=0 (no prior, 0.0 velocity)!
    filt.record_action(torch.zeros((2, 2), dtype=torch.float32))
    filt._has_action = torch.tensor([False, True])
    w_next, v_next, _ = filt.step(z_init, g_init, predictor_fn=shift_pred)
    # Env 0 was reset -> t=0 semantics: w_post == 2.0 (exact camera obs, no +1 prior bias) and vel == 0.0!
    assert torch.allclose(w_next[0], torch.full((4,), 2.0), atol=1.0e-6)
    assert torch.allclose(v_next[0], torch.zeros(4), atol=1.0e-6)
    # Env 1 was NOT reset -> uses prior (2.0 + 1.0 = 3.0) fused with cam obs (2.0)!
    assert float(w_next[1, 0].item()) > 2.15

    # Empty sequence t_len == 0 must raise clear ValueError rather than torch.stack RuntimeError
    with pytest.raises(ValueError, match="t_len >= 1"):
        filt.filter_sequence(
            torch.zeros((2, 0, 2, 4)),
            torch.zeros((2, 0, 2)),
            torch.zeros((2, 0, 2)),
            shift_pred,
        )


def test_inf_camera_gates_and_nan_prior_never_poison_posterior() -> None:
    """+Inf/-Inf in cam_gates and NaN/Inf in w_prior must be gated to 0.0 rather than producing Inf/Inf = NaN."""
    filt = KalmanWorldBeliefFilter(
        latent_dim=4,
        num_cameras=2,
        init_prior_precision=1.5,
        init_camera_precision=2.5,
        learnable_precisions=False,
    )
    cams = torch.tensor([[[999.0, -999.0, 50.0, 50.0], [1.25, -0.75, 0.5, -0.5]]], dtype=torch.float32)

    # 1. +Inf gate on camera 0 must be treated as corrupted/untrusted (tau_0 == 0.0), keeping exact camera 1!
    w_inf_g, v_inf_g, tau_inf = filt.fuse_single_step(
        cams,
        torch.tensor([[float("inf"), 1.0]], dtype=torch.float32),
        w_prior=None,
    )
    assert torch.isfinite(w_inf_g).all() and torch.isfinite(v_inf_g).all()
    assert float(tau_inf[0, 0].item()) == 0.0
    assert torch.allclose(w_inf_g[0], cams[0, 1], atol=1.0e-6)

    # 2. NaN in w_prior must be zero-weighted, falling back cleanly to active camera 1!
    w_nan_p, v_nan_p, _ = filt.fuse_single_step(
        cams,
        torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        w_prior=torch.full((1, 4), float("nan"), dtype=torch.float32),
        w_prev=torch.full((1, 4), float("nan"), dtype=torch.float32),
    )
    assert torch.isfinite(w_nan_p).all() and torch.isfinite(v_nan_p).all()
    assert torch.allclose(w_nan_p[0], cams[0, 1], atol=1.0e-6)
    assert torch.allclose(v_nan_p[0], torch.zeros(4), atol=1.0e-6)

