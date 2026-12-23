"""Intent-verifying unit & contract tests for v1.4.0 Complementary 3D Stereo Observability & Anisotropic Belief (Theorem 16)."""

from __future__ import annotations

import torch

import jepa_gramreg as jg
from jepa_gramreg.belief import (
    KalmanWorldBeliefFilter,
    LocalRetinaContrastNorm,
    infer_complementary_stereo_subspace,
)


def test_version_v140_and_public_stereo_exports() -> None:
    assert tuple(int(x) for x in jg.__version__.split(".")) >= (1, 4, 0)
    assert hasattr(jg, "ComplementaryStereoDiagnostics")
    assert hasattr(jg, "LocalRetinaContrastNorm")
    assert hasattr(jg, "infer_complementary_stereo_subspace")


def test_anisotropic_belief_eliminates_foreshortened_axis_shrinkage_bias_and_survives_blackouts() -> None:
    """Theorem 16.3-16.4: Anisotropic directional precision eliminates Camera-0 foreshortening shrinkage on vertical Z."""
    # True 3D world state w = [w_s, w_x, w_z] = [1.2, -0.8, 2.5]
    # Camera 0 (overhead) observes [w_s, w_x, 0.0] (blind to vertical w_z!)
    # Camera 1 (side)     observes [w_s, 0.0, w_z] (blind to lateral depth w_x!)
    w_true = torch.tensor([[1.2, -0.8, 2.5]], dtype=torch.float32)
    y_cam0 = torch.tensor([[1.2, -0.8, 0.0]], dtype=torch.float32)
    y_cam1 = torch.tensor([[1.2, 0.0, 2.5]], dtype=torch.float32)
    cam_lat = torch.stack([y_cam0, y_cam1], dim=1)  # [1, 2, 3]
    gates_both = torch.ones((1, 2), dtype=torch.float32)

    # 1. Isotropic scalar camera precision shrinks foreshortened axes (wx and wz) toward 0!
    iso_bf = KalmanWorldBeliefFilter(
        latent_dim=3,
        num_cameras=2,
        init_prior_precision=1.0,
        init_camera_precision=3.0,
        anisotropic_precision=False,
    )
    w_iso, _, _ = iso_bf.fuse_single_step(cam_lat, gates_both, w_prior=w_true)
    iso_err_sq = float((w_iso - w_true).square().sum().item())
    assert iso_err_sq > 0.40, f"Expected strictly positive isotropic foreshortening bias, got {iso_err_sq}"

    # 2. Anisotropic directional precision with structural camera observability mask achieves exact 0.0 error!
    obs_mask = torch.tensor(
        [
            [1.0, 1.0, 0.0],  # Camera 0 sees (s, x), blind to z
            [1.0, 0.0, 1.0],  # Camera 1 sees (s, z), blind to x
        ],
        dtype=torch.float32,
    )
    aniso_bf = KalmanWorldBeliefFilter(
        latent_dim=3,
        num_cameras=2,
        init_prior_precision=1.0,
        init_camera_precision=3.0,
        anisotropic_precision=True,
        camera_obs_mask=obs_mask,
    )
    w_aniso, _, _ = aniso_bf.fuse_single_step(cam_lat, gates_both, w_prior=w_true)
    assert torch.allclose(w_aniso, w_true, atol=1.0e-6)

    # 3. Theorem 16.4(a)-(c): Under Camera-0 blackout (gate_0 = 0, y_cam0 corrupted by NaN / +1e6):
    #    - Exact zero corruption from Camera 0
    #    - Live vertical wz contraction from active Camera 1 below open-loop prior drift eps_z
    #    - Causal permanence on Camera 0's exclusive axis wx via w_prior (beats zero-collapse!)
    w_prior_drifted = w_true + torch.tensor([[0.20, 0.15, -0.60]], dtype=torch.float32)
    cam0_corrupt = torch.tensor([[float("nan"), 1.0e6, -1.0e6]], dtype=torch.float32)
    cam_lat_occ0 = torch.stack([cam0_corrupt, y_cam1], dim=1)
    gates_occ0 = torch.tensor([[0.0, 1.0]], dtype=torch.float32)

    w_post_occ0, _, tau_occ0 = aniso_bf.fuse_single_step(cam_lat_occ0, gates_occ0, w_prior=w_prior_drifted)
    assert torch.isfinite(w_post_occ0).all()
    assert float(tau_occ0[0, 0].item()) == 0.0

    cam_lat_occ0_clean = torch.stack([y_cam0, y_cam1], dim=1)
    w_post_occ0_ref, _, _ = aniso_bf.fuse_single_step(cam_lat_occ0_clean, gates_occ0, w_prior=w_prior_drifted)
    assert torch.allclose(w_post_occ0, w_post_occ0_ref, atol=1.0e-7)

    # Vertical z error strictly contracts below prior drift |eps_z| = 0.60
    assert abs(float((w_post_occ0[0, 2] - w_true[0, 2]).item())) < 0.20
    # Exclusive axis wx preserved at prior (-0.8 + 0.15 = -0.65), strictly closer to -0.8 than zero-collapse (0.0)
    assert abs(float((w_post_occ0[0, 1] - w_true[0, 1]).item())) < abs(float(w_true[0, 1].item())) * 0.25


def test_infer_complementary_stereo_subspace_extracts_vertical_z_and_rejects_lighting_clutter() -> None:
    """Theorem 16.2: Extracts orthogonal vertical control modes from Camera 1 while rejecting lighting/clutter & redundant clones."""
    g = torch.Generator().manual_seed(202616)
    n = 384
    # True 3D controllable state (x, y, z) driven by 3D actions (ax, ay, az)
    xyz_t = torch.randn((n, 3), generator=g) * 0.7
    act_t = torch.randn((n, 3), generator=g) * 0.5
    xyz_next = 0.85 * xyz_t + 0.55 * act_t + 0.02 * torch.randn((n, 3), generator=g)

    # Uncontrolled high-variance cross-camera room lighting / moving wallpaper clutter (20x amplitude!)
    clutter_t = torch.randn((n, 4), generator=g) * 4.5
    clutter_next = 0.96 * clutter_t + 0.8 * torch.randn((n, 4), generator=g)

    # Primary Camera 0 (overhead) observes mixed (x, y) + Camera-0 clutter, completely blind to z!
    mix0 = torch.tensor(
        [
            [1.1, -0.3, 0.5, 0.0, 0.2, -0.4],
            [0.2, 1.2, -0.4, 0.6, -0.1, 0.3],
        ]
    )
    c0_t = torch.randn((n, 6), generator=g) * 0.03
    c0_n = torch.randn((n, 6), generator=g) * 0.03
    h0_t = xyz_t[:, :2] @ mix0 + c0_t
    h0_next = xyz_next[:, :2] @ mix0 + c0_n

    # Auxiliary Camera 1 (side) observes shared x (col 0), orthogonal vertical z (col 1), and 4 huge uncontrolled clutter cols!
    h1_t = torch.cat(
        [
            0.9 * xyz_t[:, 0:1] + 0.2 * xyz_t[:, 1:2] + 0.02 * torch.randn((n, 1), generator=g),
            1.15 * xyz_t[:, 2:3] + 0.02 * torch.randn((n, 1), generator=g),
            clutter_t,
        ],
        dim=-1,
    )
    h1_next = torch.cat(
        [
            0.9 * xyz_next[:, 0:1] + 0.2 * xyz_next[:, 1:2] + 0.02 * torch.randn((n, 1), generator=g),
            1.15 * xyz_next[:, 2:3] + 0.02 * torch.randn((n, 1), generator=g),
            clutter_next,
        ],
        dim=-1,
    )

    u_comp, sig_comp, diag = infer_complementary_stereo_subspace(
        h0_t, h0_next, h1_t, h1_next, act_t, max_complementary_dim=3, horizon=4
    )
    assert diag.complementary_rank == 1, f"Expected exact 1 complementary vertical Z axis, got {diag}"
    assert u_comp.shape == (6, 1) and sig_comp.shape == (1,)
    # Discovered direction must concentrate > 94% energy on coordinate index 1 (vertical Z), rejecting shared X and 4 clutter axes!
    z_alignment = float(u_comp[1, 0].abs().item())
    assert z_alignment > 0.96, f"Expected alignment with vertical Z > 0.96, got {z_alignment:.4f} ({u_comp.squeeze(-1)})"

    # Redundant clone check: when Camera 1 only observes rotated Camera 0 features (no orthogonal 3D mode), rank must be 0!
    rot = torch.tensor([[0.8, -0.6], [0.6, 0.8]])
    h1_clone_t = xyz_t[:, :2] @ rot
    h1_clone_next = xyz_next[:, :2] @ rot
    u_empty, _, diag_empty = infer_complementary_stereo_subspace(
        h0_t, h0_next, h1_clone_t, h1_clone_next, act_t, max_complementary_dim=3
    )
    assert diag_empty.complementary_rank == 0
    assert u_empty.shape == (2, 0)


def test_complementary_stereo_discovers_precontact_3d_target_height_and_rejects_glare_and_clutter() -> None:
    """Theorem 12 + Theorem 16: Rescues static pre-contact 3D target height z_tgt (B=0, O_H > 0) alongside z_ee while pruning curved 3D glare & clutter."""
    g = torch.Generator().manual_seed(202617)
    n = 384
    ee_xyz = torch.randn((n, 3), generator=g) * 0.65
    tgt_xyz = torch.randn((n, 3), generator=g) * 0.60
    # Goal-directed 3D actions point toward tgt_xyz - ee_xyz (+ exploration noise), while tgt_xyz is pre-contact static (B_tgt = 0)!
    act_3d = 0.80 * (tgt_xyz - ee_xyz) + 0.30 * torch.randn((n, 3), generator=g)
    ee_next = 0.82 * ee_xyz + 0.50 * act_3d + 0.02 * torch.randn((n, 3), generator=g)
    tgt_next = tgt_xyz + 0.01 * torch.randn((n, 3), generator=g)

    # Primary Camera 0 (overhead) sees (ee_x, ee_y, tgt_x, tgt_y), blind to vertical Z!
    h0_t = torch.cat([ee_xyz[:, :2], tgt_xyz[:, :2]], dim=-1) + 0.02 * torch.randn((n, 4), generator=g)
    h0_n = torch.cat([ee_next[:, :2], tgt_next[:, :2]], dim=-1) + 0.02 * torch.randn((n, 4), generator=g)

    # Auxiliary Camera 1 (side) sees:
    #   col 0: shared ee_y
    #   col 1: controllable vertical ee_z (W_H > 0)
    #   col 2: pre-contact static vertical tgt_z (W_H = 0, O_H > 0!)
    #   col 3: curved 3D holonomic pose-coupled lamp glare (0.9 * ee_z + 0.8 * (ee_z^2 - E[ee_z^2]))
    #   cols 4..5: 15x slow moving background clutter!
    ez2_m = ee_xyz[:, 2:3].square().mean()
    glare_t = 0.90 * ee_xyz[:, 2:3] + 0.85 * (ee_xyz[:, 2:3].square() - ez2_m) + 0.03 * torch.randn((n, 1), generator=g)
    glare_n = 0.90 * ee_next[:, 2:3] + 0.85 * (ee_next[:, 2:3].square() - ez2_m) + 0.03 * torch.randn((n, 1), generator=g)
    clut_t = torch.randn((n, 2), generator=g) * 3.8
    clut_n = 0.96 * clut_t + 0.6 * torch.randn((n, 2), generator=g)

    h1_t = torch.cat([ee_xyz[:, 1:2], ee_xyz[:, 2:3], tgt_xyz[:, 2:3], glare_t, clut_t], dim=-1)
    h1_n = torch.cat([ee_next[:, 1:2], ee_next[:, 2:3], tgt_next[:, 2:3], glare_n, clut_n], dim=-1)

    u_comp, _, diag = infer_complementary_stereo_subspace(
        h0_t, h0_n, h1_t, h1_n, act_3d, max_complementary_dim=4, horizon=4
    )
    assert diag.complementary_rank == 2, f"Expected exact 2 complementary stereo axes (ee_z + tgt_z), got {diag}"
    # Clutter energy on cols 4..5 must be near zero (< 0.05)
    clutter_energy = float(u_comp[4:, :].square().sum().item())
    assert clutter_energy < 0.05, f"Expected < 0.05 clutter energy leak, got {clutter_energy:.4f}"
    # Must span tgt_z (col 2)!
    tgt_z_energy = float(u_comp[2, :].square().sum().item())
    assert tgt_z_energy > 0.80, f"Expected pre-contact tgt_z (col 2) to be rescued (>0.80), got {tgt_z_energy:.4f}"


def test_local_retina_contrast_norm_spatial_locality_and_zero_blackout_border_ring() -> None:
    """LocalRetinaContrastNorm must never leak distant backdrop clutter across >7px and must output 0 high-pass on blackouts."""
    retina = LocalRetinaContrastNorm(in_channels=3, kernel_size=7, contrast_floor=0.04)

    # 1. Constant blackout or MEAN_STD shifted constant frame -> exact 0.0 in chromaticity and high-pass channels everywhere
    const_frame = torch.full((2, 3, 32, 32), -1.45)
    out_const = retina(const_frame)
    assert out_const.shape == (2, 9, 32, 32)
    assert torch.allclose(out_const[:, 3:], torch.zeros_like(out_const[:, 3:]), atol=1.0e-6)

    # 2. Strict spatial locality: mutating upper backdrop rows y in [0..6] cannot alter foreground arm rows y in [14..31] by 1 bit!
    base_img = torch.rand((1, 3, 32, 32)) * 0.5
    pert_img = base_img.clone()
    pert_img[:, :, :7, :] = 1.0  # Massive upper-room flash/clutter
    out_base = retina(base_img)
    out_pert = retina(pert_img)
    max_fg_leak = float((out_base[:, :, 14:, :] - out_pert[:, :, 14:, :]).abs().max().item())
    assert max_fg_leak == 0.0, f"Global spatial leakage detected in LocalRetinaContrastNorm: {max_fg_leak}"


def test_fine_1_to_50_gripper_mode_and_clutter_preceding_complementary_z_are_preserved() -> None:
    """Regression test: (a) 1:50 fine gripper mode below floor_ev is never pruned; (b) huge persistent clutter preceding z at cap=1 is skipped."""
    from jepa_gramreg.subspace_flow import infer_controllable_subspace

    g = torch.Generator().manual_seed(202618)
    n = 420
    # (a) 1:50 fine gripper joint alongside large-sweep shoulder joint + 4 persistent zero-action clutter modes
    act_2d = torch.randn((n, 2), generator=g)
    shoulder_t = torch.randn((n, 1), generator=g) * 1.0
    shoulder_n = 0.85 * shoulder_t + 0.90 * act_2d[:, 0:1] + 0.02 * torch.randn((n, 1), generator=g)
    gripper_t = torch.randn((n, 1), generator=g) * 0.02
    gripper_n = 0.85 * gripper_t + 0.018 * act_2d[:, 1:2] + 0.0015 * torch.randn((n, 1), generator=g)
    clut_t = torch.randn((n, 4), generator=g) * 3.0
    clut_n = 0.985 * clut_t + 0.15 * torch.randn((n, 4), generator=g)

    z_t = torch.cat([shoulder_t, gripper_t, clut_t], dim=-1)
    z_n = torch.cat([shoulder_n, gripper_n, clut_n], dim=-1)
    u_ctrl, c_diag = infer_controllable_subspace(z_t, act_2d, z_n, horizon=5)
    assert c_diag.inferred_rank == 2, f"1:50 fine gripper mode was prematurely pruned: {c_diag}"
    assert float(u_ctrl[1, :].square().sum().item()) > 0.90

    # (b) Huge persistent clutter + pose-coupled glare outranking a weak complementary vertical z mode at max_complementary_dim=1
    act_3d = torch.randn((n, 3), generator=g) * 0.6
    xy_t = torch.randn((n, 2), generator=g) * 0.8
    xy_n = 0.85 * xy_t + 0.70 * act_3d[:, :2] + 0.02 * torch.randn((n, 2), generator=g)
    z_weak_t = torch.randn((n, 1), generator=g) * 0.03
    z_weak_n = 0.85 * z_weak_t + 0.022 * act_3d[:, 2:3] + 0.003 * torch.randn((n, 1), generator=g)
    huge_glare_t = 1.6 * (xy_t[:, 0:1].square() - xy_t[:, 0:1].square().mean()) + 0.02 * torch.randn((n, 1), generator=g)
    huge_glare_n = 1.6 * (xy_n[:, 0:1].square() - xy_t[:, 0:1].square().mean()) + 0.02 * torch.randn((n, 1), generator=g)
    huge_clut_t = torch.randn((n, 3), generator=g) * 6.0
    huge_clut_n = 0.99 * huge_clut_t + 0.25 * torch.randn((n, 3), generator=g)

    h1_t = torch.cat([huge_glare_t, huge_clut_t, z_weak_t], dim=-1)
    h1_n = torch.cat([huge_glare_n, huge_clut_n, z_weak_n], dim=-1)
    u_comp, _, s_diag = infer_complementary_stereo_subspace(
        xy_t, xy_n, h1_t, h1_n, act_3d, max_complementary_dim=1, horizon=4
    )
    assert s_diag.complementary_rank == 1 and s_diag.controllable_complementary_rank == 1, f"Missed z_weak behind clutter: {s_diag}"
    assert float(u_comp[4, 0].abs().item()) > 0.94, f"Expected z_weak (col 4) alignment > 0.94, got {u_comp.squeeze(-1)}"

