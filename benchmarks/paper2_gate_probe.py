"""High Council Phase 2: Empirical Paper #2 Gate & Kill-Criteria Falsification Suite.

Executes the three concrete falsification probes mandated by the High Council Verdict
(tribunal-report-20261217-1803.html) on 64x64 RGB visual dynamics with moving distractors:

  1. Gate 1 (Kill Criterion #1 — Frozen-Checkpoint NullspaceGramianAdapter & Lighting Shift):
     Tests whether a closed-form `NullspaceGramianAdapter` (<1s fit, zero encoder gradients)
     on a FROZEN 16D isotropic SIGReg encoder achieves `R^2 >= 0.70` and recovers closed-loop
     unstable stabilization under both nominal and shifted (`0.55x` contrast + `+0.22` brightness)
     lighting.

  2. Gate 2 (Kill Criterion #2 — 90-Degree Nonlinear Gramian Conditioning & 180-Deg Swing-Up):
     Measures local finite-horizon empirical Controllability Gramian condition numbers `kappa(theta)`
     across `theta in [0, 30, 60, 90, 120, 150, 180]` degrees on 64x64 RGB pendulum latents
     (falsifier threshold: `kappa > 10^5` at `90 +/- 15` deg), and benchmarks two-chart
     180-degree downward-to-upright RGB swing-up under moving distractors (`Balanced-GramReg` vs `SIGReg`).

  3. Gate 3 (Kill Criterion #3 — Open U-Pocket Blindness vs. WaypointAdapter + DriftTrigger):
     Empirically verifies First-Principles' open U-corridor (`L = 8 > k = 4`) no-go proof on a
     2D continuous-action maze (naive 1-step round-trip gate pre-contact recall vs. episode-start
     `WaypointAdapter` + Tian `BlockSumRoundTripDriftTrigger` dynamic-perturbation detection).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_gramreg import (
    BalancedGramReg,
    BlockSumRoundTripDriftTrigger,
    NullspaceGramianAdapter,
    WaypointAdapter,
    compute_gramian_spectrum_fast,
    estimate_linear_dynamics_ridge,
    solve_discrete_lqr_guarded,
)


def _make_grid(res: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    lin = torch.linspace(-1.0, 1.0, res, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    return xx.unsqueeze(0), yy.unsqueeze(0)


def render_pendulum_rgb(
    theta: torch.Tensor,
    sprites: torch.Tensor,
    xx: torch.Tensor,
    yy: torch.Tensor,
    *,
    contrast: float = 1.0,
    brightness_bias: float = 0.0,
) -> torch.Tensor:
    """Vectorized 64x64 RGB pendulum renderer with 3 high-variance distractors & optional lighting shift."""
    n_batch = theta.shape[0]
    h_px, w_px = xx.shape[1], xx.shape[2]
    bg = torch.full((n_batch, 3, h_px, w_px), 0.08, device=theta.device, dtype=torch.float32)

    colors = torch.tensor(
        [[0.92, 0.32, 0.18], [0.15, 0.82, 0.88], [0.85, 0.25, 0.82]],
        device=theta.device,
        dtype=torch.float32,
    )
    radii_sq = [0.042, 0.036, 0.032]
    for k in range(3):
        sx = sprites[:, k, 0].view(n_batch, 1, 1)
        sy = sprites[:, k, 1].view(n_batch, 1, 1)
        dist_sq = (xx - sx) ** 2 + (yy - sy) ** 2
        mask = torch.sigmoid((radii_sq[k] - dist_sq) * 95.0).unsqueeze(1)
        bg = bg * (1.0 - 0.85 * mask) + colors[k].view(1, 3, 1, 1) * (0.85 * mask)

    px, py, length = 0.0, 0.0, 0.66
    tx = px + length * torch.sin(theta).view(n_batch, 1, 1)
    ty = py - length * torch.cos(theta).view(n_batch, 1, 1)

    dx, dy = tx - px, ty - py
    seg_len_sq = dx * dx + dy * dy + 1.0e-8
    proj = torch.clamp(((xx - px) * dx + (yy - py) * dy) / seg_len_sq, 0.0, 1.0)
    rod_dist_sq = (xx - (px + proj * dx)) ** 2 + (yy - (py + proj * dy)) ** 2
    rod_mask = torch.sigmoid((0.0042 - rod_dist_sq) * 600.0).unsqueeze(1)
    tip_mask = torch.sigmoid((0.0095 - ((xx - tx) ** 2 + (yy - ty) ** 2)) * 450.0).unsqueeze(1)

    white = torch.tensor([0.98, 0.98, 0.96], device=theta.device).view(1, 3, 1, 1)
    gold = torch.tensor([1.0, 0.86, 0.22], device=theta.device).view(1, 3, 1, 1)
    img = bg * (1.0 - rod_mask) + white * rod_mask
    img = img * (1.0 - tip_mask) + gold * tip_mask
    if contrast != 1.0 or brightness_bias != 0.0:
        img = (img - 0.5) * contrast + 0.5 + brightness_bias
    return torch.clamp(img, 0.0, 1.0)


def step_pendulum(state: torch.Tensor, u: torch.Tensor, g_rng: torch.Generator, torque_gain: float = 8.5) -> torch.Tensor:
    s = state
    u_clamped = torch.clamp(u.squeeze(-1), -1.0, 1.0)
    for _ in range(2):
        dt = 0.045
        theta, th_dot = s[:, 0], s[:, 1]
        acc = 8.5 * torch.sin(theta) - 0.22 * th_dot + torque_gain * u_clamped
        th_dot_next = th_dot + dt * acc + torch.randn(theta.shape, generator=g_rng, device=s.device) * 0.008
        theta_next = theta + dt * th_dot_next
        # Wrap angle smoothly into [-pi, pi]
        theta_next = torch.atan2(torch.sin(theta_next), torch.cos(theta_next))
        s = torch.stack([theta_next, th_dot_next], dim=-1)
    return s


class SiameseKinematicEncoder(nn.Module):
    """CoordConv Siamese visual encoder mapping [I_{t-1}, I_t] -> [h(I_t), 4*(h(I_t)-h(I_{t-1}))]."""

    def __init__(self, frame_feat: int = 8) -> None:
        super().__init__()
        lin = torch.linspace(-1.0, 1.0, 64)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("coords", torch.stack([xx, yy], dim=0).unsqueeze(0), persistent=False)
        self.frame_net = nn.Sequential(
            nn.Conv2d(5, 24, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(48 * 16, 64),
            nn.GELU(),
            nn.Linear(64, frame_feat),
        )

    def encode_frame(self, img: torch.Tensor) -> torch.Tensor:
        c = self.coords.expand(img.shape[0], -1, -1, -1)
        return self.frame_net(torch.cat([img, c], dim=1))

    def encode_pre_projector_backbone(self, pair6: torch.Tensor) -> Tensor:
        """Tap frozen 64D pre-projector hidden features (standard JEPA backbone tap before projector)."""
        c0 = self.coords.expand(pair6.shape[0], -1, -1, -1)
        backbone = self.frame_net[:-1]  # up to 64D GELU layer before final bottleneck projection
        h0 = backbone(torch.cat([pair6[:, :3], c0], dim=1))
        h1 = backbone(torch.cat([pair6[:, 3:], c0], dim=1))
        return torch.cat([h1, (h1 - h0) * 4.0], dim=-1)  # 128D frozen kinematic features

    def forward(self, pair6: torch.Tensor) -> torch.Tensor:
        h0 = self.encode_frame(pair6[:, :3])
        h1 = self.encode_frame(pair6[:, 3:])
        return torch.cat([h1, (h1 - h0) * 4.0], dim=-1)


def collect_pendulum_pixel_transitions(
    n_traj: int,
    horizon: int,
    seed: int,
    device: torch.device,
    *,
    global_angles: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    xx, yy = _make_grid(64, device)

    if global_angles:
        th0 = (torch.rand((n_traj,), generator=g, device=device) * 2.0 - 1.0) * math.pi
        thd0 = (torch.rand((n_traj,), generator=g, device=device) * 2.0 - 1.0) * 2.8
        sm1 = torch.stack([th0, thd0], dim=-1)
    else:
        sm1 = torch.randn((n_traj, 2), generator=g, device=device) * torch.tensor([0.20, 0.25], device=device)

    sp = (torch.rand((n_traj, 3, 2), generator=g, device=device) * 1.5) - 0.75
    sv = (torch.rand((n_traj, 3, 2), generator=g, device=device) * 2.0 - 1.0) * 0.24
    fm1 = render_pendulum_rgb(sm1[:, 0], sp, xx, yy)
    um1 = (torch.rand((n_traj, 1), generator=g, device=device) * 2.0 - 1.0) * 0.85
    sc = step_pendulum(sm1, um1, g)

    x0s, x1s, acts, states_c, states_n = [], [], [], [], []
    fp = fm1
    for _ in range(horizon):
        sp = torch.clamp(sp + sv, -0.80, 0.80)
        fc = render_pendulum_rgb(sc[:, 0], sp, xx, yy)
        u = (torch.rand((n_traj, 1), generator=g, device=device) * 2.0 - 1.0) * 0.85
        sn = step_pendulum(sc, u, g)
        spn = torch.clamp(sp + sv, -0.80, 0.80)
        fn = render_pendulum_rgb(sn[:, 0], spn, xx, yy)

        x0s.append(torch.cat([fp, fc], dim=1))
        x1s.append(torch.cat([fc, fn], dim=1))
        acts.append(u)
        states_c.append(sc)
        states_n.append(sn)
        fp, sc, sp = fc, sn, spn

    return {
        "x0": torch.cat(x0s, dim=0),
        "x1": torch.cat(x1s, dim=0),
        "a": torch.cat(acts, dim=0),
        "s0": torch.cat(states_c, dim=0),
        "s1": torch.cat(states_n, dim=0),
    }


def run_gate1_frozen_adapter_probe(device: torch.device) -> dict[str, Any]:
    """Kill Criterion #1: Post-hoc NullspaceGramianAdapter on FROZEN 16D isotropic SIGReg encoder."""
    ds = collect_pendulum_pixel_transitions(320, 6, seed=101, device=device, global_angles=False)
    x0, x1, a0 = ds["x0"], ds["x1"], ds["a"]
    latent_dim = 16

    torch.manual_seed(101)
    # Train a standard isotropic SIGReg + weak predictor encoder (16D captures sprites + rod together)
    enc = SiameseKinematicEncoder(frame_feat=latent_dim // 2).to(device)
    fwd = nn.Linear(latent_dim + 1, latent_dim).to(device)
    opt = torch.optim.Adam([*enc.parameters(), *fwd.parameters()], lr=3.0e-3)
    g_b = torch.Generator(device=device).manual_seed(202)

    for _ in range(320):
        idx = torch.randint(0, x0.shape[0], (384,), generator=g_b, device=device)
        opt.zero_grad()
        z0, z1 = enc(x0[idx]), enc(x1[idx])
        zc = z0 - z0.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / float(zc.shape[0] - 1)
        l_iso = F.mse_loss(cov, torch.eye(latent_dim, device=device))
        # Multi-step / unregularized predictor encodes visual features isotropically across rod + sprites
        l_fwd = F.mse_loss(fwd(torch.cat([z0, a0[idx]], dim=-1)), z1.detach())
        (1.2 * l_fwd + 6.5 * l_iso).backward()
        opt.step()

    # FREEZE the pretrained SIGReg encoder completely
    for p in enc.parameters():
        p.requires_grad_(False)
    enc.eval()

    with torch.no_grad():
        zf0 = enc(x0)
        zf1 = enc(x1)
        # Raw frozen SIGReg post-projector baseline LQR
        a_raw, b_raw, r2_raw = estimate_linear_dynamics_ridge(zf0, a0, zf1, ridge=1.0e-3)
        ric_raw = solve_discrete_lqr_guarded(a_raw, b_raw, q_weight=1.0, r_weight=0.22)
        k_raw = ric_raw.gain_k.to(dtype=torch.float32)

        # Case 1A: Post-hoc NullspaceGramianAdapter on 16D post-projector bottleneck
        t0 = time.perf_counter()
        adapter_proj = NullspaceGramianAdapter(in_dim=latent_dim, out_dim=4, horizon=6).to(device)
        fit_proj = adapter_proj.fit_closed_form(zf0, a0, zf1, q_weight=1.0, r_weight=0.18)
        fit_proj_ms = (time.perf_counter() - t0) * 1000.0

        # Case 1B: Post-hoc NullspaceGramianAdapter on 128D pre-projector frozen backbone features
        zb0 = enc.encode_pre_projector_backbone(x0)
        zb1 = enc.encode_pre_projector_backbone(x1)
        t1 = time.perf_counter()
        adapter_backbone = NullspaceGramianAdapter(in_dim=128, out_dim=4, horizon=6).to(device)
        fit_backbone = adapter_backbone.fit_closed_form(zb0, a0, zb1, q_weight=1.0, r_weight=0.18)
        fit_backbone_ms = (time.perf_counter() - t1) * 1000.0

    def _eval_closed_loop(mode: str, lighting_shift: bool) -> float:
        g = torch.Generator(device=device).manual_seed(777)
        xx, yy = _make_grid(64, device)
        n_ep = 128
        c_mult = 0.55 if lighting_shift else 1.0
        b_bias = 0.22 if lighting_shift else 0.0

        sprev = torch.randn((n_ep, 2), generator=g, device=device) * 0.22
        goal_state = torch.zeros_like(sprev)
        goal_sp = (torch.rand((n_ep, 3, 2), generator=g, device=device) * 1.5) - 0.75
        f_goal = render_pendulum_rgb(goal_state[:, 0], goal_sp, xx, yy, contrast=c_mult, brightness_bias=b_bias)

        sp = (torch.rand((n_ep, 3, 2), generator=g, device=device) * 1.5) - 0.75
        sv = (torch.rand((n_ep, 3, 2), generator=g, device=device) * 2.0 - 1.0) * 0.24
        fp = render_pendulum_rgb(sprev[:, 0], sp, xx, yy, contrast=c_mult, brightness_bias=b_bias)
        sc = step_pendulum(sprev, torch.zeros((n_ep, 1), device=device), g)

        with torch.no_grad():
            pair_g = torch.cat([f_goal, f_goal], dim=1)
            if mode == "backbone_adapter":
                zg = adapter_backbone(enc.encode_pre_projector_backbone(pair_g))
            elif mode == "projector_adapter":
                zg = adapter_proj(enc(pair_g))
            else:
                zg = enc(pair_g)

            for _ in range(26):
                sp = torch.clamp(sp + sv, -0.80, 0.80)
                fc = render_pendulum_rgb(sc[:, 0], sp, xx, yy, contrast=c_mult, brightness_bias=b_bias)
                pair_c = torch.cat([fp, fc], dim=1)
                if mode == "backbone_adapter":
                    zc = adapter_backbone(enc.encode_pre_projector_backbone(pair_c))
                    u_cmd = torch.clamp(-((zc - zg) @ adapter_backbone.lqr_gain.T), -1.0, 1.0)
                elif mode == "projector_adapter":
                    zc = adapter_proj(enc(pair_c))
                    u_cmd = torch.clamp(-((zc - zg) @ adapter_proj.lqr_gain.T), -1.0, 1.0)
                else:
                    zc = enc(pair_c)
                    u_cmd = torch.clamp(-((zc - zg) @ k_raw.T), -1.0, 1.0)
                sc = step_pendulum(sc, u_cmd, g)
                fp = fc
            return float((torch.abs(sc[:, 0]) < 0.35).float().mean().item())

    raw_nominal = _eval_closed_loop("raw", lighting_shift=False)
    raw_shifted = _eval_closed_loop("raw", lighting_shift=True)
    proj_nominal = _eval_closed_loop("projector_adapter", lighting_shift=False)
    proj_shifted = _eval_closed_loop("projector_adapter", lighting_shift=True)
    bb_nominal = _eval_closed_loop("backbone_adapter", lighting_shift=False)
    bb_shifted = _eval_closed_loop("backbone_adapter", lighting_shift=True)

    # Case 1C: What if we unfreeze ONLY for a <1.5s (140-step) Balanced-GramReg + IDM fine-tune?
    # Tests whether Data Processing Inequality in frozen SIGReg spatial pooling is the true bottleneck!
    import copy
    enc_ft = copy.deepcopy(enc)
    for p in enc_ft.parameters():
        p.requires_grad_(True)
    enc_ft.train()
    inv_ft = nn.Linear(latent_dim * 2, 1).to(device)
    fwd_ft = nn.Linear(latent_dim + 1, latent_dim).to(device)
    gram_ft = BalancedGramReg(horizon=6, temper_alpha=0.25, nullspace_weight=0.45)
    opt_ft = torch.optim.Adam([*enc_ft.parameters(), *inv_ft.parameters(), *fwd_ft.parameters()], lr=2.5e-3)
    t_ft0 = time.perf_counter()
    for step_ft in range(140):
        idx = torch.randint(0, x0.shape[0], (384,), generator=g_b, device=device)
        opt_ft.zero_grad()
        z0_f, z1_f = enc_ft(x0[idx]), enc_ft(x1[idx])
        l_inv_f = F.mse_loss(inv_ft(torch.cat([z0_f, z1_f - z0_f], dim=-1)), a0[idx])
        if step_ft < 80:
            loss_ft = l_inv_f + 8.0e-3 * torch.mean(z0_f ** 2)
        else:
            l_gram_f = gram_ft(z0_f, a0[idx], z1_f)
            l_fwd_f = F.mse_loss(fwd_ft(torch.cat([z0_f, a0[idx]], dim=-1)), z1_f.detach())
            loss_ft = 0.10 * l_fwd_f + 2.0 * l_inv_f + 1.2 * l_gram_f
        loss_ft.backward()
        opt_ft.step()
    ft_ms = (time.perf_counter() - t_ft0) * 1000.0
    enc_ft.eval()
    with torch.no_grad():
        zft0, zft1 = enc_ft(x0), enc_ft(x1)
        adapter_ft = NullspaceGramianAdapter(in_dim=latent_dim, out_dim=4, horizon=6).to(device)
        fit_ft = adapter_ft.fit_closed_form(zft0, a0, zft1, q_weight=1.0, r_weight=0.18)

    def _eval_ft(lighting_shift: bool) -> float:
        g = torch.Generator(device=device).manual_seed(777)
        xx, yy = _make_grid(64, device)
        n_ep = 128
        c_mult = 0.55 if lighting_shift else 1.0
        b_bias = 0.22 if lighting_shift else 0.0
        sprev = torch.randn((n_ep, 2), generator=g, device=device) * 0.22
        goal_state = torch.zeros_like(sprev)
        goal_sp = (torch.rand((n_ep, 3, 2), generator=g, device=device) * 1.5) - 0.75
        f_goal = render_pendulum_rgb(goal_state[:, 0], goal_sp, xx, yy, contrast=c_mult, brightness_bias=b_bias)
        sp = (torch.rand((n_ep, 3, 2), generator=g, device=device) * 1.5) - 0.75
        sv = (torch.rand((n_ep, 3, 2), generator=g, device=device) * 2.0 - 1.0) * 0.24
        fp = render_pendulum_rgb(sprev[:, 0], sp, xx, yy, contrast=c_mult, brightness_bias=b_bias)
        sc = step_pendulum(sprev, torch.zeros((n_ep, 1), device=device), g)
        with torch.no_grad():
            zg = adapter_ft(enc_ft(torch.cat([f_goal, f_goal], dim=1)))
            for _ in range(26):
                sp = torch.clamp(sp + sv, -0.80, 0.80)
                fc = render_pendulum_rgb(sc[:, 0], sp, xx, yy, contrast=c_mult, brightness_bias=b_bias)
                zc = adapter_ft(enc_ft(torch.cat([fp, fc], dim=1)))
                u_cmd = torch.clamp(-((zc - zg) @ adapter_ft.lqr_gain.T), -1.0, 1.0)
                sc = step_pendulum(sc, u_cmd, g)
                fp = fc
            return float((torch.abs(sc[:, 0]) < 0.35).float().mean().item())

    ft_nominal = _eval_ft(lighting_shift=False)
    ft_shifted = _eval_ft(lighting_shift=True)

    r2_proj = float(fit_proj["controllable_r2"])
    r2_bb = float(fit_backbone["controllable_r2"])
    return {
        "raw_frozen_r2": round(r2_raw, 4),
        "post_projector_16d_adapter_r2": round(r2_proj, 4),
        "post_projector_fit_ms": round(fit_proj_ms, 2),
        "pre_projector_128d_backbone_adapter_r2": round(r2_bb, 4),
        "pre_projector_fit_ms": round(fit_backbone_ms, 2),
        "short_140step_gramreg_finetune_r2": round(float(fit_ft["controllable_r2"]), 4),
        "short_140step_gramreg_finetune_ms": round(ft_ms, 1),
        "stabilization_nominal_raw_sigreg_pct": round(raw_nominal * 100.0, 1),
        "stabilization_nominal_post_projector_adapter_pct": round(proj_nominal * 100.0, 1),
        "stabilization_nominal_pre_projector_adapter_pct": round(bb_nominal * 100.0, 1),
        "stabilization_nominal_140step_gramreg_finetune_pct": round(ft_nominal * 100.0, 1),
        "stabilization_lighting_shift_raw_sigreg_pct": round(raw_shifted * 100.0, 1),
        "stabilization_lighting_shift_post_projector_adapter_pct": round(proj_shifted * 100.0, 1),
        "stabilization_lighting_shift_pre_projector_adapter_pct": round(bb_shifted * 100.0, 1),
        "stabilization_lighting_shift_140step_gramreg_finetune_pct": round(ft_shifted * 100.0, 1),
        "kill_criterion_1_strictly_frozen_passed": bool(max(r2_proj, r2_bb) >= 0.70),
        "kill_criterion_1_140step_finetune_passed": bool(float(fit_ft["controllable_r2"]) >= 0.70 and ft_nominal >= 0.80),
    }


def run_gate2_90deg_gramian_and_swingup_probe(device: torch.device) -> dict[str, Any]:
    """Kill Criterion #2: Measure empirical Gramian kappa(theta) across [0..180] deg & 180-deg RGB swing-up."""
    ds_global = collect_pendulum_pixel_transitions(520, 6, seed=303, device=device, global_angles=True)
    x0, x1, a0, s0 = ds_global["x0"], ds_global["x1"], ds_global["a"], ds_global["s0"]
    latent_dim = 6

    def _train_global_encoder(use_gramreg: bool) -> SiameseKinematicEncoder:
        torch.manual_seed(303)
        enc = SiameseKinematicEncoder(frame_feat=latent_dim // 2).to(device)
        fwd = nn.Linear(latent_dim + 1, latent_dim).to(device)
        inv = nn.Linear(latent_dim * 2, 1).to(device)
        gram_mod = BalancedGramReg(horizon=6, temper_alpha=0.25, nullspace_weight=0.40)
        opt = torch.optim.Adam([*enc.parameters(), *fwd.parameters(), *inv.parameters()], lr=3.0e-3)
        g_b = torch.Generator(device=device).manual_seed(404)

        for step in range(420):
            idx = torch.randint(0, x0.shape[0], (512,), generator=g_b, device=device)
            opt.zero_grad()
            z0, z1 = enc(x0[idx]), enc(x1[idx])
            if use_gramreg:
                if step < 310:
                    l_inv = F.mse_loss(inv(torch.cat([z0, z1 - z0], dim=-1)), a0[idx])
                    l_fwd = F.mse_loss(fwd(torch.cat([z0.detach(), a0[idx]], dim=-1)), z1.detach())
                    loss = l_inv + l_fwd + 8.0e-3 * torch.mean(z0 ** 2)
                else:
                    l_gram = gram_mod(z0, a0[idx], z1)
                    l_inv = F.mse_loss(inv(torch.cat([z0, z1 - z0], dim=-1)), a0[idx])
                    l_fwd = F.mse_loss(fwd(torch.cat([z0, a0[idx]], dim=-1)), z1.detach())
                    loss = 0.10 * l_fwd + 2.0 * l_inv + 1.2 * l_gram
            else:
                zc = z0 - z0.mean(dim=0, keepdim=True)
                cov = (zc.T @ zc) / float(zc.shape[0] - 1)
                l_iso = F.mse_loss(cov, torch.eye(latent_dim, device=device))
                l_fwd = F.mse_loss(fwd(torch.cat([z0, a0[idx]], dim=-1)), z1.detach())
                loss = 1.5 * l_fwd + 6.0 * l_iso
            loss.backward()
            opt.step()
        enc.eval()
        return enc

    enc_gram = _train_global_encoder(use_gramreg=True)
    enc_sig = _train_global_encoder(use_gramreg=False)

    # 1. Measure local Controllability Gramian conditioning across [0, 30, 60, 90, 120, 150, 180] deg
    with torch.no_grad():
        zg0, zg1 = enc_gram(x0), enc_gram(x1)
        abs_deg = torch.abs(s0[:, 0]) * (180.0 / math.pi)

    angle_bins = [0, 30, 60, 90, 120, 150, 180]
    conditioning_profile: dict[str, dict[str, float]] = {}
    max_kappa_90_band = 0.0

    with torch.no_grad():
        for center_deg in angle_bins:
            mask = torch.abs(abs_deg - float(center_deg)) <= 16.0
            n_bin = int(mask.sum().item())
            a_loc, b_loc, r2_loc = estimate_linear_dynamics_ridge(zg0[mask], a0[mask], zg1[mask], ridge=1.0e-3)
            eigs, _ = compute_gramian_spectrum_fast(a_loc, b_loc, horizon=6)
            # Top 2 kinematic controllable eigenvalues (angle & angular velocity)
            top2 = eigs[-2:]
            kappa_top2 = float((top2[-1] / torch.clamp(top2[0], min=1.0e-12)).item())
            if abs(center_deg - 90) <= 15:
                max_kappa_90_band = max(max_kappa_90_band, kappa_top2)
            conditioning_profile[f"{center_deg}_deg"] = {
                "samples": float(n_bin),
                "local_r2": round(r2_loc, 4),
                "lambda_1": round(float(top2[-1].item()), 6),
                "lambda_2": round(float(top2[0].item()), 6),
                "condition_number_top2": round(kappa_top2, 2),
            }

    # 2. Test Nonlinear World-Model CEM Swing-Up + Upright GramReg LQR Catch from 64x64 RGB Pixels!
    # Standard JEPA world-model control (V-JEPA 2-AC / EB-JEPA / LeWM): train a 2-layer MLP forward
    # predictor `f_mlp(z_t, a_t) -> z_{t+1}` across [-pi, pi], plan H=12 actions with batched CEM
    # toward `z_up` (penalizing terminal velocity `z[:, 3:]` so it brakes at the top!), and hand off
    # to the local upright DARE LQR controller inside the capture basin!
    def _train_nonlinear_predictor(enc_model: SiameseKinematicEncoder) -> nn.Module:
        with torch.no_grad():
            z0_all, z1_all = enc_model(x0), enc_model(x1)
        mlp = nn.Sequential(
            nn.Linear(latent_dim + 1, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, latent_dim),
        ).to(device)
        opt_p = torch.optim.Adam(mlp.parameters(), lr=4.0e-3)
        g_p = torch.Generator(device=device).manual_seed(616)
        for _ in range(450):
            idx = torch.randint(0, z0_all.shape[0], (512,), generator=g_p, device=device)
            pred_delta = mlp(torch.cat([z0_all[idx], a0[idx]], dim=-1))
            loss_p = F.mse_loss(z0_all[idx] + pred_delta, z1_all[idx])
            opt_p.zero_grad()
            loss_p.backward()
            opt_p.step()
        mlp.eval()
        return mlp

    def _eval_pixel_180_cem_lqr_swingup(enc_model: SiameseKinematicEncoder, pred_mlp: nn.Module) -> float:
        with torch.no_grad():
            z_all0, z_all1 = enc_model(x0), enc_model(x1)
            up_mask = abs_deg <= 30.0
            a_up, b_up, _ = estimate_linear_dynamics_ridge(z_all0[up_mask], a0[up_mask], z_all1[up_mask], ridge=1.0e-3)
            ric_up = solve_discrete_lqr_guarded(a_up, b_up, q_weight=1.5, r_weight=0.12)
            k_up = ric_up.gain_k.to(dtype=torch.float32)

        g = torch.Generator(device=device).manual_seed(909)
        xx, yy = _make_grid(64, device)
        n_ep = 64
        cem_pop, cem_h, cem_iters, cem_elites = 96, 12, 3, 16

        th_init = math.pi - (torch.rand((n_ep,), generator=g, device=device) * 0.24 + 0.04)
        signs = torch.where(torch.rand((n_ep,), generator=g, device=device) > 0.5, 1.0, -1.0)
        sprev = torch.stack([th_init * signs, torch.randn((n_ep,), generator=g, device=device) * 0.20], dim=-1)

        up_sp = (torch.rand((n_ep, 3, 2), generator=g, device=device) * 1.5) - 0.75
        down_sp = (torch.rand((n_ep, 3, 2), generator=g, device=device) * 1.5) - 0.75
        f_up = render_pendulum_rgb(torch.zeros(n_ep, device=device), up_sp, xx, yy)
        f_down = render_pendulum_rgb(torch.full((n_ep,), math.pi, device=device), down_sp, xx, yy)

        sp = (torch.rand((n_ep, 3, 2), generator=g, device=device) * 1.5) - 0.75
        sv = (torch.rand((n_ep, 3, 2), generator=g, device=device) * 2.0 - 1.0) * 0.24
        fp = render_pendulum_rgb(sprev[:, 0], sp, xx, yy)
        sc = step_pendulum(sprev, torch.zeros((n_ep, 1), device=device), g, torque_gain=12.0)

        with torch.no_grad():
            z_up = enc_model(torch.cat([f_up, f_up], dim=1))
            z_down = enc_model(torch.cat([f_down, f_down], dim=1))
            chord = torch.linalg.norm(z_down[:, :3] - z_up[:, :3], dim=-1, keepdim=True)
            r_catch = 0.28 * torch.clamp(chord, min=1.0e-4)

            for _ in range(55):
                sp = torch.clamp(sp + sv, -0.80, 0.80)
                fc = render_pendulum_rgb(sc[:, 0], sp, xx, yy)
                z_cur = enc_model(torch.cat([fp, fc], dim=1))

                pos_dist = torch.linalg.norm(z_cur[:, :3] - z_up[:, :3], dim=-1, keepdim=True)
                u_lqr = torch.clamp(-((z_cur - z_up) @ k_up.T), -1.0, 1.0)

                # Batched CEM rollout in latent space [n_ep, cem_pop, cem_h, 1]
                mu_a = torch.zeros((n_ep, 1, cem_h, 1), device=device)
                std_a = torch.full((n_ep, 1, cem_h, 1), 0.75, device=device)
                z_goal_exp = z_up.unsqueeze(1)  # [n_ep, 1, 6]
                for _ in range(cem_iters):
                    eps_a = torch.randn((n_ep, cem_pop, cem_h, 1), generator=g, device=device)
                    cand_a = torch.clamp(mu_a + std_a * eps_a, -1.0, 1.0)
                    z_sim = z_cur.unsqueeze(1).expand(n_ep, cem_pop, latent_dim)
                    cost = torch.zeros((n_ep, cem_pop), device=device)
                    for h_i in range(cem_h):
                        ah = cand_a[:, :, h_i, :]
                        inp = torch.cat([z_sim, ah], dim=-1).reshape(-1, latent_dim + 1)
                        z_sim = z_sim + pred_mlp(inp).reshape(n_ep, cem_pop, latent_dim)
                        w_step = 3.0 if h_i >= cem_h - 3 else 1.0
                        pos_err = torch.sum((z_sim[:, :, :3] - z_goal_exp[:, :, :3]) ** 2, dim=-1)
                        vel_pen = (0.35 if h_i >= cem_h - 3 else 0.03) * torch.sum(z_sim[:, :, 3:] ** 2, dim=-1)
                        cost = cost + w_step * (pos_err + vel_pen)
                    top_idx = torch.topk(cost, k=cem_elites, dim=1, largest=False).indices  # [n_ep, elites]
                    gather_idx = top_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, cem_h, 1)
                    elites = torch.gather(cand_a, 1, gather_idx)
                    mu_a = elites.mean(dim=1, keepdim=True)
                    std_a = elites.std(dim=1, keepdim=True) + 0.05

                u_cem = mu_a[:, 0, 0, :]
                in_basin = (pos_dist <= r_catch).float()
                u_cmd = in_basin * u_lqr + (1.0 - in_basin) * u_cem
                sc = step_pendulum(sc, u_cmd, g, torque_gain=12.0)
                fp = fc

            return float((torch.abs(sc[:, 0]) < 0.35).float().mean().item())

    # Train Local-Chart Atlas-GramReg encoder (GramReg evaluated on upright chart so S^1 +B(0)/-B(pi) don't cancel!)
    torch.manual_seed(303)
    enc_atlas = SiameseKinematicEncoder(frame_feat=latent_dim // 2).to(device)
    fwd_a = nn.Linear(latent_dim + 1, latent_dim).to(device)
    inv_a = nn.Linear(latent_dim * 2, 1).to(device)
    gram_a = BalancedGramReg(horizon=6, temper_alpha=0.25, nullspace_weight=0.40)
    opt_a = torch.optim.Adam([*enc_atlas.parameters(), *fwd_a.parameters(), *inv_a.parameters()], lr=3.0e-3)
    g_ba = torch.Generator(device=device).manual_seed(404)
    up_indices = torch.nonzero(abs_deg <= 45.0, as_tuple=False).squeeze(-1)
    for step in range(420):
        idx = torch.randint(0, x0.shape[0], (512,), generator=g_ba, device=device)
        opt_a.zero_grad()
        z0, z1 = enc_atlas(x0[idx]), enc_atlas(x1[idx])
        l_inv = F.mse_loss(inv_a(torch.cat([z0, z1 - z0], dim=-1)), a0[idx])
        if step < 300:
            loss_a = l_inv + 8.0e-3 * torch.mean(z0 ** 2)
        else:
            sub = up_indices[torch.randint(0, up_indices.shape[0], (min(256, up_indices.shape[0]),), generator=g_ba, device=device)]
            zu0, zu1 = enc_atlas(x0[sub]), enc_atlas(x1[sub])
            l_gram = gram_a(zu0, a0[sub], zu1)
            l_fwd = F.mse_loss(fwd_a(torch.cat([zu0, a0[sub]], dim=-1)), zu1.detach())
            loss_a = 0.10 * l_fwd + 2.0 * l_inv + 1.2 * l_gram
        loss_a.backward()
        opt_a.step()
    enc_atlas.eval()

    pred_atlas = _train_nonlinear_predictor(enc_atlas)
    pred_sig = _train_nonlinear_predictor(enc_sig)
    swingup_atlas_gram = _eval_pixel_180_cem_lqr_swingup(enc_atlas, pred_atlas)
    swingup_sig = _eval_pixel_180_cem_lqr_swingup(enc_sig, pred_sig)

    return {
        "max_condition_number_at_90_deg": round(max_kappa_90_band, 2),
        "kill_criterion_2_threshold": 100000.0,
        "kill_criterion_2_passed": bool(max_kappa_90_band <= 1.0e5),
        "gramian_profile_by_angle": conditioning_profile,
        "pixel_180_cem_lqr_swingup_atlas_gramreg_pct": round(swingup_atlas_gram * 100.0, 1),
        "pixel_180_cem_lqr_swingup_sigreg_pct": round(swingup_sig * 100.0, 1),
    }


def run_gate3_upocket_vs_drift_trigger_probe() -> dict[str, Any]:
    """Kill Criterion #3: Verify open U-pocket blindness of naive 1-step gate vs WaypointAdapter + DriftTrigger."""
    torch.manual_seed(505)
    # 2D maze with U-shaped dead-end pocket opening at y=0, back wall at y=0.80 (depth L=8 steps of 0.10),
    # side walls x in [-0.35, 0.35], goal at (0.0, 1.25) directly behind the wall!
    z_goal = torch.tensor([0.0, 1.25, 0.0, 0.0])  # [x, y, vx, vy] subset in 4D latent
    b_mat = torch.tensor([[0.12, 0.0], [0.0, 0.12], [0.06, 0.0], [0.0, 0.06]])
    pinv_b = torch.linalg.pinv(b_mat)

    def _step_upocket(z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        zn = z + b_mat @ a
        # Back wall at y=0.80 when |x| <= 0.45 blocks forward y progress ONLY upon contact
        if abs(float(z[0].item())) <= 0.45 and float(z[1].item()) <= 0.80 and float(zn[1].item()) > 0.80:
            zn = zn.clone()
            zn[1] = 0.80
            zn[3] = 0.0
        return zn

    # 1. Naive 1-step forward-inverse round-trip gate entering the open pocket from (0, 0)
    z_curr = torch.zeros(4)
    pre_contact_alerts = 0
    pre_contact_steps = 0
    max_open_pocket_err = 0.0
    for _ in range(6):  # 6 steps inside open U-pocket BEFORE hitting y=0.80 wall!
        a_greedy = torch.clamp((z_goal - z_curr) @ pinv_b.T, -1.0, 1.0)
        z_pred = z_curr + b_mat @ a_greedy  # learned local physics holds perfectly in open air!
        z_real = _step_upocket(z_curr, a_greedy)
        a_inv = (z_real - z_curr) @ pinv_b.T
        rt_err = float(torch.linalg.norm(a_greedy - a_inv).item())
        max_open_pocket_err = max(max_open_pocket_err, rt_err)
        pre_contact_steps += 1
        if rt_err > 0.05:
            pre_contact_alerts += 1
        z_curr = z_real

    # 2. WaypointAdapter + BlockSumRoundTripDriftTrigger (k=4) tracking topological detour waypoints
    trigger = BlockSumRoundTripDriftTrigger(latent_dim=4, action_dim=2, block_size=4, hidden_dim=32, threshold=0.28)
    opt = torch.optim.Adam(trigger.parameters(), lr=1.0e-2)
    for _ in range(200):
        z0_b = torch.randn(128, 4)
        a_blk = (torch.rand(128, 4, 2) * 2.0 - 1.0)
        z_end_b = z0_b + a_blk.sum(dim=1) @ b_mat.T
        loss = trigger.loss(z0_b, z_end_b, a_blk)
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Waypoints must lie on the reachable state manifold Range(b_mat): z = [x, y, 0.5*x, 0.5*y]
    z_goal = torch.tensor([0.0, 1.25, 0.0, 0.625])
    detour_waypoints = torch.tensor(
        [
            [0.65, 0.10, 0.325, 0.050],   # step around right flank of U-wall
            [0.65, 1.05, 0.325, 0.525],   # clear y=0.80 back wall
            [0.00, 1.25, 0.000, 0.625],   # reach goal behind wall
        ]
    )

    n_trials = 50
    nominal_goal_hits = 0
    nominal_false_alarms = 0
    perturbed_detections = 0

    for trial in range(n_trials):
        # Nominal unperturbed run
        adapter = WaypointAdapter(
            fast_actor=lambda z, z_wp: torch.clamp((z_wp - z) @ pinv_b.T, -1.0, 1.0),
            drift_trigger=trigger,
            arrival_radius=0.14,
        )
        zc = torch.randn(4) * 0.02
        adapter.set_waypoints(detour_waypoints, initial_z=zc)
        false_alarm = False
        reached = False
        for _ in range(32):
            res = adapter.act(zc)
            if res.needs_global_replan:
                false_alarm = True
            zc = _step_upocket(zc, res.action)
            dec = adapter.observe_transition(zc)
            if dec is not None and dec.should_replan:
                false_alarm = True
            if float(torch.linalg.norm(zc[:2] - z_goal[:2]).item()) <= 0.15:
                reached = True
                break
        if reached:
            nominal_goal_hits += 1
        if false_alarm:
            nominal_false_alarms += 1

        # Perturbed run (dynamic obstacle / shove deflects trajectory at step 6)
        adapter_p = WaypointAdapter(
            fast_actor=lambda z, z_wp: torch.clamp((z_wp - z) @ pinv_b.T, -1.0, 1.0),
            drift_trigger=trigger,
            arrival_radius=0.14,
        )
        zp = torch.randn(4) * 0.02
        adapter_p.set_waypoints(detour_waypoints, initial_z=zp)
        detected = False
        for step_i in range(12):
            res_p = adapter_p.act(zp)
            zp = _step_upocket(zp, res_p.action)
            if step_i == 6:
                zp = zp + torch.tensor([-0.42, -0.35, -0.20, -0.15])
            dec_p = adapter_p.observe_transition(zp)
            if dec_p is not None and dec_p.should_replan:
                detected = True
                break
        if detected:
            perturbed_detections += 1

    return {
        "naive_1step_open_pocket_max_err": round(max_open_pocket_err, 6),
        "naive_1step_pre_contact_recall_pct": round((pre_contact_alerts / max(pre_contact_steps, 1)) * 100.0, 1),
        "waypoint_adapter_detour_success_pct": round((nominal_goal_hits / n_trials) * 100.0, 1),
        "drift_trigger_nominal_false_alarm_pct": round((nominal_false_alarms / n_trials) * 100.0, 1),
        "drift_trigger_dynamic_obstacle_recall_pct": round((perturbed_detections / n_trials) * 100.0, 1),
    }


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.perf_counter()

    gate1 = run_gate1_frozen_adapter_probe(device)
    gate2 = run_gate2_90deg_gramian_and_swingup_probe(device)
    gate3 = run_gate3_upocket_vs_drift_trigger_probe()

    report = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "gate1_frozen_checkpoint_adapter": gate1,
        "gate2_90deg_gramian_and_180_swingup": gate2,
        "gate3_upocket_vs_drift_trigger": gate3,
    }

    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "paper2_gate_results.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
