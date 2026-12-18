"""Unit tests for planner interfaces, cached-plan DriftTrigger, ecosystem wrappers, and hygiene."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from jepa_gramreg import (
    AsymmetricQuasimetricHead,
    BlockSumRoundTripDriftTrigger,
    DirectedLatentMetric,
    DriftTrigger,
    EBJEPAGramRegLoss,
    LeJEPAGramRegLoss,
    NullspaceGramianAdapter,
    WaypointAdapter,
    require_upstream_license_opt_in,
)


def test_asymmetric_quasimetric_satisfies_protocol_and_breaks_symmetry_lockin() -> None:
    """Why: Preplay (arXiv:2612.21260) & First-Principles showed one-way walls/gravity violate
    symmetric Euclidean metrics. DirectedLatentMetric must support d(z,z)=0, triangle inequality,
    and strict asymmetry d(a,b) != d(b,a).
    """
    torch.manual_seed(3)
    head = AsymmetricQuasimetricHead(latent_dim=8, embed_dim=16, asym_weight=0.25)
    assert isinstance(head, DirectedLatentMetric)

    z_a = torch.randn(8)
    z_b = torch.randn(8)
    z_c = torch.randn(8)

    d_aa = float(head.cost(z_a, z_a).item())
    d_ab = float(head.cost(z_a, z_b).item())
    d_ba = float(head.cost(z_b, z_a).item())
    d_bc = float(head.cost(z_b, z_c).item())
    d_ac = float(head.cost(z_a, z_c).item())

    assert abs(d_aa) < 1.0e-7
    assert d_ab > 0.0 and d_ba > 0.0
    assert abs(d_ab - d_ba) > 1.0e-2, "Quasimetric collapsed to symmetric distance!"
    assert d_ac <= d_ab + d_bc + 1.0e-5, "Triangle inequality violated!"


def test_waypoint_adapter_and_block_sum_drift_trigger() -> None:
    """Why: BlockSumRoundTripDriftTrigger uses Tian et al. identifiable k-step action sums
    to stay silent during nominal waypoint tracking while triggering global replanning when an
    external perturbation / dynamic obstacle deflects the state trajectory.
    """
    torch.manual_seed(29)
    dim, act_dim, block_k = 4, 2, 4
    # Nominal integrable latent dynamics: z_{t+1} = z_t + B a_t
    b_true = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, -0.5], [-0.2, 0.4]])

    trigger = BlockSumRoundTripDriftTrigger(
        latent_dim=dim,
        action_dim=act_dim,
        block_size=block_k,
        hidden_dim=32,
        threshold=0.35,
    )
    assert isinstance(trigger, DriftTrigger)

    # Train trigger quickly on nominal k-step blocks (identifiable sum_a from z_{t+k} - z_t)
    opt = torch.optim.Adam(trigger.parameters(), lr=1.0e-2)
    for _ in range(180):
        z0_b = torch.randn(128, dim)
        a_blk = torch.randn(128, block_k, act_dim) * 0.4
        z_end_b = z0_b + a_blk.sum(dim=1) @ b_true.T
        loss = trigger.loss(z0_b, z_end_b, a_blk)
        opt.zero_grad()
        loss.backward()
        opt.step()

    pinv_b = torch.linalg.pinv(b_true)
    waypoints = torch.tensor(
        [
            [0.6, 0.0, 0.3, -0.12],
            [0.6, 0.6, 0.0, 0.12],
        ]
    )
    adapter = WaypointAdapter(
        fast_actor=lambda z, z_wp: torch.clamp((z_wp - z) @ pinv_b.T, -0.35, 0.35),
        drift_trigger=trigger,
        arrival_radius=0.15,
    )
    z_curr = torch.zeros(dim)
    adapter.set_waypoints(waypoints, initial_z=z_curr)

    # Step nominally for 5 steps: zero false-alarm replans
    for _ in range(5):
        out = adapter.act(z_curr)
        assert not out.needs_global_replan, f"False drift alarm during nominal tracking: {out.drift_decision}"
        z_curr = z_curr + b_true @ out.action
        dec = adapter.observe_transition(z_curr)
        if dec is not None:
            assert not dec.should_replan

    # Inject dynamic obstacle / external shove without changing executed actions
    z_perturbed = z_curr + torch.tensor([-1.8, 1.6, -1.7, 1.0])
    dec_shock = adapter.observe_transition(z_perturbed)
    assert dec_shock is not None and dec_shock.should_replan
    out_after = adapter.act(z_perturbed)
    assert out_after.needs_global_replan


def test_eb_jepa_lejepa_wrappers_frozen_adapter_and_license_gate() -> None:
    """Why: Ecosystem plugins must work out-of-the-box with bf16, strip high-variance distractors
    on frozen checkpoints, and block silent CC-BY-NC-4.0 / GPL license contamination.
    """
    # 1. Domain 3 license opt-in check
    with pytest.raises(PermissionError, match="CC-BY-NC-4.0"):
        require_upstream_license_opt_in("external/vjepa2-vitl", "CC-BY-NC-4.0", accept_upstream_license=False)
    require_upstream_license_opt_in("external/vjepa2-vitl", "CC-BY-NC-4.0", accept_upstream_license=True)
    require_upstream_license_opt_in("facebookresearch/eb_jepa", "Apache-2.0", accept_upstream_license=False)

    # 2. EB-JEPA & LeJEPA drop-in loss wrappers
    torch.manual_seed(41)
    z_t = torch.randn(24, 32, dtype=torch.bfloat16, requires_grad=True)
    a_t = torch.randn(24, 2, dtype=torch.bfloat16)
    z_next = (z_t.detach() * 0.9 + F.pad(a_t, (0, 30)) * 0.5) if hasattr(torch, "nn") else z_t.detach()
    z_pred = z_t * 0.88

    eb_loss_fn = EBJEPAGramRegLoss(sim_coeff=0.1, idm_coeff=1.0)
    loss_eb, logs = eb_loss_fn(z_t=z_t, a_t=a_t, z_next=z_next, z_next_pred=z_pred, a_t_pred=a_t * 0.9)
    loss_eb.backward()
    assert z_t.grad is not None and torch.all(torch.isfinite(z_t.grad))
    assert "loss/gramreg" in logs and "gramreg/erank" in logs

    z_t2 = torch.randn(24, 32, dtype=torch.bfloat16, requires_grad=True)
    le_loss_fn = LeJEPAGramRegLoss(auxiliary_slicing_fn=lambda x: torch.mean(x ** 4 - 3.0) ** 2)
    loss_le = le_loss_fn(z_t2, a_t, z_next)
    loss_le.backward()
    assert z_t2.grad is not None and torch.all(torch.isfinite(z_t2.grad))

    # 3. Frozen-checkpoint NullspaceGramianAdapter under massive exogenous distractor variance
    n_samples, frozen_dim = 512, 48
    x_true = torch.randn(n_samples, 2) * 0.6
    u_ctrl = torch.randn(n_samples, 1) * 0.8
    a_true = torch.tensor([[1.0, 0.06], [4.2, 1.0]])
    b_true = torch.tensor([[0.0], [0.28]])
    x_next = x_true @ a_true.T + u_ctrl @ b_true.T

    # Embed 2D unstable state + 2D static background nuisance (z_{t+1}=z_t, B=0) + 44D moving distractors
    mix_orth, _ = torch.linalg.qr(torch.randn(frozen_dim, frozen_dim))
    static_bg = torch.randn(n_samples, 2) * 5.0
    distractor_t = torch.randn(n_samples, frozen_dim - 4) * 8.0
    distractor_next = torch.randn(n_samples, frozen_dim - 4) * 8.0
    # Attenuated unstable signal (simulating isotropic SIGReg compression by >10x)
    z_frozen_t = torch.cat([x_true * 0.08, static_bg, distractor_t], dim=-1) @ mix_orth.T
    z_frozen_next = torch.cat([x_next * 0.08, static_bg, distractor_next], dim=-1) @ mix_orth.T

    adapter = NullspaceGramianAdapter(in_dim=frozen_dim, out_dim=2, horizon=6)
    fit_stats = adapter.fit_closed_form(z_frozen_t, u_ctrl, z_frozen_next)
    assert bool(fit_stats["riccati_converged"])
    assert float(fit_stats["controllable_r2"]) > 0.90, f"Expected R2 > 0.90, got {fit_stats}"
    # Verify closed-loop stabilization gain actually stabilizes the learned 2D controllable subspace!
    acl = adapter.a_ctrl - adapter.b_ctrl @ adapter.lqr_gain
    assert float(torch.abs(torch.linalg.eigvals(acl)).max().item()) < 1.0


def test_pre_commit_working_hours_and_repo_hygiene_logic() -> None:
    """Why: Domain 4 & 8 pre-commit guard must block Mon-Fri 08:30-17:30 UK timestamps and pass off-hours."""
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("pre_commit_guard", repo_root / "scripts" / "pre_commit_guard.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Tuesday 11:30 UTC in December (GMT) -> blocked
    tue_noon = datetime(2026, 12, 15, 11, 30, tzinfo=timezone.utc)
    in_hrs, _ = mod.is_uk_working_hours(tue_noon)
    assert in_hrs is True

    # Thursday 21:20 UTC in December (GMT) -> allowed
    thu_evening = datetime(2026, 12, 17, 21, 20, tzinfo=timezone.utc)
    in_hrs_eve, _ = mod.is_uk_working_hours(thu_evening)
    assert in_hrs_eve is False

    # Repo hygiene scan on actual jepa-gramreg tree -> zero violations
    assert mod.scan_repo_hygiene(repo_root) == []
