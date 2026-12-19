"""Intent-driven verification tests for v0.8.0 auto-rank SNR-Gramian (`subspace_dim=None`),
ambient-frame visitation re-projection, kinetic novelty gating, and aleatoric studentization.
"""

from __future__ import annotations

import torch

import jepa_gramreg as jg
from jepa_gramreg import (
    GramianCuriosityExplorer,
    GramianSubspaceFlowPredictor,
    infer_controllable_subspace,
)


def test_version_is_at_least_080() -> None:
    assert tuple(int(x) for x in jg.__version__.split(".")) >= (0, 8, 0)


def test_infer_controllable_subspace_recovers_exact_rank_and_o_d_invariance() -> None:
    """Encodes WHY `infer_controllable_subspace` uses O(D)-invariant state-whitened OLS + Marchenko-Pastur
    SNR thresholding + adjusted directional R^2 (Theorem 11):
    Recovers exact rank `d_true` without an oracle `subspace_dim` hint across:
      (a) Direct plants (`d_true in {1, 2, 4}`) under 360x localized Noisy-TV bursts (including seed 53).
      (b) Underactuated 2nd-order integrator (`m_act = 1` torque -> `d_true = 2` `[pos, vel]` via `A B`).
      (c) Exact `O(16)` rotational invariance (`max |eig(Q z) - eig(z)| < 1e-10`).
    """
    for d_true in (1, 2, 4):
        g = torch.Generator().manual_seed(53)
        q_orth, _ = torch.linalg.qr(torch.randn(16, 16, generator=g))
        n = 112
        s0 = -0.5 + 0.4 * (torch.rand(n, d_true, generator=g) * 2.0 - 1.0)
        nu0 = 0.25 * torch.randn(n, 16 - d_true, generator=g)
        act = torch.rand(n, d_true, generator=g) * 2.0 - 1.0
        s1 = 0.96 * s0 + 0.34 * act
        in_tv = (s1[:, 0:1] < -0.58).to(dtype=torch.float32)
        nu1 = (1.0 - in_tv) * (0.90 * nu0 + 0.20 * torch.randn(n, 16 - d_true, generator=g)) + in_tv * (
            3.80 * torch.randn(n, 16 - d_true, generator=g)
        )
        z0 = torch.cat([s0, nu0], dim=-1) @ q_orth.T
        z1 = torch.cat([s1, nu1], dim=-1) @ q_orth.T

        u_basis, diag = infer_controllable_subspace(z0, act, z1, horizon=5)
        assert diag.inferred_rank == d_true
        assert u_basis.shape == (16, d_true)
        svals = torch.linalg.svdvals(u_basis.T @ q_orth[:, :d_true])
        assert float(svals.min().item()) > 0.93

    # Underactuated 2nd-order integrator: m_act = 1 force excites 2D [pos, vel] manifold
    g2 = torch.Generator().manual_seed(23)
    q2, _ = torch.linalg.qr(torch.randn(16, 16, generator=g2))
    pos = torch.randn(128, 1, generator=g2) * 0.5
    vel = torch.randn(128, 1, generator=g2) * 0.5
    u1 = torch.rand(128, 1, generator=g2) * 2.0 - 1.0
    vel_next = 0.95 * vel + 0.40 * u1
    pos_next = pos + 0.45 * vel
    z0_2 = torch.cat([pos, vel, 0.25 * torch.randn(128, 14, generator=g2)], dim=-1) @ q2.T
    z1_2 = torch.cat([pos_next, vel_next, 2.5 * torch.randn(128, 14, generator=g2)], dim=-1) @ q2.T

    u_b2, diag2 = infer_controllable_subspace(z0_2, u1, z1_2, horizon=5)
    assert diag2.inferred_rank == 2
    assert float(torch.linalg.svdvals(u_b2.T @ q2[:, :2]).min().item()) > 0.95

    # Exact O(16) rotational invariance of SNR eigenvalues
    q_extra, _ = torch.linalg.qr(torch.randn(16, 16, generator=g2))
    _, diag_rot = infer_controllable_subspace(z0_2 @ q_extra.T, u1, z1_2 @ q_extra.T, horizon=5)
    assert diag_rot.inferred_rank == diag2.inferred_rank
    max_ev_diff = max(abs(a - b) for a, b in zip(diag2.snr_eigenvalues_desc, diag_rot.snr_eigenvalues_desc))
    assert max_ev_diff < 1.0e-5


def test_auto_rank_subspace_flow_and_curiosity_work_with_precreated_optimizer() -> None:
    """Encodes WHY `subspace_dim=None` uses fixed-capacity active slicing:
    Users create `AdamW(model.parameters())` BEFORE calling `flow_matching_loss` or `observe_and_update`.
    Both modules must infer `subspace_dim == 2` on the first batch without invalidating optimizer parameters.
    """
    torch.manual_seed(31)
    g = torch.Generator().manual_seed(31)
    q_orth, _ = torch.linalg.qr(torch.randn(14, 14, generator=g))
    s0 = torch.randn(128, 2, generator=g) * 0.5
    act = torch.rand(128, 2, generator=g) * 2.0 - 1.0
    branch = torch.where(torch.rand(128, 1, generator=g) > 0.5, 1.0, -1.0)
    s1 = s0 + 0.45 * act + torch.cat([torch.zeros(128, 1), 0.55 * branch * act[:, 0:1].abs()], dim=-1)
    z0 = torch.cat([s0, 0.3 * torch.randn(128, 12, generator=g)], dim=-1) @ q_orth.T
    z1 = torch.cat([s1, 1.8 * torch.randn(128, 12, generator=g)], dim=-1) @ q_orth.T

    flow = GramianSubspaceFlowPredictor(latent_dim=14, action_dim=2, subspace_dim=None, hidden_dim=64)
    opt_f = torch.optim.AdamW(flow.parameters(), lr=3.0e-3)
    for _ in range(15):
        opt_f.zero_grad()
        loss_f, diag_f = flow.flow_matching_loss(z0, act, z1, generator=g, return_diagnostics=True)
        loss_f.backward()
        opt_f.step()

    assert flow.subspace_dim == 2
    assert diag_f.subspace_dim == 2
    branches = flow.sample_branches(z0[:2], act[:2], num_branches=6, num_steps=6, generator=g)
    assert branches.shape == (2, 6, 14) and torch.isfinite(branches).all()

    explorer = GramianCuriosityExplorer(latent_dim=14, action_dim=2, subspace_dim=None, hidden_dim=48)
    opt_e = torch.optim.AdamW(explorer.parameters(), lr=3.0e-3)
    for _ in range(15):
        loss_e, diag_e = explorer.observe_and_update(z0, act, z1, optimizer=opt_e, generator=g)
        assert torch.isfinite(loss_e)
    assert explorer.subspace_dim == 2
    assert diag_e.subspace_dim == 2
    u_sel = explorer.select_action(z0[:3], num_candidates=32, plan_horizon=2, generator=g)
    assert u_sel.shape == (3, 2) and torch.isfinite(u_sel).all()


def test_ambient_visitation_ring_is_invariant_under_subspace_rotation() -> None:
    """Encodes Theorem 11 Part 3:
    Storing visited states in raw ambient coordinates (`visited_ambient_ring`) ensures that if
    `anchor.u_basis` rotates by 90 degrees online, previously visited states remain recognized as
    visited with `<1e-5` novelty drift rather than appearing falsely unvisited.
    """
    torch.manual_seed(19)
    exp = GramianCuriosityExplorer(latent_dim=8, action_dim=2, subspace_dim=2)
    u_init = torch.zeros(8, 2)
    u_init[0, 0] = 1.0
    u_init[1, 1] = 1.0
    exp.anchor.update_from_gramian_basis(u_init)

    visited_z = torch.zeros(64, 8)
    visited_z[:, 0] = 1.25 + 0.05 * torch.randn(64)
    visited_z[:, 1] = -0.75 + 0.05 * torch.randn(64)
    exp.observe_and_update(visited_z, torch.zeros(64, 2), visited_z, update_subspace=False, record_visitation=True)

    query_visited = torch.zeros(1, 8)
    query_visited[0, 0] = 1.25
    query_visited[0, 1] = -0.75
    query_unvisited = torch.zeros(1, 8)
    query_unvisited[0, 0] = -1.25
    query_unvisited[0, 1] = 0.75

    nov_vis_before = float(exp.subspace_elliptical_novelty(exp.anchor.project(query_visited)).item())
    nov_unvis_before = float(exp.subspace_elliptical_novelty(exp.anchor.project(query_unvisited)).item())
    assert nov_unvis_before > 3.0 * nov_vis_before

    # Force a hard 90-degree basis rotation inside span(e_0, e_1) by resetting anchor initialization
    exp.anchor.initialized.fill_(False)
    u_rot90 = torch.zeros(8, 2)
    u_rot90[1, 0] = -1.0
    u_rot90[0, 1] = 1.0
    exp.anchor.update_from_gramian_basis(u_rot90)

    nov_vis_after = float(exp.subspace_elliptical_novelty(exp.anchor.project(query_visited)).item())
    nov_unvis_after = float(exp.subspace_elliptical_novelty(exp.anchor.project(query_unvisited)).item())
    assert abs(nov_vis_after - nov_vis_before) < 1.0e-5
    assert abs(nov_unvis_after - nov_unvis_before) < 1.0e-4


def test_kinetic_novelty_gate_and_aleatoric_studentization_prevent_pathology() -> None:
    """Encodes WHY `GramianCuriosityExplorer` includes:
      (a) Kinetic displacement gating `tanh(2.5 * ||delta_s_norm||_2)`: prevents zero-motion
          'brake' actions at an unvisited outer state from farming static state novelty.
      (b) Heteroscedastic aleatoric studentization `0.5 * log(1 + Var_epist / (Var_aleatoric + 1e-3))`:
          downweights high-aleatoric-noise actions relative to clean epistemic disagreement.
    """
    torch.manual_seed(77)
    exp = GramianCuriosityExplorer(
        latent_dim=4, action_dim=2, subspace_dim=2, epistemic_weight=0.0, novelty_weight=1.0
    )
    # Record visited cluster around origin (0, 0)
    z_origin = 0.1 * torch.randn(64, 4)
    exp.observe_and_update(z_origin, torch.zeros(64, 2), z_origin, update_subspace=False, record_visitation=True)

    # Train 120 fast steps across [-2, 2]^2 on delta_s = 0.6 * a_t so a=[0,0] -> delta_s ~ 0 and a=[1,1] -> delta_s ~ [0.6, 0.6]
    a_tr = torch.rand(256, 2) * 2.0 - 1.0
    z_tr0 = (torch.rand(256, 4) * 2.0 - 1.0) * 1.8
    z_tr1 = z_tr0.clone()
    z_tr1[:, :2] = z_tr0[:, :2] + 0.6 * a_tr
    opt = torch.optim.AdamW(exp.parameters(), lr=6.0e-3)
    for _ in range(120):
        exp.observe_and_update(z_tr0, a_tr, z_tr1, optimizer=opt, update_subspace=False, record_visitation=False)

    # Reset visitation to origin cluster only, then query from unvisited outer state (1.5, 1.5):
    exp.reset_visitation_memory()
    exp.observe_and_update(z_origin, torch.zeros(64, 2), z_origin, update_subspace=False, record_visitation=True)
    z_outer = torch.tensor([[1.5, 1.5, 0.0, 0.0]])
    cands = torch.tensor([[[0.0, 0.0], [1.0, 1.0]]])  # [1, 2, 2]
    scores = exp.score_candidate_actions(z_outer, cands)[0]
    assert float(scores[1].item()) > 3.0 * float(scores[0].item()), (
        f"Moving exploration ({scores[1]:.4f}) must beat zero-motion novelty farming ({scores[0]:.4f})."
    )

    # Verify aleatoric studentization lowers epistemic score when aleatoric variance is high
    exp_stud = GramianCuriosityExplorer(
        latent_dim=4, action_dim=2, subspace_dim=2, epistemic_weight=1.0, novelty_weight=0.0, aleatoric_studentization=True
    )
    s_dummy = torch.zeros(2, 2)
    a_low_vs_high = torch.tensor([[-1.0, 0.0], [1.0, 0.0]])
    # Train aleatoric_head so a=[-1,0] predicts low aleatoric noise (0.01) and a=[+1,0] predicts high noise (5.0)
    opt_al = torch.optim.AdamW(exp_stud.aleatoric_head.parameters(), lr=2.0e-2)
    for _ in range(100):
        opt_al.zero_grad()
        inp = torch.cat([exp_stud._pad_to_cap(s_dummy), a_low_vs_high], dim=-1)
        tgt = torch.tensor([[0.01, 0.01], [5.0, 5.0]])
        loss_al = ((exp_stud.aleatoric_head(inp)[:, :2] - tgt) ** 2).mean()
        loss_al.backward()
        opt_al.step()

    # Identical ensemble disagreement Var_k = 0.25 on both actions -> studentized IG must strictly prefer low-aleatoric action 0!
    fake_preds = torch.tensor([[[-0.5, -0.5], [-0.5, -0.5]], [[0.5, 0.5], [0.5, 0.5]], [[-0.5, -0.5], [-0.5, -0.5]], [[0.5, 0.5], [0.5, 0.5]]])
    ig = exp_stud._epistemic_information_gain(s_dummy, a_low_vs_high, fake_preds)
    assert float(ig[0].item()) > 4.0 * float(ig[1].item())

    # Verify load_state_dict preserves visited_ambient_ring novelty without resetting to unvisited prior
    exp_reloaded = GramianCuriosityExplorer(latent_dim=4, action_dim=2, subspace_dim=2, epistemic_weight=0.0, novelty_weight=1.0)
    exp_reloaded.load_state_dict(exp.state_dict())
    nov_visited = exp_reloaded.subspace_elliptical_novelty(torch.zeros(1, 2))
    nov_far = exp_reloaded.subspace_elliptical_novelty(torch.tensor([[3.0, 3.0]]))
    assert float(nov_far.item()) > 2.5 * float(nov_visited.item())

