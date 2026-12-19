"""Intent-driven verification tests for v0.7.0 `GramianCuriosityExplorer` and `gramian_curiosity_reward`."""

from __future__ import annotations

import torch

import jepa_gramreg as jg
from jepa_gramreg import GramianCuriosityExplorer, gramian_curiosity_reward


def test_version_is_at_least_070() -> None:
    assert tuple(int(x) for x in jg.__version__.split(".")) >= (0, 7, 0)


def test_gramian_curiosity_reward_assigns_zero_to_noisy_tv_nullspace() -> None:
    """Encodes Theorem 10 (`lean/CuriosityStatement.lean`):
    Full-latent / ambient prediction-error curiosity `||z_hat - z_next||_2^2` is strictly hijacked
    by an unlearnable 14D Noisy-TV distractor burst (`0` controllable progress, `14D` high noise)
    over a genuine `2D` controllable physical discovery, whereas `gramian_curiosity_reward` assigns
    exact `0` reward to `ker W_H` and strictly reverses priority onto the physical transition.
    """
    torch.manual_seed(31)
    q_orth, _ = torch.linalg.qr(torch.randn(16, 16))
    u_ctrl = q_orth[:, :2]  # 2D controllable subspace
    u_null = q_orth[:, 2:]  # 14D Noisy-TV distractor nullspace

    z_pred = torch.zeros(2, 16)
    # Row 0: Noisy-TV transition (0 controllable error, massive 14D distractor burst)
    tv_burst = (torch.randn(1, 14) * 3.5) @ u_null.T
    # Row 1: Genuine controllable physical discovery (moderate 2D controllable surprise, tiny background noise)
    phys_disc = (torch.tensor([[0.65, -0.55]]) @ u_ctrl.T) + ((torch.randn(1, 14) * 0.05) @ u_null.T)
    z_next = torch.cat([tv_burst, phys_disc], dim=0)

    ambient_curiosity = ((z_pred - z_next) ** 2).sum(dim=-1)
    assert float(ambient_curiosity[0]) > float(ambient_curiosity[1]) * 10.0, (
        "Sanity check failed: Noisy-TV burst must hijack ambient prediction-error curiosity."
    )

    gram_curiosity, rejected_null = gramian_curiosity_reward(
        z_pred, z_next, u_ctrl, return_rejected_energy=True
    )
    assert float(gram_curiosity[0]) < 1.0e-10
    assert float(gram_curiosity[1]) > 0.70
    assert float(gram_curiosity[1]) > float(gram_curiosity[0])
    assert float(rejected_null[0]) > 50.0


def test_gramian_curiosity_explorer_resists_noisy_tv_and_seeks_unvisited_states() -> None:
    """Encodes WHY `GramianCuriosityExplorer` projects BEFORE ensemble & elliptical scoring:
    Even an epistemic ensemble in ambient `R^D` suffers finite-sample variance leakage inside a
    high-entropy Noisy-TV trap (`x < 0`), whereas `GramianCuriosityExplorer` (`subspace_dim = 2`)
    rejects the 14D Noisy-TV burst and directs `select_action` toward the unvisited `+x` physical zone.
    """
    torch.manual_seed(42)
    gen = torch.Generator().manual_seed(42)
    q_orth, _ = torch.linalg.qr(torch.randn(16, 16, generator=gen))

    # Build 360 transitions covering the entire left controllable half-plane x in [-1.3, -0.1], y in [-1.3, 1.3],
    # where x < -0.3 ALSO triggers violent 14D Noisy-TV static (std = 4.0 vs 0.1)!
    n_obs = 360
    xy0 = torch.cat(
        [
            -1.3 + 1.2 * torch.rand(n_obs, 1, generator=gen),
            (torch.rand(n_obs, 1, generator=gen) * 2.0 - 1.0) * 1.3,
        ],
        dim=-1,
    )
    act = (torch.rand(n_obs, 2, generator=gen) * 2.0) - 1.0
    xy1 = xy0 + 0.45 * act
    in_tv = (xy1[:, 0:1] < -0.30).to(dtype=torch.float32)
    nuis0 = torch.randn(n_obs, 14, generator=gen) * 0.25
    nuis1 = (1.0 - in_tv) * (0.25 * torch.randn(n_obs, 14, generator=gen)) + in_tv * (
        4.0 * torch.randn(n_obs, 14, generator=gen)
    )
    z0 = torch.cat([xy0, nuis0], dim=-1) @ q_orth.T
    z1 = torch.cat([xy1, nuis1], dim=-1) @ q_orth.T

    # 1. Ambient Ensemble Explorer (subspace_dim=16, un-studentized -> fooled by finite-sample TV variance!)
    amb_exp = GramianCuriosityExplorer(
        16, 2, subspace_dim=16, num_heads=4, hidden_dim=48, novelty_weight=0.2, aleatoric_studentization=False
    )
    opt_a = torch.optim.AdamW(amb_exp.parameters(), lr=4.0e-3)
    for _ in range(90):
        ix = torch.randint(0, n_obs, (96,), generator=gen)
        amb_exp.observe_and_update(
            z0[ix], act[ix], z1[ix], optimizer=opt_a, update_subspace=False, record_visitation=False, generator=gen
        )
    amb_exp.observe_and_update(z0, act, z1, optimizer=None, update_subspace=False, record_visitation=True)

    # 2. GramianCuriosityExplorer (subspace_dim=2 -> locks onto 2D U_ctrl, ignores 14D TV static!)
    gram_exp = GramianCuriosityExplorer(16, 2, subspace_dim=2, num_heads=4, hidden_dim=48)
    gram_exp.anchor.update_from_transitions(z0, act, z1)
    opt_g = torch.optim.AdamW(gram_exp.parameters(), lr=4.0e-3)
    for _ in range(90):
        ix = torch.randint(0, n_obs, (96,), generator=gen)
        gram_exp.observe_and_update(
            z0[ix], act[ix], z1[ix], optimizer=opt_g, update_subspace=False, record_visitation=False, generator=gen
        )
    _, diag = gram_exp.observe_and_update(z0, act, z1, optimizer=None, update_subspace=False, record_visitation=True)
    assert diag.nullspace_energy_rejected > 20.0

    # Query from boundary x = -0.20: candidate 0 dives left into Noisy-TV [-1, 0], candidate 1 explores unvisited [+1, 0]
    z_query = torch.cat([torch.tensor([[-0.20, 0.0]]), torch.zeros(1, 14)], dim=-1) @ q_orth.T
    cands = torch.tensor([[[[-1.0, 0.0], [-1.0, 0.0]], [[1.0, 0.0], [1.0, 0.0]]]])  # [1, 2, 2, 2]
    amb_scores = amb_exp.score_candidate_actions(z_query, cands)[0]
    assert float(amb_scores[0]) > float(amb_scores[1]), (
        "Ambient explorer without Gramian subspace projection should be hijacked by finite-sample Noisy-TV variance."
    )

    gram_scores = gram_exp.score_candidate_actions(z_query, cands)[0]
    assert float(gram_scores[1]) > float(gram_scores[0]), (
        f"GramianCuriosityExplorer must prefer unvisited +x physics ({gram_scores[1]:.4f}) over visited Noisy-TV ({gram_scores[0]:.4f})."
    )

    chosen_u = gram_exp.select_action(z_query, num_candidates=128, plan_horizon=3, generator=gen)
    assert chosen_u.shape == (1, 2)
    assert float(chosen_u[0, 0]) > 0.40


def test_gramian_curiosity_bfloat16_and_monotonic_visitation_decay() -> None:
    """Verifies `bfloat16` safety and that repeated visits monotonically reduce elliptical novelty."""
    torch.manual_seed(7)
    exp = GramianCuriosityExplorer(12, 2, subspace_dim=3, num_heads=3, hidden_dim=32)
    z0 = torch.randn(32, 12, dtype=torch.bfloat16)
    a0 = torch.randn(32, 2, dtype=torch.bfloat16)
    z1 = z0 + 0.3 * torch.nn.functional.pad(a0, (0, 10))

    s_probe = torch.ones(1, 3)
    nov_before = float(exp.subspace_elliptical_novelty(s_probe).item())
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss, diag = exp.observe_and_update(z0, a0, z1, update_subspace=True)
        rew = exp.intrinsic_reward(z0, a0, z1)
        act = exp.select_action(z0[:4], num_candidates=16, plan_horizon=2)

    assert torch.isfinite(loss)
    assert rew.shape == (32,) and torch.isfinite(rew).all()
    assert act.shape == (4, 2) and torch.isfinite(act).all()
    assert diag.subspace_dim == 3 and diag.ambient_dim == 12

    # Record s_probe repeatedly and confirm elliptical novelty decays strictly
    exp._record_visitation(s_probe.expand(20, -1))
    nov_after = float(exp.subspace_elliptical_novelty(s_probe).item())
    assert nov_after < nov_before * 0.25
