"""Intent-driven verification tests for v0.9.0 Hugging Face `LeRobot` integration (`jepa_gramreg.lerobot`)."""

from __future__ import annotations

import torch
import torch.nn as nn

import jepa_gramreg as jg
from jepa_gramreg import (
    LeRobotActionNormalizer,
    LeRobotGramRegWorldModel,
    extract_lerobot_transition_batch,
    resolve_lerobot_image_key,
)


def test_version_is_at_least_090() -> None:
    assert tuple(int(x) for x in jg.__version__.split(".")) >= (0, 9, 0)


def test_extract_lerobot_transition_batch_drops_cross_episode_and_done_boundaries() -> None:
    """Encodes WHY `extract_lerobot_transition_batch` inspects `episode_index` and `next.done`:
    Naive `frames[:-k], frames[k:]` slicing on concatenated LeRobot Parquet chunks pairs the terminal
    frame of episode `e` with the reset frame of episode `e + 1`, corrupting IDM and Gramian fits.
    """
    # 10 sequential uint8 HWC frames across 2 episodes (ep 0: indices 0..4, ep 1: indices 5..9)
    imgs_u8 = torch.zeros((10, 16, 16, 3), dtype=torch.uint8)
    for i in range(10):
        imgs_u8[i] = i * 20
    ep_idx = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    done = torch.tensor([False, False, False, False, True, False, False, False, False, True])
    acts = torch.arange(20, dtype=torch.float32).reshape(10, 2)
    states = acts * 0.5

    batch = {
        "observation.images.wrist": imgs_u8,
        "observation.images.top": imgs_u8,
        "action": acts,
        "observation.state": states,
        "episode_index": ep_idx,
        "next.done": done,
    }
    assert resolve_lerobot_image_key(batch) == "observation.images.top"

    parsed = extract_lerobot_transition_batch(batch, step_stride=2)
    assert parsed.image_key == "observation.images.top"
    # Valid start indices for stride=2:
    # ep 0: t=0->2, t=1->3, t=2->4 (3 valid; t=3->5 crosses ep & hits done[4], t=4->6 crosses ep)
    # ep 1: t=5->7, t=6->8, t=7->9 (3 valid) -> total 6 valid, 2 dropped out of 8 pairs!
    assert parsed.img_t.shape == (6, 3, 16, 16)
    assert parsed.img_next.shape == (6, 3, 16, 16)
    assert parsed.num_dropped_boundary_steps == 2
    assert float(parsed.img_t.max().item()) <= 1.0

    # Also verify 5D delta_timestamps [B, T, C, H, W] batches pass cleanly
    win_batch = {
        "observation.image": torch.rand(4, 3, 3, 28, 28),
        "action": torch.randn(4, 3, 6),
    }
    parsed_5d = extract_lerobot_transition_batch(win_batch, step_stride=2)
    assert parsed_5d.img_t.shape == (4, 3, 28, 28)
    assert parsed_5d.action_t.shape == (4, 6)
    assert parsed_5d.num_dropped_boundary_steps == 0


def test_lerobot_action_normalizer_roundtrips_pixel_and_degree_units() -> None:
    """Encodes WHY `LeRobotActionNormalizer` persists unit statistics in `state_dict`:
    `lerobot/pusht` actions span `[12, 510]` pixels while `lerobot/aloha` spans `[-1.5, 1.5]` rad.
    """
    norm = LeRobotActionNormalizer(action_dim=2)
    pusht_actions = torch.tensor([[120.0, 410.0], [260.0, 210.0], [380.0, 90.0], [200.0, 310.0]])
    norm.fit(pusht_actions)

    a_z = norm.normalize(pusht_actions)
    assert torch.allclose(a_z.mean(dim=0), torch.zeros(2), atol=1.0e-5)
    assert torch.allclose(a_z.std(dim=0, unbiased=False), torch.ones(2), atol=1.0e-4)
    a_back = norm.denormalize(a_z)
    assert torch.allclose(a_back, pusht_actions, atol=1.0e-4)

    norm_reloaded = LeRobotActionNormalizer(action_dim=2)
    norm_reloaded.load_state_dict(norm.state_dict())
    assert torch.allclose(norm_reloaded.denormalize(a_z), pusht_actions, atol=1.0e-4)


class _ToyPatchBackbone(nn.Module):
    """Lightweight deterministic 4x4 patch token extractor for fast LeRobot integration tests."""

    def __init__(self, token_dim: int = 32) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, token_dim, kernel_size=7, stride=7)
        self.cls = nn.Parameter(torch.zeros(1, 1, token_dim))

    def forward(self, img_01: torch.Tensor) -> torch.Tensor:
        fmap = self.conv(img_01)  # [B, D, H/7, W/7]
        patches = fmap.flatten(2).transpose(1, 2)
        return torch.cat([self.cls.expand(img_01.shape[0], -1, -1), patches], dim=1)


def test_lerobot_gramreg_world_model_trains_and_plans_in_native_robot_units() -> None:
    """Verifies end-to-end `LeRobotGramRegWorldModel` on `[0..512]` PushT-scale actions with `subspace_dim=None`."""
    torch.manual_seed(43)
    backbone = _ToyPatchBackbone(token_dim=32)
    wm = LeRobotGramRegWorldModel.from_token_backbone(
        backbone,
        token_dim=32,
        latent_dim=6,
        action_dim=2,
        subspace_dim=None,
        spatial_channels=4,
        attended_value_dim=2,
        hidden_dim=48,
        step_stride=1,
    )
    opt = torch.optim.AdamW(wm.parameters(), lr=4.0e-3)

    # Synthesize 20 sequential 28x28 frames where bright spot moves proportionally to [200..400] pixel actions
    imgs = torch.zeros(20, 3, 28, 28)
    acts = torch.zeros(20, 2)
    for t in range(20):
        px = 4 + (t % 16)
        py = 5 + ((t * 2) % 16)
        imgs[t, :, py : py + 4, px : px + 4] = 1.0
        acts[t] = torch.tensor([200.0 + px * 12.0, 150.0 + py * 10.0])

    batch = {
        "observation.image": (imgs * 255.0).to(dtype=torch.uint8),
        "action": acts,
        "episode_index": torch.zeros(20, dtype=torch.long),
    }

    for _ in range(12):
        opt.zero_grad()
        out = wm.forward_lerobot_batch(batch)
        assert torch.isfinite(out.loss)
        out.loss.backward()
        opt.step()

    assert 1 <= out.inferred_controllable_rank <= 6
    wm.eval()
    pred_act = wm.predict_goal_action(imgs[:2], imgs[1:3])
    cem_act = wm.plan_action_cem(imgs[:2], imgs[1:3], horizon=1, num_samples=32, num_elites=8, num_iters=2)
    branches = wm.sample_future_branches(imgs[:2], acts[:2], num_branches=4, num_steps=4)

    # Returned actions must be denormalized in [100..500] native PushT units, not ~0 z-scores!
    assert pred_act.shape == (2, 2) and float(pred_act.mean().item()) > 80.0
    assert cem_act.shape == (2, 2) and float(cem_act.mean().item()) > 80.0
    assert branches.shape == (2, 4, 6) and torch.isfinite(branches).all()


def test_high_dof_min_var_per_ctrl_dim_prevents_bimanual_variance_starvation() -> None:
    """Encodes WHY `min_var_per_ctrl_dim` is essential for 14-DoF bimanual (`ALOHA`) world models:
    Without per-DoF trace scaling, small-init embeddings (`trace < 1`) clamp at total `s_trace = 1.0`,
    dividing variance across 14 controllable joints (`~0.07` per joint) while quenching nullspace.
    `min_var_per_ctrl_dim=0.85` lifts controllable modes to `O(1)` variance while still quenching null dims.
    """
    torch.manual_seed(91)
    n, d_amb, m_act = 128, 20, 14
    a_t = torch.randn(n, m_act)
    z0 = (0.12 * torch.randn(n, d_amb)).requires_grad_(True)
    # First 14 dims respond directly to 14-DoF bimanual actions; last 6 dims are pure uncontrollable drift
    z_next = torch.cat([0.5 * z0[:, :14].detach() + 0.35 * a_t, 0.12 * torch.randn(n, 6)], dim=-1)

    reg = jg.SupplyCoupledBalancedGramReg(horizon=3, nullspace_weight=0.8, supply_weight=0.0, min_var_per_ctrl_dim=0.85)
    opt = torch.optim.Adam([z0], lr=0.08)
    for _ in range(35):
        opt.zero_grad()
        z_next_cur = torch.cat([0.5 * z0[:, :14] + 0.35 * a_t, z0[:, 14:].detach()], dim=-1)
        loss = reg(z0, a_t, z_next_cur)
        loss.backward()
        opt.step()

    ctrl_vars = z0.detach()[:, :14].var(dim=0)
    null_vars = z0.detach()[:, 14:].var(dim=0)
    assert float(ctrl_vars.mean().item()) > 0.45
    assert float(null_vars.mean().item()) < 0.05

