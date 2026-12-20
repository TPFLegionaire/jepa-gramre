"""First-class Hugging Face `LeRobot` (`v2.0` / `v3.0`) integration for `jepa-gramreg` (`v0.9.0` to `v1.1.0`).

Provides drop-in transition extraction, episode-boundary guards, unit-invariant action normalization,
Controllability-Gramian (`SupplyCoupledBalancedGramReg`), Kalman minimal-realization (`KalmanMinimalGramReg`),
and Contact-Transitive (`ContactTransitiveGramReg`) representation shaping, automatic Marchenko-Pastur
subspace rank discovery (`subspace_dim=None`), multimodal contact-branch forecasting
(`GramianSubspaceFlowPredictor`), and sub-millisecond / CEM visual goal-conditioned action inference
on standard `LeRobotDataset` dictionary batches (`observation.image`, `observation.images.*`, `action`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from jepa_gramreg.atlas import GatedResidualPredictor
from jepa_gramreg.gramreg import (
    ContactTransitiveGramReg,
    KalmanMinimalGramReg,
    SupplyCoupledBalancedGramReg,
)
from jepa_gramreg.integrations import DINOv2ControlAdapter, PretrainedViTGramRegAdapter
from jepa_gramreg.subspace_flow import (
    GramianSubspaceFlowPredictor,
    align_subspace_procrustes,
    infer_contact_transitive_subspace,
    infer_controllable_subspace,
    infer_kalman_task_subspace,
)


@dataclass(frozen=True)
class LeRobotTransitionBatch:
    """Validated `(t, t + stride)` transition batch parsed at the `LeRobotDataset` boundary."""

    img_t: Tensor
    action_t: Tensor
    img_next: Tensor
    state_t: Tensor | None
    state_next: Tensor | None
    num_dropped_boundary_steps: int
    image_key: str


@dataclass(frozen=True)
class LeRobotWorldModelOutput:
    """Structured training loss and diagnostics returned by `LeRobotGramRegWorldModel`."""

    loss: Tensor
    loss_pred: float
    loss_gramreg: float
    loss_idm: float
    loss_flow: float
    inferred_controllable_rank: int
    effective_rank: float
    controllable_rank_gramreg: int
    observable_object_rank: int = 0
    minimal_task_rank: int = 0
    contact_transitive_rank: int = 0
    holonomic_shadow_pruned_rank: int = 0


def _normalize_image_tensor_01(img: Tensor) -> Tensor:
    """Convert `[..., C, H, W]` or `[..., H, W, C]` (`uint8` or `float`) into `[..., 3, H, W]` float32 `[0, 1]`."""
    x = img
    if x.ndim < 3:
        raise ValueError(f"Expected image tensor with >= 3 dims, got {tuple(x.shape)}.")
    if x.shape[-1] in (1, 3, 4) and x.shape[-3] not in (1, 3, 4):
        perm = list(range(x.ndim - 3)) + [x.ndim - 1, x.ndim - 3, x.ndim - 2]
        x = x.permute(*perm)
    if x.shape[-3] == 1:
        x = x.expand(*x.shape[:-3], 3, x.shape[-2], x.shape[-1])
    elif x.shape[-3] == 4:
        x = x[..., :3, :, :]
    elif x.shape[-3] != 3:
        raise ValueError(f"Expected 1, 3, or 4 image channels, got shape {tuple(x.shape)}.")

    if x.dtype == torch.uint8:
        return x.to(dtype=torch.float32) / 255.0
    xf = x.to(dtype=torch.float32)
    if float(xf.detach().amax().item()) > 2.0:
        xf = xf / 255.0
    return torch.clamp(xf, 0.0, 1.0)


def resolve_lerobot_image_key(batch: Mapping[str, Any], image_key: str | None = None) -> str:
    """Auto-detect the primary RGB camera key in a `LeRobotDataset` dictionary (`v2` or `v3`)."""
    if image_key is not None:
        if image_key not in batch:
            raise KeyError(f"Requested image_key={image_key!r} not found in LeRobot batch keys {list(batch.keys())}.")
        return image_key
    if "observation.image" in batch:
        return "observation.image"
    cam_keys = sorted(k for k in batch.keys() if k.startswith("observation.images."))
    if cam_keys:
        if "observation.images.top" in cam_keys:
            return "observation.images.top"
        return cam_keys[0]
    raise KeyError(
        f"No LeRobot camera key ('observation.image' or 'observation.images.*') found in {list(batch.keys())}."
    )


def extract_lerobot_transition_batch(
    batch: Mapping[str, Any],
    *,
    image_key: str | None = None,
    action_key: str = "action",
    state_key: str = "observation.state",
    step_stride: int = 1,
) -> LeRobotTransitionBatch:
    """Parse a `LeRobotDataset` batch (`delta_timestamps` 5D window or contiguous 4D frames) safely.

    Prevents silent cross-episode transition corruption by checking `episode_index` equality and
    `~next.done` across `(t, t + step_stride)`.
    """
    if step_stride < 1:
        raise ValueError(f"step_stride={step_stride} must be >= 1.")
    cam_key = resolve_lerobot_image_key(batch, image_key=image_key)
    if action_key not in batch:
        raise KeyError(f"Required action_key={action_key!r} missing from LeRobot batch {list(batch.keys())}.")

    raw_img = torch.as_tensor(batch[cam_key])
    raw_act = torch.as_tensor(batch[action_key]).to(dtype=torch.float32)
    raw_st = torch.as_tensor(batch[state_key]).to(dtype=torch.float32) if state_key in batch else None

    img_01 = _normalize_image_tensor_01(raw_img)

    # Case 1: `delta_timestamps` temporal window batch [B, T >= 2, 3, H, W]
    if img_01.ndim == 5:
        if img_01.shape[1] < 2:
            raise ValueError(f"5D temporal LeRobot image batch requires T >= 2, got T={img_01.shape[1]}.")
        t_next = min(step_stride, img_01.shape[1] - 1)
        img_t = img_01[:, 0]
        img_next = img_01[:, t_next]
        act_t = raw_act[:, 0] if raw_act.ndim == 3 else raw_act
        st_t = (raw_st[:, 0] if raw_st.ndim == 3 else raw_st) if raw_st is not None else None
        st_next = (raw_st[:, t_next] if (raw_st is not None and raw_st.ndim == 3) else None)
        return LeRobotTransitionBatch(
            img_t=img_t,
            action_t=act_t,
            img_next=img_next,
            state_t=st_t,
            state_next=st_next,
            num_dropped_boundary_steps=0,
            image_key=cam_key,
        )

    # Case 2: Sequential 4D frames [N, 3, H, W] from episode shards
    if img_01.ndim != 4:
        raise ValueError(f"Expected 4D [N, C, H, W] or 5D [B, T, C, H, W] images, got {tuple(img_01.shape)}.")
    n_tot = img_01.shape[0]
    if n_tot <= step_stride:
        raise ValueError(f"Sequential batch length N={n_tot} must exceed step_stride={step_stride}.")

    n_pairs = n_tot - step_stride
    valid = torch.ones(n_pairs, dtype=torch.bool, device=img_01.device)

    if "episode_index" in batch:
        ep = torch.as_tensor(batch["episode_index"], device=img_01.device).reshape(-1)
        valid = valid & (ep[:-step_stride] == ep[step_stride:])

    if "next.done" in batch:
        done = torch.as_tensor(batch["next.done"], device=img_01.device, dtype=torch.bool).reshape(-1)
        # Ensure no intermediate step in [t, t + step_stride - 1] terminated the episode
        for offset in range(step_stride):
            valid = valid & (~done[offset : offset + n_pairs])

    dropped = int((~valid).sum().item())
    if int(valid.sum().item()) == 0:
        raise ValueError("All transitions in sequential LeRobot batch crossed an episode boundary.")

    act_flat = raw_act[:, 0] if raw_act.ndim == 3 else raw_act
    img_t = img_01[:-step_stride][valid]
    img_next = img_01[step_stride:][valid]
    act_t = act_flat.to(device=img_01.device)[:-step_stride][valid]
    st_t = raw_st.to(device=img_01.device)[:-step_stride][valid] if raw_st is not None else None
    st_next = raw_st.to(device=img_01.device)[step_stride:][valid] if raw_st is not None else None

    return LeRobotTransitionBatch(
        img_t=img_t,
        action_t=act_t,
        img_next=img_next,
        state_t=st_t,
        state_next=st_next,
        num_dropped_boundary_steps=dropped,
        image_key=cam_key,
    )


class LeRobotActionNormalizer(nn.Module):
    """Persisted unit-invariant normalizer for heterogeneous `LeRobot` action spaces.

    `LeRobot` datasets span pixel coordinates (`[0, 512]` in `lerobot/pusht`), joint radians
    (`[-1.5, 1.5]` in `lerobot/aloha_*`), and joint degrees (`[-100, 100]` in `lerobot/svla_so100_*`).
    Standardizing actions in persisted `state_dict` buffers stabilizes Gramian, IDM, and CEM scaling
    while returning denormalized physical robot commands at deployment.
    """

    def __init__(self, action_dim: int, eps: float = 1.0e-3) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.eps = float(eps)
        self.register_buffer("mean", torch.zeros(1, self.action_dim, dtype=torch.float32))
        self.register_buffer("std", torch.ones(1, self.action_dim, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit(self, actions: Tensor) -> None:
        a = actions.reshape(-1, self.action_dim).detach().to(dtype=torch.float32)
        self.mean.copy_(a.mean(dim=0, keepdim=True).to(device=self.mean.device))
        self.std.copy_(torch.clamp(a.std(dim=0, unbiased=False, keepdim=True), min=self.eps).to(device=self.std.device))
        self.initialized.fill_(True)

    @torch.no_grad()
    def maybe_update(self, actions: Tensor, momentum: float = 0.05) -> None:
        if not bool(self.initialized.item()):
            self.fit(actions)
        elif momentum > 0.0:
            a = actions.reshape(-1, self.action_dim).detach().to(dtype=torch.float32, device=self.mean.device)
            b_mu = a.mean(dim=0, keepdim=True)
            b_sd = torch.clamp(a.std(dim=0, unbiased=False, keepdim=True), min=self.eps)
            self.mean.lerp_(b_mu, momentum)
            self.std.lerp_(b_sd, momentum)

    def normalize(self, actions: Tensor) -> Tensor:
        mu = self.mean.to(device=actions.device, dtype=torch.float32)
        sd = torch.clamp(self.std.to(device=actions.device, dtype=torch.float32), min=self.eps)
        return (actions.to(dtype=torch.float32) - mu) / sd

    def denormalize(self, actions_norm: Tensor) -> Tensor:
        mu = self.mean.to(device=actions_norm.device, dtype=torch.float32)
        sd = torch.clamp(self.std.to(device=actions_norm.device, dtype=torch.float32), min=self.eps)
        return actions_norm.to(dtype=torch.float32) * sd + mu


class LeRobotGramRegWorldModel(nn.Module):
    """Turnkey `jepa-gramreg` action-conditioned world model for Hugging Face `LeRobot` pipelines.

    Combines:
      1. Visual encoder (`DINOv2ControlAdapter`, `PretrainedViTGramRegAdapter` + token callable,
         or custom `(img_01) -> (z_t, h_pre)` encoder).
      2. `SupplyCoupledBalancedGramReg` (`ker W_H` distractor quenching + BN-free log-det supply).
      3. `GatedResidualPredictor` + state-conditioned MLP inverse-dynamics policy (`idm_head`) for
         `<0.5 ms` visual goal-to-action decoding and CEM shooting.
      4. Optional `GramianSubspaceFlowPredictor(..., subspace_dim=None)` for auto-rank multimodal
         contact-bifurcation rollouts.
    """

    def __init__(
        self,
        encoder: DINOv2ControlAdapter | Callable[[Tensor], tuple[Tensor, Tensor]],
        *,
        latent_dim: int,
        action_dim: int,
        subspace_dim: int | None = None,
        hidden_dim: int = 128,
        horizon: int = 4,
        nullspace_weight: float = 0.65,
        ctrl_threshold_rel: float = 1.0e-4,
        supply_weight: float = 0.35,
        min_var_per_ctrl_dim: float = 0.85,
        pred_coeff: float = 1.0,
        idm_coeff: float = 2.5,
        gramreg_coeff: float = 1.2,
        flow_coeff: float = 0.5,
        obs_coeff: float = 0.15,
        enable_subspace_flow: bool = True,
        use_kalman_minimum_realization: bool = True,
        use_contact_transitive: bool = False,
        obs_mp_safety: float = 1.30,
        ctc_window_size: int = 384,
        step_stride: int = 1,
        image_key: str | None = None,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.pred_coeff = float(pred_coeff)
        self.idm_coeff = float(idm_coeff)
        self.gramreg_coeff = float(gramreg_coeff)
        self.flow_coeff = float(flow_coeff)
        self.obs_coeff = float(obs_coeff)
        self.enable_subspace_flow = bool(enable_subspace_flow)
        self.use_kalman_minimum_realization = bool(use_kalman_minimum_realization)
        self.use_contact_transitive = bool(use_contact_transitive)
        self.obs_mp_safety = float(obs_mp_safety)
        self.ctc_window_size = int(ctc_window_size)
        self.step_stride = int(step_stride)
        self.image_key = image_key
        self._last_ctc_rank = 0
        self._last_holo_pruned = 0

        if isinstance(encoder, nn.Module):
            self.encoder_module: nn.Module | None = encoder
            self._encoder_fn: Callable[[Tensor], tuple[Tensor, Tensor]] | None = None
        else:
            self.encoder_module = None
            self._encoder_fn = encoder

        self.action_normalizer = LeRobotActionNormalizer(self.action_dim)
        self.predictor = GatedResidualPredictor(self.latent_dim, self.action_dim, hidden_dim=hidden_dim)
        self.idm_head = nn.Sequential(
            nn.Linear(2 * self.latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.action_dim),
        )
        # Linear causal action-observability head `E[a_t | z_t]`: registered only when Kalman/CTC duality and
        # `obs_coeff > 0` are active so DDP (`find_unused_parameters=False`) never sees unused parameters.
        self.obs_action_head: nn.Linear | None = (
            nn.Linear(self.latent_dim, self.action_dim)
            if ((self.use_kalman_minimum_realization or self.use_contact_transitive) and self.obs_coeff > 0.0)
            else None
        )
        if self.use_contact_transitive:
            self.gramreg: ContactTransitiveGramReg | KalmanMinimalGramReg | SupplyCoupledBalancedGramReg = (
                ContactTransitiveGramReg(
                    horizon=horizon,
                    nullspace_weight=nullspace_weight,
                    ctrl_threshold_rel=ctrl_threshold_rel,
                    obs_mp_safety=obs_mp_safety,
                    supply_weight=supply_weight,
                    min_var_per_ctrl_dim=min_var_per_ctrl_dim,
                    window_size=self.ctc_window_size,
                )
            )
        elif self.use_kalman_minimum_realization:
            self.gramreg = KalmanMinimalGramReg(
                horizon=horizon,
                nullspace_weight=nullspace_weight,
                ctrl_threshold_rel=ctrl_threshold_rel,
                obs_mp_safety=obs_mp_safety,
                supply_weight=supply_weight,
                min_var_per_ctrl_dim=min_var_per_ctrl_dim,
            )
        else:
            self.gramreg = SupplyCoupledBalancedGramReg(
                horizon=horizon,
                nullspace_weight=nullspace_weight,
                ctrl_threshold_rel=ctrl_threshold_rel,
                supply_weight=supply_weight,
                min_var_per_ctrl_dim=min_var_per_ctrl_dim,
            )
        self.register_buffer("ctrl_basis_full", torch.eye(self.latent_dim, dtype=torch.float32))
        self.register_buffer("active_ctrl_dim", torch.tensor(self.latent_dim, dtype=torch.long))
        self.register_buffer("task_basis_full", torch.eye(self.latent_dim, dtype=torch.float32))
        self.register_buffer("active_task_dim", torch.tensor(self.latent_dim, dtype=torch.long))
        self.register_buffer("task_basis_initialized", torch.tensor(False, dtype=torch.bool))
        self.subspace_flow: GramianSubspaceFlowPredictor | None = (
            GramianSubspaceFlowPredictor(
                latent_dim=self.latent_dim,
                action_dim=self.action_dim,
                subspace_dim=subspace_dim,
                hidden_dim=hidden_dim,
                horizon=horizon,
            )
            if self.enable_subspace_flow
            else None
        )

    @classmethod
    def from_token_backbone(
        cls,
        token_backbone: nn.Module,
        *,
        token_dim: int,
        latent_dim: int,
        action_dim: int,
        num_prefix_tokens: int = 1,
        spatial_channels: int = 8,
        attended_value_dim: int = 6,
        subspace_dim: int | None = None,
        enable_subspace_flow: bool = True,
        **kwargs: Any,
    ) -> "LeRobotGramRegWorldModel":
        """Build a `LeRobotGramRegWorldModel` on top of any frozen or trainable ViT token extractor."""

        class _TokenWrappedEncoder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = token_backbone
                self.adapter = PretrainedViTGramRegAdapter(
                    token_dim=token_dim,
                    latent_dim=latent_dim,
                    spatial_channels=spatial_channels,
                    attended_value_dim=attended_value_dim,
                    num_prefix_tokens=num_prefix_tokens,
                )

            def forward(self, img_01: Tensor) -> tuple[Tensor, Tensor]:
                toks = self.backbone(img_01)
                h_pre = self.adapter.encode_pre_projector(toks)
                z = self.adapter.projector(h_pre)
                return z, h_pre

        return cls(
            _TokenWrappedEncoder(),
            latent_dim=latent_dim,
            action_dim=action_dim,
            subspace_dim=subspace_dim,
            enable_subspace_flow=enable_subspace_flow,
            **kwargs,
        )

    def encode_with_pre_projector(self, img_01: Tensor) -> tuple[Tensor, Tensor]:
        """Encode `[B, 3, H, W]` `[0, 1]` images into `(z_t [B, D], h_pre [B, H_p])`."""
        x = _normalize_image_tensor_01(img_01)
        if isinstance(self.encoder_module, DINOv2ControlAdapter):
            toks = self.encoder_module.extract_tokens(x)
            h_pre = self.encoder_module.adapter.encode_pre_projector(toks)
            z = self.encoder_module.adapter.projector(h_pre)
            return z, h_pre
        if self.encoder_module is not None:
            out = self.encoder_module(x)
            if isinstance(out, tuple) and len(out) == 2:
                return out[0], out[1]
            return out, out
        assert self._encoder_fn is not None
        return self._encoder_fn(x)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Backfill `v1.0+` basis buffers and optional `obs_action_head` when loading `v0.9.0` checkpoints."""
        defaults: dict[str, Tensor] = {
            "ctrl_basis_full": self.ctrl_basis_full,
            "active_ctrl_dim": self.active_ctrl_dim,
            "task_basis_full": self.task_basis_full,
            "active_task_dim": self.active_task_dim,
            "task_basis_initialized": self.task_basis_initialized,
        }
        if self.obs_action_head is not None:
            defaults["obs_action_head.weight"] = self.obs_action_head.weight.detach()
            defaults["obs_action_head.bias"] = self.obs_action_head.bias.detach()
        for k_rel, val in defaults.items():
            full_k = prefix + k_rel
            if full_k not in state_dict:
                state_dict[full_k] = val.clone()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    @property
    def ctrl_basis(self) -> Tensor:
        """Directly motor-actuated orthonormal subspace `U_ctrl [D, d_ctrl]`."""
        d_c = int(self.active_ctrl_dim.item())
        return self.ctrl_basis_full[:, :d_c]

    @property
    def task_basis(self) -> Tensor:
        """Active orthonormal task subspace `U_task [D, d_task]` (`U_ctrl U U_obs` in `v1.0.0+`)."""
        d_cur = int(self.active_task_dim.item())
        return self.task_basis_full[:, :d_cur]

    @torch.no_grad()
    def refresh_task_basis(
        self,
        z_t: Tensor,
        action_norm: Tensor,
        z_next: Tensor,
        *,
        precomputed_ctc: tuple[Tensor, Tensor, Any] | None = None,
    ) -> int:
        """Estimate and Procrustes-update `U_ctrl` and `U_task` using Lyapunov dead-zone whitening."""
        if self.use_contact_transitive:
            if precomputed_ctc is not None:
                u_new, u_ctrl_new, ctc_diag = precomputed_ctc
            else:
                if isinstance(self.gramreg, ContactTransitiveGramReg):
                    z_r0, a_r0, z_r1 = self.gramreg.get_window_transitions(z_t, action_norm, z_next)
                else:
                    z_r0, a_r0, z_r1 = z_t, action_norm, z_next
                if z_r0.shape[0] < max(16, self.action_dim + 4):
                    return int(self.active_task_dim.item())
                u_new, u_ctrl_new, _, ctc_diag = infer_contact_transitive_subspace(
                    z_r0,
                    a_r0,
                    z_r1,
                    horizon=self.horizon,
                    obs_mp_safety=self.obs_mp_safety,
                    ctc_quench_deadzone=True,
                    ctrl_quenched_var_floor=0.05,
                )
            d_ctrl_new = int(ctc_diag.controllable_rank)
            d_new = int(ctc_diag.world_rank)
            self._last_ctc_rank = int(ctc_diag.contact_transitive_rank)
            self._last_holo_pruned = int(ctc_diag.holonomic_shadow_pruned_rank)
        else:
            if z_t.shape[0] < max(16, self.action_dim + 4):
                return int(self.active_task_dim.item())
            if self.use_kalman_minimum_realization:
                u_new, u_ctrl_new, _, k_diag = infer_kalman_task_subspace(
                    z_t,
                    action_norm,
                    z_next,
                    horizon=self.horizon,
                    obs_mp_safety=self.obs_mp_safety,
                    obs_var_floor=0.14,
                    obs_quench_deadzone=True,
                    ctrl_quenched_var_floor=0.05,
                )
                d_ctrl_new = int(k_diag.controllable_rank)
                d_new = int(k_diag.minimal_task_rank)
            else:
                u_new, c_diag = infer_controllable_subspace(
                    z_t,
                    action_norm,
                    z_next,
                    horizon=self.horizon,
                    quenched_var_floor=0.05,
                )
                u_ctrl_new = u_new
                d_ctrl_new = int(c_diag.inferred_rank)
                d_new = d_ctrl_new

        uc_f = u_ctrl_new.to(device=self.ctrl_basis_full.device, dtype=torch.float32)
        if bool(self.task_basis_initialized.item()) and int(self.active_ctrl_dim.item()) == d_ctrl_new:
            uc_f, _ = align_subspace_procrustes(uc_f, self.ctrl_basis_full[:, :d_ctrl_new])
        self.ctrl_basis_full.zero_()
        self.ctrl_basis_full[:, :d_ctrl_new].copy_(uc_f)
        self.active_ctrl_dim.fill_(d_ctrl_new)

        u_new_f = u_new.to(device=self.task_basis_full.device, dtype=torch.float32)
        if bool(self.task_basis_initialized.item()) and int(self.active_task_dim.item()) == d_new:
            u_new_f, _ = align_subspace_procrustes(u_new_f, self.task_basis_full[:, :d_new])
        self.task_basis_full.zero_()
        self.task_basis_full[:, :d_new].copy_(u_new_f)
        self.active_task_dim.fill_(d_new)
        self.task_basis_initialized.fill_(True)
        return d_new

    def encode_images(self, img_01: Tensor) -> Tensor:
        """Encode `[B, 3, H, W]` images into controllable latents `z_t [B, D]`."""
        z, _ = self.encode_with_pre_projector(img_01)
        return z

    def forward_transitions(
        self,
        img_t: Tensor,
        action_raw: Tensor,
        img_next: Tensor,
        *,
        update_normalizer: bool = True,
        update_subspace: bool = True,
        enable_gramreg: bool = True,
        generator: torch.Generator | None = None,
    ) -> LeRobotWorldModelOutput:
        """Compute joint prediction, IDM, SupplyCoupledBalancedGramReg, and auto-rank SubspaceFlow loss."""
        if update_normalizer and self.training:
            self.action_normalizer.maybe_update(action_raw, momentum=0.05)

        a_norm = self.action_normalizer.normalize(action_raw)
        bsz = img_t.shape[0]
        both_imgs = torch.cat([_normalize_image_tensor_01(img_t), _normalize_image_tensor_01(img_next)], dim=0)
        z_both, h_both = self.encode_with_pre_projector(both_imgs)
        z_t, z_next = z_both[:bsz], z_both[bsz:]
        h_t = h_both[:bsz]

        z_pred = self.predictor(z_t, a_norm)
        loss_pred = F.mse_loss(z_pred, z_next)

        a_idm_pred = self.idm_head(torch.cat([z_t, z_next - z_t], dim=-1))
        loss_idm = F.mse_loss(a_idm_pred, a_norm)
        loss_obs = (
            F.mse_loss(self.obs_action_head(z_t), a_norm)
            if (
                self.obs_action_head is not None
                and (self.use_kalman_minimum_realization or self.use_contact_transitive)
                and self.obs_coeff > 0.0
            )
            else torch.zeros((), device=z_t.device, dtype=torch.float32)
        )

        obs_rank_g = 0
        ctc_rank_g = 0
        holo_pruned_g = 0
        task_rank_g = self.latent_dim
        if enable_gramreg and bsz >= 12:
            h_slice = h_t[:, : min(h_t.shape[1], 32)]
            if isinstance(self.gramreg, ContactTransitiveGramReg):
                loss_gram, ctc_diag_g = self.gramreg(z_t, a_norm, z_next, h_t=h_slice, return_diagnostics=True)
                eff_rank = float(ctc_diag_g.effective_rank)
                ctrl_rank_g = int(ctc_diag_g.controllable_rank)
                ctc_rank_g = int(ctc_diag_g.contact_transitive_rank)
                obs_rank_g = int(ctc_diag_g.precontact_observable_rank)
                holo_pruned_g = int(ctc_diag_g.holonomic_shadow_pruned_rank)
                task_rank_g = int(ctc_diag_g.world_rank)
            elif isinstance(self.gramreg, KalmanMinimalGramReg):
                loss_gram, k_diag = self.gramreg(z_t, a_norm, z_next, h_t=h_slice, return_diagnostics=True)
                eff_rank = float(k_diag.effective_rank)
                ctrl_rank_g = int(k_diag.controllable_rank)
                obs_rank_g = int(k_diag.observable_object_rank)
                task_rank_g = int(k_diag.minimal_task_rank)
            else:
                loss_gram, gram_diag = self.gramreg(z_t, a_norm, z_next, h_t=h_slice, return_diagnostics=True)
                eff_rank = float(gram_diag.gramreg_diag.effective_rank)
                ctrl_rank_g = int(gram_diag.gramreg_diag.controllable_rank)
                task_rank_g = ctrl_rank_g
        else:
            loss_gram = 1.0e-2 * (z_t.to(dtype=torch.float32) ** 2).mean()
            eff_rank = 0.0
            ctrl_rank_g = self.latent_dim

        eff_window_n = bsz
        precomputed_ctc: tuple[Tensor, Tensor, Any] | None = None
        if self.use_contact_transitive and isinstance(self.gramreg, ContactTransitiveGramReg):
            z_w0, _, _ = self.gramreg.get_window_transitions(z_t.detach(), a_norm.detach(), z_next.detach())
            eff_window_n = int(z_w0.shape[0])
            if enable_gramreg and bsz >= 12 and self.gramreg.last_latent_subspace is not None:
                precomputed_ctc = self.gramreg.last_latent_subspace

        if update_subspace and eff_window_n >= max(24, self.action_dim + 6):
            task_rank_g = self.refresh_task_basis(
                z_t.detach(),
                a_norm.detach(),
                z_next.detach(),
                precomputed_ctc=precomputed_ctc,
            )
            ctrl_rank_g = int(self.active_ctrl_dim.item())
            if self.use_contact_transitive:
                ctc_rank_g = self._last_ctc_rank
                holo_pruned_g = self._last_holo_pruned
                obs_rank_g = max(0, task_rank_g - ctrl_rank_g - ctc_rank_g)
            else:
                obs_rank_g = max(0, task_rank_g - ctrl_rank_g)

        if self.subspace_flow is not None:
            flow_update = update_subspace
            if (
                self.use_contact_transitive
                and bool(self.task_basis_initialized.item())
                and int(self.active_ctrl_dim.item()) > 0
            ):
                if update_subspace:
                    anc = self.subspace_flow.anchor
                    d_sync = min(int(self.active_ctrl_dim.item()), anc.max_subspace_dim)
                    if anc.auto_subspace and d_sync != anc.subspace_dim:
                        anc.rank_locked.fill_(False)
                    if anc.auto_subspace or d_sync == anc.subspace_dim:
                        anc.update_from_gramian_basis(self.ctrl_basis[:, :d_sync].detach())
                flow_update = False
            loss_flow, flow_diag = self.subspace_flow.flow_matching_loss(
                z_t.detach(),
                a_norm.detach(),
                z_next.detach(),
                update_subspace=flow_update,
                generator=generator,
                return_diagnostics=True,
            )
            inf_rank = int(flow_diag.subspace_dim)
        else:
            loss_flow = torch.zeros((), device=z_t.device, dtype=torch.float32)
            inf_rank = ctrl_rank_g

        total = (
            self.pred_coeff * loss_pred
            + self.idm_coeff * loss_idm
            + self.gramreg_coeff * loss_gram
            + self.flow_coeff * loss_flow
            + self.obs_coeff * loss_obs
        )
        return LeRobotWorldModelOutput(
            loss=total,
            loss_pred=float(loss_pred.detach().item()),
            loss_gramreg=float(loss_gram.detach().item()),
            loss_idm=float(loss_idm.detach().item()),
            loss_flow=float(loss_flow.detach().item()),
            inferred_controllable_rank=inf_rank,
            effective_rank=eff_rank,
            controllable_rank_gramreg=ctrl_rank_g,
            observable_object_rank=obs_rank_g,
            minimal_task_rank=task_rank_g,
            contact_transitive_rank=ctc_rank_g,
            holonomic_shadow_pruned_rank=holo_pruned_g,
        )

    def forward_lerobot_batch(
        self,
        batch: Mapping[str, Any],
        *,
        update_normalizer: bool = True,
        update_subspace: bool = True,
        enable_gramreg: bool = True,
        generator: torch.Generator | None = None,
    ) -> LeRobotWorldModelOutput:
        """Accept a raw `LeRobotDataset` batch dictionary directly and compute world-model loss."""
        parsed = extract_lerobot_transition_batch(
            batch,
            image_key=self.image_key,
            step_stride=self.step_stride,
        )
        dev = next(self.parameters()).device
        return self.forward_transitions(
            parsed.img_t.to(device=dev),
            parsed.action_t.to(device=dev),
            parsed.img_next.to(device=dev),
            update_normalizer=update_normalizer,
            update_subspace=update_subspace,
            enable_gramreg=enable_gramreg,
            generator=generator,
        )

    @torch.no_grad()
    def predict_goal_action(self, img_curr: Tensor, img_goal: Tensor) -> Tensor:
        """Sub-millisecond search-free visual goal-to-action inference in native `LeRobot` action units."""
        z_curr = self.encode_images(img_curr).to(dtype=torch.float32)
        z_goal = self.encode_images(img_goal).to(dtype=torch.float32)
        delta = z_goal - z_curr
        if bool(self.task_basis_initialized.item()):
            ub_c = self.ctrl_basis.to(device=z_curr.device)
            delta = (delta @ ub_c) @ ub_c.T
        elif self.subspace_flow is not None and bool(self.subspace_flow.anchor.initialized.item()):
            ub_c = self.subspace_flow.anchor.u_basis.to(device=z_curr.device)
            delta = (delta @ ub_c) @ ub_c.T
        a_norm = self.idm_head(torch.cat([z_curr, delta], dim=-1))
        return self.action_normalizer.denormalize(a_norm)

    @torch.no_grad()
    def plan_action_cem(
        self,
        img_curr: Tensor,
        img_goal: Tensor,
        *,
        horizon: int = 1,
        num_samples: int = 128,
        num_elites: int = 16,
        num_iters: int = 2,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Plan goal-reaching action `[B, action_dim]` via Cross-Entropy Method, seeded by `idm_head`."""
        z_curr = self.encode_images(img_curr).to(dtype=torch.float32)
        z_goal = self.encode_images(img_goal).to(dtype=torch.float32)
        bsz = z_curr.shape[0]
        if bool(self.task_basis_initialized.item()):
            ub_c: Tensor | None = self.ctrl_basis.to(device=z_curr.device)
            ub_cost: Tensor | None = (
                ub_c if horizon <= 1 else self.task_basis.to(device=z_curr.device)
            )
        elif self.subspace_flow is not None and bool(self.subspace_flow.anchor.initialized.item()):
            ub_c = self.subspace_flow.anchor.u_basis.to(device=z_curr.device)
            ub_cost = ub_c
        else:
            ub_c = None
            ub_cost = None

        delta_seed = ((z_goal - z_curr) @ ub_c) @ ub_c.T if ub_c is not None else (z_goal - z_curr)
        idm_seed = self.idm_head(torch.cat([z_curr, delta_seed], dim=-1))  # [B, m]

        mu = idm_seed.unsqueeze(1).unsqueeze(2).expand(bsz, 1, horizon, self.action_dim).clone()
        std = torch.full_like(mu, 0.75)

        g_proj = (z_goal @ ub_cost) if ub_cost is not None else z_goal

        for _ in range(max(1, num_iters)):
            noise = torch.randn(
                (bsz, num_samples, horizon, self.action_dim),
                generator=generator,
                device=z_curr.device,
                dtype=torch.float32,
            )
            cands = mu + std * noise
            cands[:, 0, :, :] = mu[:, 0, :, :]  # Keep exact IDM warm-start as candidate 0

            z_roll = z_curr.unsqueeze(1).expand(bsz, num_samples, self.latent_dim).reshape(bsz * num_samples, self.latent_dim)
            for h_i in range(horizon):
                z_roll = self.predictor(z_roll, cands[:, :, h_i, :].reshape(bsz * num_samples, self.action_dim))
            z_end = z_roll.reshape(bsz, num_samples, self.latent_dim)
            end_proj = (z_end @ ub_cost) if ub_cost is not None else z_end
            costs = ((end_proj - g_proj.unsqueeze(1)) ** 2).sum(dim=-1)  # [B, M]
            k_el = min(num_elites, num_samples)
            elite_idx = torch.topk(costs, k=k_el, dim=-1, largest=False).indices  # [B, k_el]
            idx_exp = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, k_el, horizon, self.action_dim)
            elites = torch.gather(cands, dim=1, index=idx_exp)
            mu = elites.mean(dim=1, keepdim=True)
            std = torch.clamp(elites.std(dim=1, unbiased=False, keepdim=True), min=0.05)

        best_norm = mu[:, 0, 0, :]
        return self.action_normalizer.denormalize(best_norm)

    @torch.no_grad()
    def sample_future_branches(
        self,
        img_curr: Tensor,
        action_raw: Tensor,
        *,
        num_branches: int = 8,
        num_steps: int = 12,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Sample `M = num_branches` multimodal future latents `[B, M, D]` inside `U_ctrl`."""
        if self.subspace_flow is None:
            raise RuntimeError("enable_subspace_flow=True is required to sample multimodal future branches.")
        z_curr = self.encode_images(img_curr)
        a_norm = self.action_normalizer.normalize(action_raw)
        return self.subspace_flow.sample_branches(
            z_curr, a_norm, num_branches=num_branches, num_steps=num_steps, generator=generator
        )
