"""Planner-agnostic directed latent metrics, waypoint tracking, and cached-plan drift triggers.

Implements the High Council Option C interfaces:
  - `DirectedLatentMetric`: avoids Euclidean symmetry lock-in (`cost(z_a, z_b)` may differ
    from `cost(z_b, z_a)` for gravity, irreversible dynamics, and one-way boundary-value graphs).
  - `DriftTrigger` & `BlockSumRoundTripDriftTrigger`: repurposes Tian et al. (`arXiv:2611.27124`)
    identifiable k-step action block-sum discrepancy strictly as a *cached-plan drift invalidation
    trigger* (never as a circular open-pocket detector).
  - `WaypointAdapter`: wraps any `<0.5 ms` fast controller to track global topological waypoints
    from external reachability planners (e.g., `Preplay`, `arXiv:2612.21260`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence, runtime_checkable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@runtime_checkable
class DirectedLatentMetric(Protocol):
    """Protocol for asymmetric directed transition cost between latent states."""

    def cost(self, z_source: Tensor, z_target: Tensor) -> Tensor:
        """Compute non-negative directed transition cost from `z_source` to `z_target`."""
        ...


class EuclideanLatentMetric:
    """Baseline L2 distance metric (symmetric special case of DirectedLatentMetric)."""

    def cost(self, z_source: Tensor, z_target: Tensor) -> Tensor:
        return torch.linalg.norm(z_target - z_source, dim=-1)


class GramianMahalanobisMetric:
    """Inverse-Gramian control-effort metric weighting hard-to-steer directions higher."""

    def __init__(self, precision_matrix: Tensor) -> None:
        if precision_matrix.ndim != 2 or precision_matrix.shape[0] != precision_matrix.shape[1]:
            raise ValueError("precision_matrix must be square [D, D].")
        self.precision = 0.5 * (precision_matrix + precision_matrix.T)

    def cost(self, z_source: Tensor, z_target: Tensor) -> Tensor:
        diff = z_target - z_source
        if diff.ndim == 1:
            quad = torch.dot(diff, self.precision.to(diff.device, diff.dtype) @ diff)
            return torch.sqrt(torch.clamp(quad, min=0.0))
        p_mat = self.precision.to(diff.device, diff.dtype)
        quad = torch.sum((diff @ p_mat) * diff, dim=-1)
        return torch.sqrt(torch.clamp(quad, min=0.0))


class AsymmetricQuasimetricHead(nn.Module):
    """Interval-style asymmetric quasimetric `d(z_a, z_b) >= 0` with `d(z, z) = 0` and `d(a, b) != d(b, a)`."""

    def __init__(self, latent_dim: int, embed_dim: int = 32, asym_weight: float = 0.6) -> None:
        super().__init__()
        self.proj = nn.Linear(latent_dim, embed_dim, bias=False)
        self.asym_weight = float(asym_weight)

    def cost(self, z_source: Tensor, z_target: Tensor) -> Tensor:
        phi_s = self.proj(z_source)
        phi_t = self.proj(z_target)
        delta = phi_t - phi_s
        pos_part = F.relu(delta)
        neg_part = F.relu(-delta)
        # Asymmetric norm satisfies triangle inequality, d(z,z)=0, and d(a,b) != d(b,a) when asym_weight != 1
        weighted = pos_part + self.asym_weight * neg_part
        return torch.linalg.norm(weighted, dim=-1)

    def forward(self, z_source: Tensor, z_target: Tensor) -> Tensor:
        return self.cost(z_source, z_target)


@dataclass(frozen=True)
class DriftDecision:
    """Outcome of a cached-plan trajectory drift check with encoder-vs-predictor diagnosis."""

    should_replan: bool
    discrepancy: float
    threshold: float
    reason: str
    encoder_shift_score: float = 0.0
    predictor_shift_score: float = 0.0
    dominant_cause: str = "nominal"


@runtime_checkable
class DriftTrigger(Protocol):
    """Protocol for deciding whether an episode-start waypoint plan has drifted."""

    def should_replan(self, z_seq: Tensor, a_block: Tensor) -> DriftDecision:
        """Inspect observed latent trajectory `z_seq` [k+1, D] and actions `a_block` [k, m]."""
        ...


class BlockSumRoundTripDriftTrigger(nn.Module):
    """Identifiable k-step action block-sum round-trip trigger (after Tian et al., arXiv:2611.27124).

    Rather than predicting unidentifiable per-step actions across a k-step block, predicts the
    identifiable block-sum `sum_{i=0}^{k-1} a_{t+i}` from `(z_t, z_{t+k} - z_t)`. High discrepancy
    between the executed action sum and the observed state-transition block-sum indicates external
    disturbance, unmodeled contact/dynamic obstacles, or world-model drift requiring global replanning.
    """

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        *,
        block_size: int = 4,
        hidden_dim: int = 64,
        threshold: float = 0.50,
        encoder_ood_sigma: float = 3.5,
        trigger_on_encoder_shift: bool = True,
    ) -> None:
        super().__init__()
        if block_size < 1:
            raise ValueError("block_size must be >= 1.")
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.block_size = block_size
        self.threshold = float(threshold)
        self.encoder_ood_sigma = float(encoder_ood_sigma)
        self.trigger_on_encoder_shift = bool(trigger_on_encoder_shift)
        self.net = nn.Sequential(
            nn.Linear(2 * latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.register_buffer("_ref_mean", torch.zeros(1, latent_dim))
        self.register_buffer("_ref_std", torch.ones(1, latent_dim))
        self.register_buffer("_ref_calibrated", torch.tensor(False))

    @torch.no_grad()
    def calibrate_reference(self, z_ref: Tensor) -> None:
        """Calibrate nominal latent manifold statistics to separate encoder vs. predictor shifts."""
        if z_ref.ndim != 2 or z_ref.shape[1] != self.latent_dim or z_ref.shape[0] < 4:
            raise ValueError(f"Expected z_ref [N>=4, {self.latent_dim}], got {tuple(z_ref.shape)}.")
        zf = z_ref.detach().to(dtype=torch.float32)
        self._ref_mean.copy_(zf.mean(dim=0, keepdim=True))
        self._ref_std.copy_(torch.clamp(zf.std(dim=0, keepdim=True, unbiased=False), min=1.0e-4))
        self._ref_calibrated.fill_(True)

    def _compute_encoder_shift_score(self, z_window: Tensor) -> float:
        if not bool(self._ref_calibrated.item()):
            return 0.0
        mu = self._ref_mean.to(device=z_window.device, dtype=torch.float32)
        sd = self._ref_std.to(device=z_window.device, dtype=torch.float32)
        z_norm = (z_window.to(dtype=torch.float32) - mu) / sd
        # RMS standardized radial deviation (`~1.0` nominal, `> encoder_ood_sigma` under OOD color/visual shift)
        rms_z = float(torch.sqrt(torch.mean(z_norm * z_norm)).item())
        return rms_z / max(self.encoder_ood_sigma, 1.0e-6)

    def predict_action_sum(self, z_start: Tensor, z_end: Tensor) -> Tensor:
        feats = torch.cat([z_start, z_end - z_start], dim=-1)
        return self.net(feats)

    def loss(self, z_start: Tensor, z_end: Tensor, a_blocks: Tensor) -> Tensor:
        """Trainable MSE objective against ground-truth k-step action sums `a_blocks` [B, k, m]."""
        target_sum = a_blocks.sum(dim=1)
        pred_sum = self.predict_action_sum(z_start, z_end)
        return F.mse_loss(pred_sum, target_sum)

    @torch.no_grad()
    def should_replan(self, z_seq: Tensor, a_block: Tensor) -> DriftDecision:
        if z_seq.ndim != 2 or a_block.ndim != 2:
            raise ValueError("Expected z_seq [T, D] and a_block [T-1, m].")
        if a_block.shape[0] < self.block_size or z_seq.shape[0] < self.block_size + 1:
            return DriftDecision(
                should_replan=False,
                discrepancy=0.0,
                threshold=self.threshold,
                reason="insufficient_block_history",
                encoder_shift_score=0.0,
                predictor_shift_score=0.0,
                dominant_cause="nominal",
            )
        z_window = z_seq[-(self.block_size + 1) :]
        z_start = z_window[0].unsqueeze(0)
        z_end = z_window[-1].unsqueeze(0)
        recent_actions = a_block[-self.block_size :]
        actual_sum = recent_actions.sum(dim=0, keepdim=True)
        pred_sum = self.predict_action_sum(z_start, z_end)
        disc = float(torch.linalg.norm(actual_sum - pred_sum, dim=-1).item())

        pred_score = disc / max(self.threshold, 1.0e-6)
        enc_score = self._compute_encoder_shift_score(z_window)

        pred_triggered = disc > self.threshold
        enc_triggered = self.trigger_on_encoder_shift and (enc_score > 1.0)
        triggered = pred_triggered or enc_triggered

        if enc_score > 1.0 and pred_score > 1.0:
            cause = "joint_shift"
        elif enc_score > 1.0:
            cause = "encoder_shift"
        elif pred_triggered:
            cause = "predictor_shift"
        else:
            cause = "nominal"

        if not triggered:
            reason = "nominal_tracking"
        elif pred_triggered and not (enc_score > 1.0):
            reason = "block_sum_drift_exceeded"
        elif (enc_score > 1.0) and not pred_triggered:
            reason = "encoder_manifold_shift_exceeded"
        else:
            reason = "joint_encoder_and_predictor_shift"

        return DriftDecision(
            should_replan=triggered,
            discrepancy=disc,
            threshold=self.threshold,
            reason=reason,
            encoder_shift_score=enc_score,
            predictor_shift_score=pred_score,
            dominant_cause=cause,
        )


@dataclass(frozen=True)
class WaypointStepResult:
    """Output of one sub-millisecond WaypointAdapter control step."""

    action: Tensor
    active_waypoint_index: int
    distance_to_waypoint: float
    reached_final_goal: bool
    needs_global_replan: bool
    drift_decision: DriftDecision | None


class WaypointAdapter:
    """Couples an episode-start topological waypoint sequence to a `<0.5 ms` fast latent actor."""

    def __init__(
        self,
        fast_actor: Callable[[Tensor, Tensor], Tensor],
        *,
        metric: DirectedLatentMetric | None = None,
        drift_trigger: DriftTrigger | None = None,
        arrival_radius: float = 0.25,
    ) -> None:
        self.fast_actor = fast_actor
        self.metric: DirectedLatentMetric = metric if metric is not None else EuclideanLatentMetric()
        self.drift_trigger = drift_trigger
        self.arrival_radius = float(arrival_radius)
        self._waypoints: list[Tensor] = []
        self._cursor: int = 0
        self._z_history: list[Tensor] = []
        self._a_history: list[Tensor] = []

    def set_waypoints(self, waypoints: Sequence[Tensor] | Tensor, initial_z: Tensor | None = None) -> None:
        if isinstance(waypoints, Tensor):
            if waypoints.ndim != 2:
                raise ValueError("Tensor waypoints must have shape [M, D].")
            wp_list = [waypoints[i] for i in range(waypoints.shape[0])]
        else:
            wp_list = list(waypoints)
        if not wp_list:
            raise ValueError("waypoints cannot be empty.")
        self._waypoints = wp_list
        self._cursor = 0
        self._z_history = [initial_z.detach()] if initial_z is not None else []
        self._a_history = []

    def observe_transition(self, z_next: Tensor) -> DriftDecision | None:
        self._z_history.append(z_next.detach())
        if self.drift_trigger is None or not self._a_history:
            return None
        z_seq = torch.stack(self._z_history, dim=0)
        a_seq = torch.stack(self._a_history, dim=0)
        return self.drift_trigger.should_replan(z_seq, a_seq)

    def act(self, z_t: Tensor) -> WaypointStepResult:
        if not self._waypoints:
            raise RuntimeError("Call set_waypoints(...) before act(...).")
        if not self._z_history:
            self._z_history.append(z_t.detach())

        # Advance waypoint cursor while inside arrival_radius
        while self._cursor < len(self._waypoints) - 1:
            dist_curr = float(self.metric.cost(z_t, self._waypoints[self._cursor]).item())
            if dist_curr <= self.arrival_radius:
                self._cursor += 1
            else:
                break

        target_wp = self._waypoints[self._cursor]
        dist = float(self.metric.cost(z_t, target_wp).item())
        reached_goal = (self._cursor == len(self._waypoints) - 1) and (dist <= self.arrival_radius)

        drift_dec: DriftDecision | None = None
        if self.drift_trigger is not None and len(self._a_history) > 0:
            z_seq = torch.stack(self._z_history, dim=0)
            a_seq = torch.stack(self._a_history, dim=0)
            drift_dec = self.drift_trigger.should_replan(z_seq, a_seq)

        action = self.fast_actor(z_t, target_wp)
        self._a_history.append(action.detach())
        return WaypointStepResult(
            action=action,
            active_waypoint_index=self._cursor,
            distance_to_waypoint=dist,
            reached_final_goal=reached_goal,
            needs_global_replan=bool(drift_dec.should_replan) if drift_dec is not None else False,
            drift_decision=drift_dec,
        )
