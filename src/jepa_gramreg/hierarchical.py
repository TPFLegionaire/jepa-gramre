"""Hierarchical Multi-Horizon Gramian Subgoal Planning (`H-JEPA` in `U_world`, `v1.2.0`, Theorem 14).

Solves the long-detour dead-end obstacle planning wall of JEPA world models:
  1. Projects latent representations strictly onto the causal minimal-realization subspace
     `U_world = U_ctrl + U_ctc` (assigning exact zero macro persistence score to uncontrollable
     slow background drift in `ker W_H` and pruned holonomic ego-shadows; Lean Theorem 14 Part 1).
  2. Constructs an `O(D)`-invariant Voronoi transition-witnessed reachability graph from observed
     `(z_t, z_next)` transitions: landmarks `L[0..V-1]` partition `U_plan` into Voronoi cells and
     a directed edge `u -> v` is added when an observed physical transition moves from `Voronoi(u)`
     to `Voronoi(v)` (symmetrized when `bidirectional_kinematic_edges=True` for reversible kinematics),
     preventing edges from tunneling across uncrossed physical barriers (Lean Theorem 14 Part 2).
  3. Solves batched GPU min-plus Bellman geodesic shortest-path cost-to-go in `O(log V)` matrix
     squarings and selects reachable lookahead subgoal waypoints `s_subgoal` that route around
     dead-end U-traps and barriers while optionally masking nuisance goal ego-pose (`z_goal @ U_ctc`;
     Lean Theorem 14 Parts 3 & 4).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor
import torch.nn as nn


def _farthest_point_sample_indices(points: Tensor, k: int) -> Tensor:
    """Deterministic greedy farthest-point landmark indices `[k]` covering corridors and detours."""
    n = int(points.shape[0])
    if k >= n:
        return torch.arange(n, device=points.device, dtype=torch.long)
    centroid = points.mean(dim=0, keepdim=True)
    first = int(((points - centroid).square().sum(dim=-1)).argmax().item())
    selected = torch.empty((k,), device=points.device, dtype=torch.long)
    selected[0] = first
    min_d2 = (points - points[first : first + 1]).square().sum(dim=-1)
    min_d2[first] = -1.0
    for idx in range(1, k):
        nxt = int(min_d2.argmax().item())
        selected[idx] = nxt
        d2_new = (points - points[nxt : nxt + 1]).square().sum(dim=-1)
        min_d2 = torch.minimum(min_d2, d2_new)
        min_d2[selected[: idx + 1]] = -1.0
    return selected


def _ensure_orthonormal_basis_64(u: Tensor, expected_rows: int, name: str) -> Tensor:
    if u.ndim != 2 or int(u.shape[0]) != expected_rows:
        raise ValueError(f"{name} must be 2D with shape [{expected_rows}, k], got {tuple(u.shape)}.")
    u64 = u.detach().to(dtype=torch.float64)
    k = int(u64.shape[1])
    if k == 0:
        return u64
    if k > expected_rows:
        raise ValueError(f"{name} column count {k} exceeds ambient dimension {expected_rows}.")
    gram = u64.T @ u64
    eye_k = torch.eye(k, device=u64.device, dtype=torch.float64)
    if float((gram - eye_k).abs().max().item()) > 1.0e-4:
        q, r = torch.linalg.qr(u64)
        diag_r = torch.diagonal(r)
        if float(diag_r.abs().min().item()) < 1.0e-8:
            raise ValueError(f"{name} columns are rank-deficient (min |R_ii| < 1e-8).")
        sgn = torch.where(diag_r >= 0.0, torch.ones_like(diag_r), -torch.ones_like(diag_r))
        return q * sgn.unsqueeze(0)
    return u64


@dataclass(frozen=True)
class HierarchicalSubgoalDiagnostics:
    """Diagnostics for `HierarchicalGramianPlanner` (`H-JEPA` inside `U_world`).

    Note: `stitch_radius` reports the median nearest-neighbor Voronoi landmark cell spacing.
    """

    num_graph_nodes: int
    num_valid_edges: int
    stitch_radius: float
    mean_geodesic_cost: float
    mean_euclidean_cost: float
    detour_stretch_ratio: float
    macro_world_persistence: float
    ambient_nullspace_persistence_quenched: float


@dataclass(frozen=True)
class EdgeSurgeryDiagnostics:
    """Diagnostics for zero-gradient surprise-gated tropical Voronoi edge surgery (`v1.6.0`, Theorem 18 Part 3)."""

    triggered_surgery: bool
    severed_this_call: int
    total_severed_edges: int
    num_remaining_edges: int
    world_surprise_sq: float
    nullspace_surprise_sq: float
    surprise_threshold: float


@torch.no_grad()
def filter_macro_slow_modes_in_world(
    z_t: Tensor,
    z_next: Tensor,
    u_world: Tensor,
) -> tuple[Tensor, float, float]:
    """Rank slow macro modes strictly inside `U_world`, assigning `0.0` to `ker W_H` (Theorem 14 Part 1)."""
    if z_t.ndim != 2 or z_next.shape != z_t.shape:
        raise ValueError(
            f"z_t and z_next must have matching 2D shapes, got {tuple(z_t.shape)} and {tuple(z_next.shape)}."
        )
    z0 = z_t.detach().to(dtype=torch.float64)
    z1 = z_next.detach().to(dtype=torch.float64)
    d_amb = int(z0.shape[1])
    uw = _ensure_orthonormal_basis_64(u_world.to(device=z0.device), d_amb, "u_world")
    d_w = int(uw.shape[1])
    if d_w == 0:
        return u_world.clone(), 0.0, 0.0

    s0 = z0 @ uw
    s1 = z1 @ uw
    s0c = s0 - s0.mean(dim=0, keepdim=True)
    s1c = s1 - s1.mean(dim=0, keepdim=True)
    num_w = (s0c * s1c).sum(dim=0).square()
    den_w = (s0c.square().sum(0) * s1c.square().sum(0)).clamp_min(1.0e-12)
    r2_w = (num_w / den_w).clamp(0.0, 1.0)
    order = torch.argsort(r2_w, descending=True)
    u_sorted = uw[:, order].to(dtype=u_world.dtype)
    top_w_r2 = float(r2_w.max().item()) if r2_w.numel() > 0 else 0.0

    quenched_null_r2 = 0.0
    if d_w < d_amb and z0.shape[0] >= 8:
        z0c = z0 - z0.mean(dim=0, keepdim=True)
        z1c = z1 - z1.mean(dim=0, keepdim=True)
        z0_null = z0c - (z0c @ uw) @ uw.T
        z1_null = z1c - (z1c @ uw) @ uw.T
        cov0 = (z0_null.T @ z0_null) / float(z0.shape[0])
        ev0, vc0 = torch.linalg.eigh(0.5 * (cov0 + cov0.T))
        act = ev0 > 1.0e-7
        if bool(act.any().item()):
            qn0 = z0_null @ vc0[:, act]
            qn1 = z1_null @ vc0[:, act]
            num_n = (qn0 * qn1).sum(dim=0).square()
            den_n = (qn0.square().sum(dim=0) * qn1.square().sum(dim=0)).clamp_min(1.0e-12)
            quenched_null_r2 = float((num_n / den_n).clamp(0.0, 1.0).max().item())

    return u_sorted, top_w_r2, quenched_null_r2


@torch.no_grad()
def infer_proprio_orthogonal_world_subspace(
    z_t: Tensor,
    proprio_t: Tensor,
    *,
    u_world: Tensor | None = None,
    max_macro_dim: int | None = None,
    ridge: float = 1.0e-3,
    min_rel_var: float = 0.01,
) -> Tensor:
    """Extract an arm-posture-invariant macro scene basis `U_macro [D, d_macro]` inside `U_world`.

    Residualizes `U_world` coordinates against standardized `[proprio, proprio^2]` features using
    strictly zero-privilege robot proprioception `proprio_t [N, P]` (`v1.8.0`, Theorem 20 Part 1).
    Isolates external mechanism/object coordinates (buttons, latches, drawers, blocks) from ego-arm
    posture so `HierarchicalGramianPlanner` Voronoi distances match goal images regardless of dummy
    rendered arm positions while remaining strictly orthogonal to `ker W_H` background distractors.
    """
    if z_t.ndim != 2 or proprio_t.ndim != 2 or int(z_t.shape[0]) != int(proprio_t.shape[0]):
        raise ValueError(
            f"z_t and proprio_t must be 2D with matching row count N, got {tuple(z_t.shape)} vs {tuple(proprio_t.shape)}."
        )
    n_rows, d_amb = int(z_t.shape[0]), int(z_t.shape[1])
    if n_rows < 8:
        raise ValueError(f"infer_proprio_orthogonal_world_subspace requires N >= 8, got {n_rows}.")
    orig_dt = z_t.dtype if z_t.dtype.is_floating_point else torch.float32
    dev = z_t.device

    z64 = torch.nan_to_num(z_t.detach().to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    p64 = torch.nan_to_num(proprio_t.detach().to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)

    if u_world is None:
        uw = torch.eye(d_amb, device=dev, dtype=torch.float64)
    else:
        uw_in = u_world.detach().to(device=dev, dtype=torch.float64)
        if uw_in.ndim != 2 or int(uw_in.shape[0]) != d_amb:
            raise ValueError(f"u_world must have shape [{d_amb}, k_or_{d_amb}], got {tuple(uw_in.shape)}.")
        # Accept either an orthonormal basis [D, d_w] or an orthogonal projection matrix P_clean [D, D]
        if int(uw_in.shape[0]) == int(uw_in.shape[1]) and float((uw_in @ uw_in - uw_in).abs().max().item()) < 1.0e-3:
            u_s, s_s, _ = torch.linalg.svd(0.5 * (uw_in + uw_in.T), full_matrices=False)
            keep_s = s_s > 0.5
            uw = u_s[:, keep_s] if bool(keep_s.any().item()) else torch.eye(d_amb, device=dev, dtype=torch.float64)
        else:
            uw = _ensure_orthonormal_basis_64(uw_in, d_amb, "u_world")

    d_w = int(uw.shape[1])
    if d_w == 0:
        return torch.eye(d_amb, 1, device=dev, dtype=orig_dt)

    zc = z64 - z64.mean(dim=0, keepdim=True)
    sw = zc @ uw  # [N, d_w]

    pc = p64 - p64.mean(dim=0, keepdim=True)
    p_std = pc / pc.square().mean(dim=0, keepdim=True).sqrt().clamp_min(1.0e-6)
    p_sq = p_std.square()
    p_sq = p_sq - p_sq.mean(dim=0, keepdim=True)
    phi = torch.cat([p_std, p_sq], dim=1)
    k_phi = int(phi.shape[1])

    scale_n = 1.0 / float(max(n_rows, 1))
    gram_p = (phi.T @ phi) * scale_n + max(float(ridge), 1.0e-5) * torch.eye(k_phi, device=dev, dtype=torch.float64)
    sw_ego = phi @ torch.linalg.solve(gram_p, (phi.T @ sw) * scale_n)
    sw_res = sw - sw_ego

    cov_r = (sw_res.T @ sw_res) * scale_n
    ev_asc, vc_asc = torch.linalg.eigh(0.5 * (cov_r + cov_r.T))
    ev_desc = torch.flip(ev_asc, dims=[0])
    vc_desc = torch.flip(vc_asc, dims=[1])

    ev_max = float(ev_desc[0].item()) if ev_desc.numel() > 0 else 0.0
    floor_ev = max(1.0e-7, float(min_rel_var) * max(ev_max, 1.0e-7))
    n_keep = max(1, int((ev_desc > floor_ev).sum().item()))
    if max_macro_dim is not None:
        n_keep = max(1, min(n_keep, int(max_macro_dim), d_w))
    else:
        n_keep = min(n_keep, d_w)

    u_macro = uw @ vc_desc[:, :n_keep]
    q_m, r_m = torch.linalg.qr(u_macro)
    d_r = torch.diagonal(r_m)
    sgn = torch.where(d_r >= 0.0, torch.ones_like(d_r), -torch.ones_like(d_r))
    return (q_m * sgn.unsqueeze(0)).to(dtype=orig_dt)


@torch.no_grad()
def infer_active_macro_mechanism_subspace(
    z_t: Tensor,
    z_macro_next: Tensor,
    proprio_t: Tensor,
    *,
    u_world: Tensor | None = None,
    max_macro_dim: int = 4,
    proprio_orth_dim: int = 8,
    ridge: float = 1.0e-3,
) -> Tensor:
    """Extract shared cross-episode active mechanism axes `U_mech [D, d_mech]` inside `U_world \\ U_proprio`.

    First removes fast ego-arm posture via `infer_proprio_orthogonal_world_subspace`, then ranks axes by
    within-episode macro transition innovation covariance `Cov((z_macro_next - z_t) @ U_orth)` rather than
    static total variance `Cov(z_t)`. Static per-episode object/fixture placement offsets cancel in
    `z_macro_next - z_t`, isolating shared interlocking mechanisms (buttons, latches, drawers, windows)
    whose Voronoi transition graph connects across episodes (`v1.8.0`, Theorem 20 Part 1).
    """
    if z_t.ndim != 2 or z_macro_next.shape != z_t.shape:
        raise ValueError(
            f"z_t and z_macro_next must have matching 2D shapes, got {tuple(z_t.shape)} vs {tuple(z_macro_next.shape)}."
        )
    if max_macro_dim < 1 or proprio_orth_dim < 1:
        raise ValueError(f"max_macro_dim ({max_macro_dim}) and proprio_orth_dim ({proprio_orth_dim}) must be >= 1.")
    orig_dt = z_t.dtype if z_t.dtype.is_floating_point else torch.float32
    orth_k = max(int(max_macro_dim), int(proprio_orth_dim))
    u_orth = infer_proprio_orthogonal_world_subspace(
        z_t,
        proprio_t,
        u_world=u_world,
        max_macro_dim=orth_k,
        ridge=ridge,
    ).to(dtype=torch.float64)
    z0_64 = torch.nan_to_num(z_t.detach().to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    z1_64 = torch.nan_to_num(z_macro_next.detach().to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    ds = (z1_64 - z0_64) @ u_orth
    ds = ds - ds.mean(dim=0, keepdim=True)
    cov_ds = (ds.T @ ds) / float(max(1, int(ds.shape[0])))
    _, vc_asc = torch.linalg.eigh(0.5 * (cov_ds + cov_ds.T))
    vc_desc = torch.flip(vc_asc, dims=[1])
    k_keep = max(1, min(int(max_macro_dim), int(u_orth.shape[1])))
    u_mech = u_orth @ vc_desc[:, :k_keep]
    q_m, r_m = torch.linalg.qr(u_mech)
    d_r = torch.diagonal(r_m)
    sgn = torch.where(d_r >= 0.0, torch.ones_like(d_r), -torch.ones_like(d_r))
    return (q_m * sgn.unsqueeze(0)).to(dtype=orig_dt)


class HierarchicalGramianPlanner(nn.Module):
    """Two-level `H-JEPA` Voronoi-Witnessed Geodesic Subgoal Planner inside `U_world` (Theorem 14).

    Partitions `U_world` (or passive-object `U_ctc` coordinates) into `V` Voronoi cells via
    farthest-point landmarks over observed pre-states and adds edge `u -> v` strictly when an
    observed physical transition `(z_t[m] -> z_next[m])` moves from `Voronoi(u)` into `Voronoi(v)`
    (symmetrized when `bidirectional_kinematic_edges=True` for reversible tabletop kinematics).
    """

    def __init__(
        self,
        *,
        max_nodes: int = 192,
        lookahead_steps: int = 2,
        direct_snap_scale: float = 1.35,
        bidirectional_kinematic_edges: bool = True,
        fallback_to_goal_when_disconnected: bool = False,
        goal_mode: str = "auto",
        edge_radius_scale: float = 2.35,
        midpoint_density_guard: bool = True,
        step_hop_penalty: float = 0.0,
        detour_stretch_snap: float | None = None,
        subgoal_blend: float = 1.0,
    ) -> None:
        super().__init__()
        if max_nodes < 8:
            raise ValueError(f"max_nodes must be >= 8, got {max_nodes}.")
        if lookahead_steps < 1:
            raise ValueError(f"lookahead_steps must be >= 1, got {lookahead_steps}.")
        if goal_mode not in ("auto", "full_world", "passive_object"):
            raise ValueError(f"Unsupported goal_mode={goal_mode!r}.")
        if not (math.isfinite(edge_radius_scale) and float(edge_radius_scale) > 0.0):
            raise ValueError(f"edge_radius_scale must be finite and > 0, got {edge_radius_scale!r}.")
        if not (math.isfinite(step_hop_penalty) and float(step_hop_penalty) >= 0.0):
            raise ValueError(f"step_hop_penalty must be finite and >= 0, got {step_hop_penalty!r}.")
        if detour_stretch_snap is not None and not (
            math.isfinite(detour_stretch_snap) and float(detour_stretch_snap) >= 1.0
        ):
            raise ValueError(f"detour_stretch_snap must be None or finite >= 1.0, got {detour_stretch_snap!r}.")
        if not (math.isfinite(subgoal_blend) and 0.0 < float(subgoal_blend) <= 1.0):
            raise ValueError(f"subgoal_blend must lie in (0.0, 1.0], got {subgoal_blend!r}.")
        self.max_nodes = int(max_nodes)
        self.lookahead_steps = int(lookahead_steps)
        self.direct_snap_scale = float(direct_snap_scale)
        self.bidirectional_kinematic_edges = bool(bidirectional_kinematic_edges)
        self.fallback_to_goal_when_disconnected = bool(fallback_to_goal_when_disconnected)
        self.goal_mode = goal_mode
        self.edge_radius_scale = float(edge_radius_scale)
        self.midpoint_density_guard = bool(midpoint_density_guard)
        self.step_hop_penalty = float(step_hop_penalty)
        self.detour_stretch_snap: float | None = (
            float(detour_stretch_snap) if detour_stretch_snap is not None else None
        )
        self.subgoal_blend = float(subgoal_blend)

        self._u_plan: Tensor | None = None
        self._u_world: Tensor | None = None
        self._u_ctrl: Tensor | None = None
        self._u_ctc: Tensor | None = None
        self._landmarks: Tensor | None = None
        self._landmarks_norm2: Tensor | None = None
        self._dist_matrix: Tensor | None = None
        self._step_adj: Tensor | None = None
        self._orig_step_adj: Tensor | None = None
        self._u_plan_f32: Tensor | None = None
        self._u_world_f32: Tensor | None = None
        self._landmarks_f32: Tensor | None = None
        self._landmarks_norm2_f32: Tensor | None = None
        self._dist_matrix_f32: Tensor | None = None
        self._step_adj_f32: Tensor | None = None
        self._lookahead_table: Tensor | None = None
        self.last_reachable_mask: Tensor | None = None
        self._cell_radius: float = 0.0
        self._num_valid_edges: int = 0
        self._total_severed_edges: int = 0
        self._macro_world_r2: float = 0.0
        self._quenched_null_r2: float = 0.0
        self.register_buffer("_dev_anchor", torch.empty(0), persistent=False)

    def _apply(self, fn: Any) -> HierarchicalGramianPlanner:
        super()._apply(fn)
        for attr in (
            "_u_plan",
            "_u_world",
            "_u_ctrl",
            "_u_ctc",
            "_landmarks",
            "_landmarks_norm2",
            "_dist_matrix",
            "_step_adj",
            "_orig_step_adj",
            "_u_plan_f32",
            "_u_world_f32",
            "_landmarks_f32",
            "_landmarks_norm2_f32",
            "_dist_matrix_f32",
            "_step_adj_f32",
            "_lookahead_table",
        ):
            val = getattr(self, attr)
            if isinstance(val, Tensor):
                setattr(self, attr, fn(val))
        return self

    def get_extra_state(self) -> dict[str, Any]:
        """Serialize dynamic Voronoi transition graph & severed-edge topology into `state_dict()`."""
        state: dict[str, Any] = {
            "cell_radius": float(self._cell_radius),
            "num_valid_edges": int(self._num_valid_edges),
            "total_severed_edges": int(self._total_severed_edges),
            "macro_world_r2": float(self._macro_world_r2),
            "quenched_null_r2": float(self._quenched_null_r2),
        }
        for attr in (
            "_u_plan",
            "_u_world",
            "_u_ctrl",
            "_u_ctc",
            "_landmarks",
            "_dist_matrix",
            "_step_adj",
            "_orig_step_adj",
        ):
            val = getattr(self, attr)
            state[attr] = val.detach().cpu().clone() if isinstance(val, Tensor) else None
        return state

    def set_extra_state(self, state: Any) -> None:
        """Restore serialized Voronoi transition graph & severed-edge topology from `load_state_dict()`."""
        if not isinstance(state, dict):
            return
        ref_t = next((v for v in (self._u_plan, self._u_world, self._dev_anchor) if isinstance(v, Tensor)), None)
        target_dev = ref_t.device if ref_t is not None else torch.device("cpu")
        for attr in (
            "_u_plan",
            "_u_world",
            "_u_ctrl",
            "_u_ctc",
            "_landmarks",
            "_dist_matrix",
            "_step_adj",
            "_orig_step_adj",
        ):
            val = state.get(attr)
            setattr(self, attr, val.to(device=target_dev, dtype=torch.float64).clone() if isinstance(val, Tensor) else None)
        self._cell_radius = float(state.get("cell_radius", 0.0))
        self._num_valid_edges = int(state.get("num_valid_edges", 0))
        self._total_severed_edges = int(state.get("total_severed_edges", 0))
        self._macro_world_r2 = float(state.get("macro_world_r2", 0.0))
        self._quenched_null_r2 = float(state.get("quenched_null_r2", 0.0))
        self.last_reachable_mask = None
        self._refresh_f32_caches()

    def _refresh_f32_caches(self) -> None:
        self._u_plan_f32 = self._u_plan.to(dtype=torch.float32) if isinstance(self._u_plan, Tensor) else None
        self._u_world_f32 = self._u_world.to(dtype=torch.float32) if isinstance(self._u_world, Tensor) else None
        self._landmarks_norm2 = (
            self._landmarks.square().sum(dim=-1) if isinstance(self._landmarks, Tensor) else None
        )
        self._landmarks_f32 = self._landmarks.to(dtype=torch.float32) if isinstance(self._landmarks, Tensor) else None
        self._landmarks_norm2_f32 = (
            self._landmarks_f32.square().sum(dim=-1) if isinstance(self._landmarks_f32, Tensor) else None
        )
        self._step_adj_f32 = self._step_adj.to(dtype=torch.float32) if isinstance(self._step_adj, Tensor) else None
        self._dist_matrix_f32 = self._dist_matrix.to(dtype=torch.float32) if isinstance(self._dist_matrix, Tensor) else None
        if (
            isinstance(self._landmarks, Tensor)
            and isinstance(self._step_adj, Tensor)
            and isinstance(self._dist_matrix, Tensor)
        ):
            v_cnt = int(self._landmarks.shape[0])
            dev = self._landmarks.device
            u_grid = torch.arange(v_cnt, device=dev, dtype=torch.long).unsqueeze(1).expand(v_cnt, v_cnt).reshape(-1)
            v_grid = torch.arange(v_cnt, device=dev, dtype=torch.long).unsqueeze(0).expand(v_cnt, v_cnt).reshape(-1)
            start_wp = self._landmarks[u_grid]
            cur_nodes = u_grid.clone()
            graph_cum_geo = torch.zeros((v_cnt * v_cnt,), device=dev, dtype=torch.float64)
            max_hops = self.lookahead_steps if self.midpoint_density_guard else max(self.lookahead_steps, min(5, v_cnt))
            for hop_i in range(max_hops):
                at_goal_cell = cur_nodes == v_grid
                enough_lookahead = (hop_i >= self.lookahead_steps) & (
                    (self._landmarks[cur_nodes] - start_wp).norm(dim=-1) >= 0.45 * self._cell_radius
                )
                row_adj = self._step_adj[cur_nodes]
                cost_from_w = self._dist_matrix[:, v_grid].T
                q_next = row_adj + cost_from_w
                next_nodes = q_next.argmin(dim=-1)
                step_cost = row_adj.gather(1, next_nodes.unsqueeze(1)).squeeze(1)
                cand_graph_geo = graph_cum_geo + step_cost
                cand_wp = self._landmarks[next_nodes]
                graph_chord = (cand_wp - start_wp).norm(dim=-1)
                is_first_hop = cur_nodes == u_grid
                line_of_sight_ok = is_first_hop | (cand_graph_geo <= (1.38 * graph_chord + 0.12 * self._cell_radius))
                can_advance = (
                    (~at_goal_cell)
                    & (~enough_lookahead)
                    & torch.isfinite(q_next.gather(1, next_nodes.unsqueeze(1)).squeeze(1))
                    & line_of_sight_ok
                )
                cur_nodes = torch.where(can_advance, next_nodes, cur_nodes)
                graph_cum_geo = torch.where(can_advance, cand_graph_geo, graph_cum_geo)
            self._lookahead_table = cur_nodes.view(v_cnt, v_cnt)
        else:
            self._lookahead_table = None

    @property
    def is_built(self) -> bool:
        return self._landmarks is not None and self._dist_matrix is not None

    @torch.no_grad()
    def build_transition_graph(
        self,
        z_t: Tensor,
        z_next: Tensor,
        *,
        u_world: Tensor,
        u_ctrl: Tensor | None = None,
        u_ctc: Tensor | None = None,
        active_transition_mask: Tensor | None = None,
    ) -> HierarchicalSubgoalDiagnostics:
        """Construct the `O(D)`-invariant Voronoi transition-witnessed reachability graph."""
        if z_t.ndim != 2 or z_next.shape != z_t.shape:
            raise ValueError("z_t and z_next must be matching 2D [N, D] tensors.")
        if int(z_t.shape[0]) < 2:
            raise ValueError(f"build_transition_graph requires at least 2 transitions, got {z_t.shape[0]}.")
        device = z_t.device
        z0 = z_t.detach().to(dtype=torch.float64)
        z1 = z_next.detach().to(dtype=torch.float64)
        d_amb = int(z0.shape[1])
        uw = _ensure_orthonormal_basis_64(u_world.to(device=device), d_amb, "u_world")
        if int(uw.shape[1]) == 0:
            raise ValueError("u_world must have at least 1 column.")

        _, top_w_r2, quenched_null_r2 = filter_macro_slow_modes_in_world(z0, z1, uw)
        self._macro_world_r2 = top_w_r2
        self._quenched_null_r2 = quenched_null_r2
        self._u_world = uw
        self._u_ctrl = (
            _ensure_orthonormal_basis_64(u_ctrl.to(device=device), d_amb, "u_ctrl") if u_ctrl is not None else None
        )
        self._u_ctc = (
            _ensure_orthonormal_basis_64(u_ctc.to(device=device), d_amb, "u_ctc")
            if (u_ctc is not None and int(u_ctc.shape[1]) > 0)
            else None
        )

        use_passive = (
            self.goal_mode == "passive_object"
            or (self.goal_mode == "auto" and self._u_ctc is not None and self._u_ctc.shape[1] > 0)
        )
        u_plan = self._u_ctc if (use_passive and self._u_ctc is not None and self._u_ctc.shape[1] > 0) else uw
        self._u_plan = u_plan

        p0 = z0 @ u_plan
        p1 = z1 @ u_plan
        step_norms = (p1 - p0).norm(dim=-1)

        if active_transition_mask is not None:
            keep_m = active_transition_mask.reshape(-1).to(device=device, dtype=torch.bool)
            if keep_m.shape[0] != p0.shape[0]:
                raise ValueError("active_transition_mask length must match z_t.shape[0].")
            if int(keep_m.sum().item()) >= 8:
                p0 = p0[keep_m]
                p1 = p1[keep_m]
                step_norms = step_norms[keep_m]
        elif use_passive and int((step_norms > 1.0e-3).sum().item()) >= 24:
            q_move = torch.quantile(step_norms, 0.45)
            move_thresh = max(1.0e-4, float(q_move.item()) * 1.15)
            mov_m = step_norms > move_thresh
            if int(mov_m.sum().item()) >= 24:
                p0 = p0[mov_m]
                p1 = p1[mov_m]
                step_norms = step_norms[mov_m]

        n_avail = int(p0.shape[0])
        if n_avail < 2:
            raise ValueError(f"At least 2 transitions required after filtering, got {n_avail}.")

        # Estimate local k-NN sample density when dense cloud is provided so landmarks and edge midpoints
        # stay strictly inside visited free space rather than noisy encoder tail bleed into solid walls.
        use_density_guard = (n_avail >= 128) and self.midpoint_density_guard
        k_dens = min(10, max(2, n_avail // 40))
        core_knn_thresh = float("inf")
        p_core = p0
        if use_density_guard:
            d_p0 = torch.cdist(p0, p0, p=2.0)
            knn_vals = torch.topk(d_p0, k=k_dens + 1, dim=-1, largest=False).values[:, -1]
            core_knn_q90 = float(torch.quantile(knn_vals, 0.90).item())
            core_knn_thresh = max(1.0e-4, 1.38 * core_knn_q90)
            core_mask = knn_vals <= max(1.0e-4, 1.05 * core_knn_q90)
            if int(core_mask.sum().item()) >= max(16, self.max_nodes):
                p_core = p0[core_mask]

        if not self.midpoint_density_guard:
            p_cand = torch.cat([p_core, p1], dim=0)
            active_steps = step_norms[step_norms > 1.0e-4]
            med_step = float(active_steps.median().item()) if active_steps.numel() > 0 else 1.0e-2
            min_sep_sq = (0.30 * med_step) ** 2
            k_cap = min(self.max_nodes, int(p_cand.shape[0]))
            centroid = p_cand.mean(dim=0, keepdim=True)
            first = int(((p_cand - centroid).square().sum(dim=-1)).argmax().item())
            chosen_ix = [first]
            min_d2 = (p_cand - p_cand[first : first + 1]).square().sum(dim=-1)
            min_d2[first] = -1.0
            for _ in range(1, k_cap):
                best_pos = int(min_d2.argmax().item())
                if len(chosen_ix) >= 2 and float(min_d2[best_pos].item()) < min_sep_sq:
                    break
                chosen_ix.append(best_pos)
                d2_new = (p_cand - p_cand[best_pos : best_pos + 1]).square().sum(dim=-1)
                min_d2 = torch.minimum(min_d2, d2_new)
                min_d2[best_pos] = -1.0
            landmarks = p_cand[torch.tensor(chosen_ix, device=device, dtype=torch.long)]
        else:
            k_nodes = min(self.max_nodes, max(2, min(int(p_core.shape[0]), max(24, n_avail // 12))))
            sel_idx = _farthest_point_sample_indices(p_core, k=k_nodes)
            landmarks = p_core[sel_idx]  # [V, d_plan]
        v_cnt = int(landmarks.shape[0])

        pair_euclid = torch.cdist(landmarks, landmarks, p=2.0)
        if v_cnt >= 2:
            nn_dists = torch.where(
                torch.eye(v_cnt, device=device, dtype=torch.bool),
                torch.full_like(pair_euclid, float("inf")),
                pair_euclid,
            ).amin(dim=-1)
            finite_nn = nn_dists[torch.isfinite(nn_dists)]
            cell_rad = max(1.0e-4, float(finite_nn.median().item())) if finite_nn.numel() > 0 else 1.0e-2
        else:
            cell_rad = 1.0e-2

        # Filter single-step Noisy-TV jump spikes before tallying Voronoi cell crossings
        if n_avail >= 64:
            q92_step = float(torch.quantile(step_norms, 0.92).item())
            valid_tr = step_norms <= max(1.45 * q92_step, 1.60 * cell_rad, 1.0e-4)
            p0_tr = p0[valid_tr] if int(valid_tr.sum().item()) >= 16 else p0
            p1_tr = p1[valid_tr] if int(valid_tr.sum().item()) >= 16 else p1
        else:
            p0_tr = p0
            p1_tr = p1

        u_idx = torch.cdist(p0_tr, landmarks, p=2.0).argmin(dim=-1)
        v_idx = torch.cdist(p1_tr, landmarks, p=2.0).argmin(dim=-1)

        edge_counts = torch.zeros((v_cnt, v_cnt), device=device, dtype=torch.long)
        flat_uv = u_idx * v_cnt + v_idx
        edge_counts.view(-1).scatter_add_(
            0, flat_uv, torch.ones_like(flat_uv, dtype=torch.long)
        )
        if self.bidirectional_kinematic_edges:
            edge_counts = edge_counts + edge_counts.T

        min_edge_support = 2 if n_avail >= 900 else 1
        if self.midpoint_density_guard:
            max_edge_len = self.edge_radius_scale * cell_rad
        else:
            q90_step = float(torch.quantile(step_norms, 0.90).item()) if n_avail >= 4 else cell_rad
            max_edge_len = self.edge_radius_scale * max(cell_rad, q90_step)
        has_edge = (edge_counts >= min_edge_support) & (pair_euclid <= max_edge_len)
        if use_density_guard and bool(has_edge.any().item()):
            src_e, dst_e = torch.nonzero(has_edge, as_tuple=True)
            mid_pts = 0.5 * (landmarks[src_e] + landmarks[dst_e])
            d_mid = torch.cdist(mid_pts, p0, p=2.0)
            mid_knn = torch.topk(d_mid, k=k_dens, dim=-1, largest=False).values[:, -1]
            mid_ok = mid_knn <= core_knn_thresh
            filtered_edge = torch.zeros_like(has_edge)
            filtered_edge[src_e[mid_ok], dst_e[mid_ok]] = True
            has_edge = filtered_edge
        has_edge.fill_diagonal_(False)

        edge_weights = pair_euclid.clamp_min(1.0e-5) + (self.step_hop_penalty * cell_rad)
        step_adj = torch.where(
            has_edge,
            edge_weights,
            torch.full_like(pair_euclid, float("inf")),
        )
        adj = step_adj.clone()
        adj.fill_diagonal_(0.0)

        # Exact min-plus Bellman all-pairs geodesic shortest paths via O(ceil(log2(V))) squarings using IEEE inf
        dist = adj.clone()
        n_rounds = max(1, int(max(1, v_cnt - 1)).bit_length())
        for _ in range(n_rounds):
            dist = torch.minimum(dist, (dist.unsqueeze(2) + dist.unsqueeze(0)).amin(dim=1))

        self._landmarks = landmarks
        self._step_adj = step_adj
        self._orig_step_adj = step_adj.clone()
        self._dist_matrix = dist
        self._cell_radius = cell_rad
        self._num_valid_edges = int(has_edge.sum().item())
        self._total_severed_edges = 0
        self._refresh_f32_caches()

        reach_mask = (dist > 0.0) & torch.isfinite(dist)
        if bool(reach_mask.any().item()):
            geo_mean = float(dist[reach_mask].mean().item())
            euc_mean = max(1.0e-6, float(pair_euclid[reach_mask].mean().item()))
            stretch = geo_mean / euc_mean
        else:
            geo_mean = 0.0
            euc_mean = 0.0
            stretch = 1.0

        return HierarchicalSubgoalDiagnostics(
            num_graph_nodes=v_cnt,
            num_valid_edges=self._num_valid_edges,
            stitch_radius=cell_rad,
            mean_geodesic_cost=geo_mean,
            mean_euclidean_cost=euc_mean,
            detour_stretch_ratio=stretch,
            macro_world_persistence=self._macro_world_r2,
            ambient_nullspace_persistence_quenched=self._quenched_null_r2,
        )

    @torch.no_grad()
    def select_subgoal(
        self,
        z_curr: Tensor,
        z_goal: Tensor | None = None,
        *,
        goal_subspace_coord: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Select the barrier-bypassing lookahead subgoal in planned subspace coordinates `[B, d_plan]`."""
        if not self.is_built:
            raise RuntimeError("Call build_transition_graph(...) before select_subgoal(...).")
        if z_curr.ndim != 2:
            raise ValueError(f"z_curr must be 2D [B, D], got {tuple(z_curr.shape)}.")
        assert (
            self._u_plan is not None
            and self._landmarks is not None
            and self._step_adj is not None
            and self._dist_matrix is not None
        )
        caller_device = z_curr.device
        orig_dtype = z_curr.dtype if z_curr.dtype.is_floating_point else torch.float32
        plan_dev = self._u_plan.device
        if int(z_curr.shape[1]) != int(self._u_plan.shape[0]):
            raise ValueError(f"z_curr dim {z_curr.shape[1]} != planner ambient dim {self._u_plan.shape[0]}.")

        use_f64 = orig_dtype == torch.float64
        if not use_f64 and (self._u_plan_f32 is None or self._u_plan_f32.dtype != torch.float32):
            self._refresh_f32_caches()
        work_dt = torch.float64 if use_f64 else torch.float32
        u_plan_w = self._u_plan if use_f64 else self._u_plan_f32
        landmarks_w = self._landmarks if use_f64 else self._landmarks_f32
        step_adj_w = self._step_adj if use_f64 else self._step_adj_f32
        dist_mat_w = self._dist_matrix if use_f64 else self._dist_matrix_f32
        assert u_plan_w is not None and landmarks_w is not None and step_adj_w is not None and dist_mat_w is not None

        z_cw = z_curr.detach().to(device=plan_dev, dtype=work_dt)
        p_curr = z_cw @ u_plan_w

        if goal_subspace_coord is not None:
            if goal_subspace_coord.ndim != 2 or int(goal_subspace_coord.shape[1]) != int(u_plan_w.shape[1]):
                raise ValueError(
                    f"goal_subspace_coord must have shape [B_or_1, {u_plan_w.shape[1]}], got {tuple(goal_subspace_coord.shape)}."
                )
            p_goal = goal_subspace_coord.detach().to(device=plan_dev, dtype=work_dt)
        elif z_goal is not None:
            if z_goal.ndim != 2 or int(z_goal.shape[1]) != int(u_plan_w.shape[0]):
                raise ValueError(f"z_goal must be 2D [B_or_1, {u_plan_w.shape[0]}], got {tuple(z_goal.shape)}.")
            p_goal = z_goal.detach().to(device=plan_dev, dtype=work_dt) @ u_plan_w
        else:
            raise ValueError("Provide either z_goal or goal_subspace_coord to select_subgoal.")

        if p_goal.shape[0] == 1 and p_curr.shape[0] != 1:
            p_goal = p_goal.expand(p_curr.shape[0], -1)
        elif p_goal.shape[0] != p_curr.shape[0]:
            raise ValueError(
                f"Batch size mismatch between z_curr ({p_curr.shape[0]}) and goal ({p_goal.shape[0]})."
            )
        if int(p_curr.shape[0]) == 0:
            self.last_reachable_mask = torch.zeros((0,), device=caller_device, dtype=torch.bool)
            return (
                torch.zeros((0, int(u_plan_w.shape[1])), device=caller_device, dtype=orig_dtype),
                torch.zeros((0,), device=caller_device, dtype=orig_dtype),
            )

        direct_dist = (p_curr - p_goal).norm(dim=-1)
        snap_thresh = self.direct_snap_scale * self._cell_radius

        u_start = (p_curr.unsqueeze(1) - landmarks_w.unsqueeze(0)).square().sum(dim=-1).argmin(dim=-1)
        v_goal = (p_goal.unsqueeze(1) - landmarks_w.unsqueeze(0)).square().sum(dim=-1).argmin(dim=-1)

        best_geo_cost = dist_mat_w[u_start, v_goal]
        is_reachable = torch.isfinite(best_geo_cost)
        self.last_reachable_mask = is_reachable if caller_device == plan_dev else is_reachable.to(device=caller_device)

        if self._lookahead_table is None:
            self._refresh_f32_caches()
        assert self._lookahead_table is not None
        cur_nodes = self._lookahead_table[u_start, v_goal]
        wp_coord = landmarks_w[cur_nodes]
        same_or_adj_cell = is_reachable & (
            (u_start == v_goal)
            | ((direct_dist <= snap_thresh) & (best_geo_cost <= 1.40 * direct_dist + 0.50 * self._cell_radius))
        )
        if self.detour_stretch_snap is not None:
            same_or_adj_cell = same_or_adj_cell | (
                is_reachable & (best_geo_cost <= self.detour_stretch_snap * direct_dist + 0.35 * self._cell_radius)
            )
        # When unreachable (`~is_reachable`), hold at `p_curr` (safe non-tunneling halt) unless fallback is requested
        unreach_wp = p_goal if self.fallback_to_goal_when_disconnected else p_curr
        chosen = torch.where(
            ~is_reachable.unsqueeze(-1),
            unreach_wp,
            torch.where(same_or_adj_cell.unsqueeze(-1), p_goal, wp_coord),
        )
        out_cost = torch.where(same_or_adj_cell, direct_dist, best_geo_cost)
        return (
            chosen.to(device=caller_device, dtype=orig_dtype),
            out_cost.to(device=caller_device, dtype=orig_dtype),
        )

    @torch.no_grad()
    def _recompute_tropical_all_pairs(self) -> None:
        """Recompute all-pairs min-plus Bellman geodesic shortest paths in `O(ceil(log2(V)))` squarings."""
        assert self._step_adj is not None
        v_cnt = int(self._step_adj.shape[0])
        adj = self._step_adj.clone()
        adj.fill_diagonal_(0.0)
        dist = adj
        n_rounds = max(1, int(max(1, v_cnt - 1)).bit_length())
        for _ in range(n_rounds):
            dist = torch.minimum(dist, (dist.unsqueeze(2) + dist.unsqueeze(0)).amin(dim=1))
        self._dist_matrix = dist
        self._num_valid_edges = int(torch.isfinite(self._step_adj).sum().item())
        self._refresh_f32_caches()

    @torch.no_grad()
    def sever_edge_on_surprise(
        self,
        z_prev: Tensor,
        z_obs: Tensor,
        z_pred: Tensor,
        *,
        surprise_threshold: float = 0.05,
        bidirectional: bool | None = None,
    ) -> EdgeSurgeryDiagnostics:
        """Zero-gradient surprise-gated tropical Voronoi edge surgery (`v1.6.0`, Theorem 18 Part 3).

        Projects prediction innovation `z_obs - z_pred` strictly onto the active planning subspace
        `U_plan` (equal to `U_world` in `full_world`/`auto` without `U_ctc`, or `U_ctc` in
        `passive_object` mode, assigning exact `0` surprise to `ker W_H \\cap ker O_H` lighting/background
        shifts). Whenever max batch planning-subspace surprise `||(z_obs - z_pred) @ U_plan||^2 > surprise_threshold`,
        severs the attempted Voronoi transition edge(s) (`step_adj[u, v] = +inf`) and recomputes GPU
        min-plus shortest paths in `O(ceil(log2(V)))` squarings (`~1-9 ms` end-to-end with replanning,
        `0` gradient updates).
        """
        if not self.is_built:
            raise RuntimeError("Call build_transition_graph(...) before sever_edge_on_surprise(...).")
        if (
            z_prev.ndim != 2
            or int(z_prev.shape[0]) < 1
            or z_obs.shape != z_prev.shape
            or z_pred.shape != z_prev.shape
        ):
            raise ValueError(
                f"z_prev, z_obs, z_pred must have matching 2D [B >= 1, D] shapes, got "
                f"{tuple(z_prev.shape)}, {tuple(z_obs.shape)}, {tuple(z_pred.shape)}."
            )
        if not math.isfinite(float(surprise_threshold)) or float(surprise_threshold) < 0.0:
            raise ValueError(f"surprise_threshold must be finite and >= 0.0, got {surprise_threshold!r}.")
        assert (
            self._u_world is not None
            and self._u_plan is not None
            and self._landmarks is not None
            and self._step_adj is not None
        )
        plan_dev = self._u_plan.device
        if int(z_prev.shape[1]) != int(self._u_world.shape[0]):
            raise ValueError(f"Latent dim {z_prev.shape[1]} != planner ambient dim {self._u_world.shape[0]}.")

        zp64 = z_prev.detach().to(device=plan_dev, dtype=torch.float64)
        zo64 = z_obs.detach().to(device=plan_dev, dtype=torch.float64)
        zhat64 = z_pred.detach().to(device=plan_dev, dtype=torch.float64)
        if not bool((torch.isfinite(zp64).all() & torch.isfinite(zo64).all() & torch.isfinite(zhat64).all()).item()):
            raise ValueError("z_prev, z_obs, and z_pred must contain only finite values.")

        innov = zo64 - zhat64
        plan_innov = innov @ self._u_plan
        w_surp_per_row = plan_innov.square().sum(dim=-1)
        world_innov = innov @ self._u_world
        null_innov = innov - world_innov @ self._u_world.T
        null_surp_per_row = null_innov.square().sum(dim=-1)

        max_w_surp = float(w_surp_per_row.max().item())
        max_null_surp = float(null_surp_per_row.max().item())
        thresh = float(surprise_threshold)

        surprised_mask = w_surp_per_row > thresh
        if not bool(surprised_mask.any().item()):
            return EdgeSurgeryDiagnostics(
                triggered_surgery=False,
                severed_this_call=0,
                total_severed_edges=self._total_severed_edges,
                num_remaining_edges=self._num_valid_edges,
                world_surprise_sq=max_w_surp,
                nullspace_surprise_sq=max_null_surp,
                surprise_threshold=thresh,
            )

        sym = self.bidirectional_kinematic_edges if bidirectional is None else bool(bidirectional)
        p_prev = zp64[surprised_mask] @ self._u_plan
        p_pred = zhat64[surprised_mask] @ self._u_plan
        p_obs = zo64[surprised_mask] @ self._u_plan

        u_cells = torch.cdist(p_prev, self._landmarks, p=2.0).argmin(dim=-1)
        v_pred_cells = torch.cdist(p_pred, self._landmarks, p=2.0).argmin(dim=-1)
        severed_now = 0

        for row_i in range(int(p_prev.shape[0])):
            u_i = int(u_cells[row_i].item())
            v_i = int(v_pred_cells[row_i].item())
            dir_intended = p_pred[row_i] - p_prev[row_i]
            dir_norm = float(dir_intended.norm().item())

            targets: list[int] = []
            if v_i != u_i and bool(torch.isfinite(self._step_adj[u_i, v_i]).item()):
                targets.append(v_i)

            # Also sever any direct outgoing neighbor edge from u_i aligned with the blocked attempt cone
            # (handles mid-cell barrier collisions where p_pred stayed near Voronoi(u_i) or targeted a 2-hop waypoint)
            if dir_norm > 1.0e-6:
                nbr_mask = torch.isfinite(self._step_adj[u_i])
                nbr_idx = torch.nonzero(nbr_mask, as_tuple=False).reshape(-1)
                if nbr_idx.numel() > 0:
                    vecs = self._landmarks[nbr_idx] - self._landmarks[u_i : u_i + 1]
                    v_norms = vecs.norm(dim=-1).clamp_min(1.0e-9)
                    cos_sim = (vecs @ dir_intended) / (v_norms * dir_norm)
                    # Sever edges pointing into the blocked forward cone (>= cos(38 deg) ~ 0.788)
                    cone_hits = nbr_idx[cos_sim >= 0.788]
                    for ch in cone_hits.tolist():
                        if int(ch) not in targets:
                            targets.append(int(ch))
                    if not targets:
                        best_pos = int(cos_sim.argmax().item())
                        if float(cos_sim[best_pos].item()) > 0.25:
                            targets.append(int(nbr_idx[best_pos].item()))

            # Check midpoint proximity to blocked interface 0.5*(p_obs + p_pred) across any shortcut edge
            mid_barrier = 0.5 * (p_obs[row_i] + p_pred[row_i])
            for dst_j in targets:
                if bool(torch.isfinite(self._step_adj[u_i, dst_j]).item()):
                    self._step_adj[u_i, dst_j] = float("inf")
                    severed_now += 1
                if sym and bool(torch.isfinite(self._step_adj[dst_j, u_i]).item()):
                    self._step_adj[dst_j, u_i] = float("inf")
                    severed_now += 1

            # Guard parallel chord edges whose midpoint lies within 0.65 * cell_radius of the slammed barrier point
            finite_src, finite_dst = torch.nonzero(torch.isfinite(self._step_adj), as_tuple=True)
            if finite_src.numel() > 0 and dir_norm > 1.0e-6:
                e_mids = 0.5 * (self._landmarks[finite_src] + self._landmarks[finite_dst])
                e_vecs = self._landmarks[finite_dst] - self._landmarks[finite_src]
                e_norms = e_vecs.norm(dim=-1).clamp_min(1.0e-9)
                align_abs = ((e_vecs @ dir_intended).abs()) / (e_norms * dir_norm)
                close_bar = ((e_mids - mid_barrier.unsqueeze(0)).norm(dim=-1) <= 0.65 * self._cell_radius) & (
                    align_abs >= 0.70
                )
                if bool(close_bar.any().item()):
                    for s_k, d_k in zip(finite_src[close_bar].tolist(), finite_dst[close_bar].tolist()):
                        if bool(torch.isfinite(self._step_adj[s_k, d_k]).item()):
                            self._step_adj[s_k, d_k] = float("inf")
                            severed_now += 1
                        if sym and bool(torch.isfinite(self._step_adj[d_k, s_k]).item()):
                            self._step_adj[d_k, s_k] = float("inf")
                            severed_now += 1

        if severed_now > 0:
            self._total_severed_edges += severed_now
            self._recompute_tropical_all_pairs()

        return EdgeSurgeryDiagnostics(
            triggered_surgery=severed_now > 0,
            severed_this_call=severed_now,
            total_severed_edges=self._total_severed_edges,
            num_remaining_edges=self._num_valid_edges,
            world_surprise_sq=max_w_surp,
            nullspace_surprise_sq=max_null_surp,
            surprise_threshold=thresh,
        )

    @torch.no_grad()
    def route_subgoal_latent(
        self,
        z_curr: Tensor,
        z_goal: Tensor,
        *,
        check_finite: bool = True,
        subgoal_blend: float | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Lift the planned `select_subgoal` waypoint `[B, d_plan]` back into `U_world` latent space `[B, D]`.

        Projects `z_goal` strictly onto `U_world` (annihilating `ker W_H` background clutter) and replaces
        (or convexly guides via `subgoal_blend in [0, 1]`) its `U_plan` coordinates with `subgoal_coord`,
        returning `(z_subgoal_world [B, D], geo_cost [B])` for direct `O(1)` 1-step
        `PRAGReflowActionDistiller` conditioning (`v1.8.0`, Theorem 20 Part 1).
        """
        if not self.is_built:
            raise RuntimeError("Call build_transition_graph(...) before route_subgoal_latent(...).")
        if z_curr.ndim != 2 or z_goal.ndim != 2 or int(z_curr.shape[1]) != int(z_goal.shape[1]):
            raise ValueError(
                f"z_curr and z_goal must be 2D with matching feature dim, got {tuple(z_curr.shape)} and {tuple(z_goal.shape)}."
            )
        if subgoal_blend is not None and not (math.isfinite(subgoal_blend) and 0.0 <= float(subgoal_blend) <= 1.0):
            raise ValueError(f"subgoal_blend must lie in [0.0, 1.0], got {subgoal_blend!r}.")
        if check_finite and not bool((torch.isfinite(z_curr).all() & torch.isfinite(z_goal).all()).item()):
            raise ValueError("z_curr and z_goal must contain only finite values.")
        assert self._u_world is not None and self._u_plan is not None and self._landmarks is not None and self._dist_matrix is not None

        caller_dev = z_curr.device
        orig_dt = z_curr.dtype if z_curr.dtype.is_floating_point else torch.float32
        plan_dev = self._u_plan.device
        use_f64 = orig_dt == torch.float64
        if not use_f64 and (
            self._u_plan_f32 is None
            or self._u_plan_f32.dtype != torch.float32
            or self._lookahead_table is None
            or self._landmarks_norm2_f32 is None
        ):
            self._refresh_f32_caches()
        elif self._lookahead_table is None or self._landmarks_norm2 is None:
            self._refresh_f32_caches()
        work_dt = torch.float64 if use_f64 else torch.float32
        uw_w = self._u_world if use_f64 else self._u_world_f32
        up_w = self._u_plan if use_f64 else self._u_plan_f32
        lm_w = self._landmarks if use_f64 else self._landmarks_f32
        lm_n2 = self._landmarks_norm2 if use_f64 else self._landmarks_norm2_f32
        dm_w = self._dist_matrix if use_f64 else self._dist_matrix_f32
        assert (
            uw_w is not None
            and up_w is not None
            and lm_w is not None
            and lm_n2 is not None
            and dm_w is not None
            and self._lookahead_table is not None
        )

        bsz = int(z_curr.shape[0])
        zc_w = z_curr.detach().to(device=plan_dev, dtype=work_dt)
        zg_w = z_goal.detach().to(device=plan_dev, dtype=work_dt)
        if zg_w.shape[0] == 1 and bsz != 1:
            zg_w = zg_w.expand(bsz, -1)
        elif zg_w.shape[0] != bsz:
            raise ValueError(f"Batch size mismatch between z_curr ({bsz}) and z_goal ({zg_w.shape[0]}).")
        if bsz == 0:
            self.last_reachable_mask = torch.zeros((0,), device=caller_dev, dtype=torch.bool)
            return (
                torch.zeros((0, int(uw_w.shape[0])), device=caller_dev, dtype=orig_dt),
                torch.zeros((0,), device=caller_dev, dtype=orig_dt),
            )

        both_p = torch.cat([zc_w, zg_w], dim=0) @ up_w
        p_curr, p_goal = both_p.split(bsz, dim=0)
        both_nodes = (lm_n2.unsqueeze(0) - 2.0 * (both_p @ lm_w.T)).argmin(dim=-1)
        u_start, v_goal = both_nodes.split(bsz, dim=0)

        best_geo_cost = dm_w[u_start, v_goal]
        is_reachable = torch.isfinite(best_geo_cost)
        self.last_reachable_mask = is_reachable if caller_dev == plan_dev else is_reachable.to(device=caller_dev)

        wp_coord = lm_w[self._lookahead_table[u_start, v_goal]]
        direct_dist = (p_curr - p_goal).norm(dim=-1)
        snap_thresh = self.direct_snap_scale * self._cell_radius
        same_or_adj = is_reachable & (
            (u_start == v_goal)
            | ((direct_dist <= snap_thresh) & (best_geo_cost <= 1.40 * direct_dist + 0.50 * self._cell_radius))
        )
        if self.detour_stretch_snap is not None:
            same_or_adj = same_or_adj | (
                is_reachable & (best_geo_cost <= self.detour_stretch_snap * direct_dist + 0.35 * self._cell_radius)
            )
        unreach_wp = p_goal if self.fallback_to_goal_when_disconnected else p_curr
        sub_w = torch.where(
            ~is_reachable.unsqueeze(-1),
            unreach_wp,
            torch.where(same_or_adj.unsqueeze(-1), p_goal, wp_coord),
        )
        beta = float(self.subgoal_blend if subgoal_blend is None else subgoal_blend)
        if beta < 1.0:
            sub_w = (1.0 - beta) * p_goal + beta * sub_w
        geo_cost = torch.where(same_or_adj, direct_dist, best_geo_cost)

        if up_w.shape[1] == uw_w.shape[1] and self._u_ctc is None:
            z_subgoal_world = sub_w @ up_w.T
        else:
            zg_world = (zg_w @ uw_w) @ uw_w.T
            z_subgoal_world = zg_world + ((sub_w - p_goal) @ up_w.T)
        return (
            z_subgoal_world.to(device=caller_dev, dtype=orig_dt),
            geo_cost.to(device=caller_dev, dtype=orig_dt),
        )

    @torch.no_grad()
    def restore_original_edges(self) -> int:
        """Restore all severed Voronoi edges back to the initial `build_transition_graph` topology."""
        if not self.is_built or self._orig_step_adj is None:
            raise RuntimeError("Call build_transition_graph(...) before restore_original_edges(...).")
        restored = self._total_severed_edges
        self._step_adj = self._orig_step_adj.clone()
        self._total_severed_edges = 0
        self._recompute_tropical_all_pairs()
        return restored


def sample_hindsight_waypoint_indices(
    episode_ids: Tensor,
    batch_indices: Tensor,
    *,
    horizons: tuple[int, ...] = (3, 6, 12),
    terminal_prob: float = 0.25,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample within-episode multi-horizon hindsight waypoint indices `[B]` (`v1.8.0`, Theorem 20 Part 1).

    Given contiguous or sorted per-row `episode_ids [N]` and training `batch_indices [B]` in `[0, N - 1]`,
    finds each row's forward episode boundary `ep_end[b]` (`max {j >= i : episode_ids[j] == episode_ids[i]}`)
    without leaking across episode boundaries, and samples either a local macro-step horizon
    `min(i + h, ep_end[b])` (`h in horizons`) or `ep_end[b]` (with probability `terminal_prob`).
    """
    if episode_ids.ndim != 1 or int(episode_ids.numel()) < 1:
        raise ValueError(f"episode_ids must be 1D [N >= 1], got {tuple(episode_ids.shape)}.")
    if batch_indices.ndim != 1:
        raise ValueError(f"batch_indices must be 1D [B], got {tuple(batch_indices.shape)}.")
    if not horizons or any(int(h) < 1 for h in horizons):
        raise ValueError(f"horizons must contain integers >= 1, got {horizons!r}.")
    if not (math.isfinite(terminal_prob) and 0.0 <= float(terminal_prob) <= 1.0):
        raise ValueError(f"terminal_prob must lie in [0.0, 1.0], got {terminal_prob!r}.")

    dev = batch_indices.device
    n_tot = int(episode_ids.shape[0])
    bsz = int(batch_indices.shape[0])
    if bsz == 0:
        return (
            torch.zeros((0,), device=dev, dtype=torch.long),
            torch.zeros((0,), device=dev, dtype=torch.bool),
        )
    b_ix = batch_indices.to(dtype=torch.long)
    if bool(((b_ix < 0) | (b_ix >= n_tot)).any().item()):
        raise ValueError(f"batch_indices out of bounds for N={n_tot}.")

    ep_cpu = episode_ids.detach().to(device="cpu", dtype=torch.long)
    # Vectorized O(N) forward scan for contiguous episode end indices (handles reused episode IDs cleanly)
    change_pos = torch.nonzero(ep_cpu[:-1] != ep_cpu[1:], as_tuple=False).reshape(-1)
    seg_ends = torch.cat([change_pos, torch.tensor([n_tot - 1], dtype=torch.long)], dim=0)
    seg_starts = torch.cat([torch.tensor([0], dtype=torch.long), change_pos + 1], dim=0)
    seg_lens = seg_ends - seg_starts + 1
    ep_end_all = torch.repeat_interleave(seg_ends, seg_lens).to(device=dev)
    ep_end = ep_end_all[b_ix]

    h_choices = torch.tensor([int(h) for h in horizons], device="cpu", dtype=torch.long)
    pick_h = torch.randint(0, int(h_choices.numel()), (bsz,), generator=generator, device="cpu")
    deltas = h_choices[pick_h].to(device=dev)
    use_term = torch.rand((bsz,), generator=generator, device="cpu").to(device=dev) < float(terminal_prob)
    local_wp = torch.minimum(b_ix + deltas, ep_end)
    wp_idx = torch.where(use_term, ep_end, local_wp)
    is_term = wp_idx == ep_end
    return wp_idx, is_term


class HierarchicalPRAGReflowPlanner(nn.Module):
    """Voronoi-Subgoal-Routed 1-Step `PRAG`-Reflow Controller (`v1.8.0`, Theorem 20 Part 1).

    Couples a macro-level `HierarchicalGramianPlanner` (Voronoi transition-witnessed geodesic subgoal
    graph inside `U_world`) directly to a 1-step `PRAGReflowActionDistiller` reflex policy, solving
    multi-stage interlocking causal tasks (`button unlock -> drawer/window -> object -> relock`) in
    `O(1)` single-pass network latency (`~3 ms` on GPU, zero online MPC rollouts).
    """

    def __init__(
        self,
        planner: HierarchicalGramianPlanner,
        reflow: Any,
    ) -> None:
        super().__init__()
        self.planner = planner
        self.reflow = reflow

    def project_world(self, z: Tensor) -> Tensor:
        """Project `z [B, D]` onto `planner._u_world` when built."""
        if not self.planner.is_built or self.planner._u_world is None:
            return z
        orig_dt = z.dtype if z.dtype.is_floating_point else torch.float32
        uw = self.planner._u_world.to(device=z.device, dtype=torch.float64 if orig_dt == torch.float64 else torch.float32)
        zw = z.to(dtype=uw.dtype)
        return ((zw @ uw) @ uw.T).to(dtype=orig_dt)

    def compose_goal_conditioning(
        self,
        z_curr: Tensor,
        z_target: Tensor,
        *,
        extra_context: Tensor | None = None,
    ) -> Tensor:
        """Compose `[P_world(z_curr), P_world(z_target), P_world(z_target) - P_world(z_curr), extra_context]`."""
        if z_curr.ndim != 2 or z_target.ndim != 2 or int(z_curr.shape[1]) != int(z_target.shape[1]):
            raise ValueError(
                f"z_curr and z_target must have matching 2D feature dims, got {tuple(z_curr.shape)} vs {tuple(z_target.shape)}."
            )
        z0_w = self.project_world(z_curr)
        zg_in = z_target.expand(z_curr.shape[0], -1) if (z_target.shape[0] == 1 and z_curr.shape[0] != 1) else z_target
        if int(zg_in.shape[0]) != int(z_curr.shape[0]):
            raise ValueError(
                f"Batch size mismatch between z_curr ({z_curr.shape[0]}) and z_target ({z_target.shape[0]})."
            )
        zg_w = self.project_world(zg_in)
        parts = [z0_w, zg_w, zg_w - z0_w]
        if extra_context is not None:
            if extra_context.ndim != 2 or int(extra_context.shape[0]) != int(z_curr.shape[0]):
                raise ValueError(
                    f"extra_context must have shape [{z_curr.shape[0]}, C_ext], got {tuple(extra_context.shape)}."
                )
            parts.append(extra_context.to(device=z_curr.device, dtype=z0_w.dtype))
        return torch.cat(parts, dim=-1)

    @torch.no_grad()
    def predict_one_step(
        self,
        z_curr: Tensor,
        z_goal: Tensor,
        *,
        extra_context: Tensor | None = None,
        anchor_index: int = 0,
        anchor_override: Tensor | None = None,
        clamp_range: tuple[float, float] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Route `z_goal` to reachable `U_world` Voronoi subgoal and execute 1-step Reflow (`O(1)`)."""
        if int(z_curr.shape[0]) == 0:
            orig_dt = z_curr.dtype if z_curr.dtype.is_floating_point else torch.float32
            empty_c = self.compose_goal_conditioning(z_curr, z_goal, extra_context=extra_context)
            empty_a = self.reflow.predict_one_step(
                empty_c,
                anchor_index=anchor_index,
                anchor_override=anchor_override,
                clamp_range=clamp_range,
            )
            return (
                empty_a,
                torch.zeros_like(z_curr, dtype=orig_dt),
                torch.zeros((0,), device=z_curr.device, dtype=orig_dt),
            )
        if self.planner.is_built:
            z_sub_w, geo_cost = self.planner.route_subgoal_latent(z_curr, z_goal)
        else:
            zg_exp = z_goal.expand(z_curr.shape[0], -1) if (z_goal.shape[0] == 1 and z_curr.shape[0] != 1) else z_goal
            z_sub_w = self.project_world(zg_exp)
            geo_cost = (z_sub_w - z_curr).norm(dim=-1)
        cond = self.compose_goal_conditioning(z_curr, z_sub_w, extra_context=extra_context)
        act_chunk = self.reflow.predict_one_step(
            cond,
            anchor_index=anchor_index,
            anchor_override=anchor_override,
            clamp_range=clamp_range,
        )
        return act_chunk, z_sub_w, geo_cost


@torch.no_grad()
def compute_mechanism_guided_subgoal(
    planner: HierarchicalGramianPlanner,
    z_curr: Tensor,
    z_goal: Tensor,
    *,
    u_mech: Tensor | None = None,
    max_blend: float = 0.55,
    min_blend: float = 0.0,
    snap_radius_scale: float = 0.75,
    full_blend_radius_scale: float = 1.85,
    orth_gate_scale: float = 1.15,
    check_finite: bool = True,
) -> tuple[Tensor, Tensor]:
    """Closed-loop mechanism-progress Voronoi subgoal router (`v1.9.0`, Theorem 21 Part 1a).

    Eliminates open-loop wall-clock step timers (`call_idx < T_cut`) that fail whenever visual
    distractors delay an intermediate stage: computes active-mechanism residual distance
    `d_mech = ||(z_goal - z_curr) @ U_mech||` strictly inside `U_mech` (where animated Corner-TV
    flicker in `ker(U_mech^T)` cancels identically), modulates Voronoi subgoal blend `beta(d_mech)`
    smoothly from `max_blend` (far from terminal mechanism configuration) down to `min_blend`
    (once `d_mech <= snap_radius_scale * cell_radius`), and gates orthogonal non-mechanism delta by
    `gamma_orth = 1 / (1 + (d_mech / (orth_gate_scale * cell_radius))^2)`.

    Returns `(z_subgoal [B, D], d_mech [B])`.
    """
    if z_curr.ndim != 2 or z_goal.ndim != 2 or int(z_curr.shape[1]) != int(z_goal.shape[1]):
        raise ValueError(
            f"z_curr and z_goal must have matching 2D shapes, got {tuple(z_curr.shape)} vs {tuple(z_goal.shape)}."
        )
    if not (math.isfinite(max_blend) and math.isfinite(min_blend) and 0.0 <= min_blend <= max_blend <= 1.0):
        raise ValueError(
            f"Require 0.0 <= min_blend ({min_blend}) <= max_blend ({max_blend}) <= 1.0."
        )
    if not (
        math.isfinite(snap_radius_scale)
        and math.isfinite(full_blend_radius_scale)
        and 0.0 <= snap_radius_scale < full_blend_radius_scale
    ):
        raise ValueError("Require 0.0 <= snap_radius_scale < full_blend_radius_scale.")
    if not (math.isfinite(orth_gate_scale) and orth_gate_scale > 0.0):
        raise ValueError(f"orth_gate_scale must be > 0, got {orth_gate_scale!r}.")

    bsz = int(z_curr.shape[0])
    orig_dt = z_curr.dtype if z_curr.dtype.is_floating_point else torch.float32
    zg_exp = z_goal.expand(bsz, -1) if (z_goal.shape[0] == 1 and bsz != 1) else z_goal
    if int(zg_exp.shape[0]) != bsz:
        raise ValueError(f"Batch size mismatch between z_curr ({bsz}) and z_goal ({z_goal.shape[0]}).")
    if bsz == 0:
        return (
            torch.zeros_like(z_curr, dtype=orig_dt),
            torch.zeros((0,), device=z_curr.device, dtype=orig_dt),
        )
    if not planner.is_built:
        d_raw = (zg_exp.to(dtype=torch.float32) - z_curr.to(dtype=torch.float32)).norm(dim=-1)
        return zg_exp.to(dtype=orig_dt), d_raw.to(dtype=orig_dt)

    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    d_lat = int(z_curr.shape[1])
    z0_raw = z_curr.to(dtype=work_dt)
    zg_raw = zg_exp.to(device=z_curr.device, dtype=work_dt)

    if planner._u_world is not None:
        uw_pl = planner._u_world.to(device=z_curr.device, dtype=work_dt)
        z0_w = (z0_raw @ uw_pl) @ uw_pl.T
        zg_w = (zg_raw @ uw_pl) @ uw_pl.T
    else:
        z0_w = z0_raw
        zg_w = zg_raw

    if u_mech is not None:
        if u_mech.ndim != 2 or int(u_mech.shape[0]) != d_lat or int(u_mech.shape[1]) < 1:
            raise ValueError(f"u_mech must have shape [{d_lat}, d_mech >= 1], got {tuple(u_mech.shape)}.")
        u_m_in = u_mech.to(device=z_curr.device, dtype=work_dt)
        if planner._u_world is not None:
            uw_pl = planner._u_world.to(device=z_curr.device, dtype=work_dt)
            u_m_in = (uw_pl @ (uw_pl.T @ u_m_in))
        q_m, r_m = torch.linalg.qr(u_m_in, mode="reduced")
        keep_cols = torch.diagonal(r_m).abs() > 1.0e-7
        u_m = q_m[:, keep_cols] if bool(keep_cols.any().item()) else q_m[:, :1]
    else:
        assert planner._u_plan is not None
        u_m = planner._u_plan.to(device=z_curr.device, dtype=work_dt)

    cell_r = max(1.0e-4, float(planner._cell_radius))

    sub_full, geo_cost = planner.route_subgoal_latent(z0_w, zg_w, check_finite=check_finite, subgoal_blend=1.0)
    mech_diff = (zg_w - z0_w) @ u_m
    d_mech = mech_diff.norm(dim=-1, keepdim=True)
    geo_c = geo_cost.to(device=z_curr.device, dtype=work_dt).unsqueeze(-1)
    unreach = ~torch.isfinite(geo_c)
    geo_c_safe = torch.where(unreach, d_mech, geo_c)
    # Include geodesic stretch so relocked-button detours (d_mech_button == 0, geo_cost > d_mech) keep guiding!
    d_eff = torch.maximum(d_mech, geo_c_safe)

    r_lo = float(snap_radius_scale) * cell_r
    r_hi = float(full_blend_radius_scale) * cell_r
    prog = ((d_eff - r_lo) / max(1.0e-6, r_hi - r_lo)).clamp(0.0, 1.0)
    beta_vec = float(min_blend) + (float(max_blend) - float(min_blend)) * prog

    sub_blended = (1.0 - beta_vec) * zg_w + beta_vec * sub_full
    gamma_orth = 1.0 / (1.0 + (d_eff / (float(orth_gate_scale) * cell_r)).square())
    orth_delta = (zg_w - z0_w) - (mech_diff @ u_m.T)
    p_mech = u_m @ u_m.T
    mech_target = z0_w + ((sub_blended - z0_w) @ p_mech)
    guided = mech_target + gamma_orth * orth_delta
    if not planner.fallback_to_goal_when_disconnected and bool(unreach.any().item()):
        guided = torch.where(unreach, z0_w, guided)
    return guided.to(dtype=orig_dt), d_mech.squeeze(-1).to(dtype=orig_dt)
