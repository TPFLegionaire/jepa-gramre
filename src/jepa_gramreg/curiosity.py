"""Gramian Curiosity (`v0.7.0` + `v0.8.0` Auto-Rank & Ambient-Frame Hardening): Noisy-TV-immune
intrinsic motivation and online active exploration for JEPA world models via Controllability-Gramian
subspace projection (Lean 4.36.0 Theorems 10 & 11).

Projects ensemble epistemic disagreement (`Var_k[f_k(s_t, a_t)]`), linear elliptical leverage, and
kernel state-visitation novelty strictly onto the Procrustes-anchored Controllability-Gramian basis
`U_ctrl` (explicit or automatically rank-inferred via `subspace_dim=None`), while storing historical
visitations in raw ambient coordinates so online `U_ctrl` basis updates re-project without drift.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from jepa_gramreg.numerics import no_tf32_float64_context
from jepa_gramreg.subspace_flow import ProcrustesSubspaceAnchor


@dataclass(frozen=True)
class GramianCuriosityDiagnostics:
    """Structured telemetry emitted by `GramianCuriosityExplorer`."""

    ensemble_loss: float
    mean_intrinsic_reward: float
    mean_epistemic_disagreement: float
    mean_elliptical_novelty: float
    nullspace_energy_rejected: float
    procrustes_drift_frob: float
    subspace_dim: int
    ambient_dim: int


def gramian_curiosity_reward(
    z_next_pred: Tensor,
    z_next: Tensor,
    u_basis: Tensor,
    *,
    return_rejected_energy: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Compute Controllability-Gramian-projected prediction-surprise intrinsic reward `[B]`.

    Realizes Theorem 10 (`lean/CuriosityStatement.lean`):
        R_Gram(z_hat, z_{t+1}) = || U_ctrl^T (z_hat - z_{t+1}) ||_2^2
    while rejecting uncontrollable `ker W_H` distractor innovations:
        E_rejected = || (I - U_ctrl U_ctrl^T) (z_hat - z_{t+1}) ||_2^2.
    """
    with torch.amp.autocast(device_type=z_next.device.type, enabled=False):
        diff = z_next_pred.to(dtype=torch.float32) - z_next.to(dtype=torch.float32)
        ub = u_basis.to(device=diff.device, dtype=torch.float32)
        proj_diff = diff @ ub  # [..., d]
        ctrl_surprise = (proj_diff ** 2).sum(dim=-1)
        if not return_rejected_energy:
            return ctrl_surprise
        perp_diff = diff - (proj_diff @ ub.T)
        rejected = (perp_diff ** 2).sum(dim=-1)
        return ctrl_surprise, rejected


class GramianCuriosityExplorer(nn.Module):
    """Active online JEPA world-model explorer operating strictly inside `U_ctrl`.

    Supports explicit `subspace_dim: int` or automatic `subspace_dim=None` rank inference from the
    Marchenko-Pastur SNR-Gramian (Theorem 11). Stores visited states in raw ambient space and
    lazily re-projects whenever `anchor.u_basis` rotates online.
    """

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        subspace_dim: int | None = None,
        *,
        max_subspace_dim: int | None = None,
        num_heads: int = 4,
        hidden_dim: int = 64,
        epistemic_weight: float = 1.0,
        novelty_weight: float = 1.0,
        novelty_prior_ridge: float = 1.0,
        aleatoric_studentization: bool = True,
        memory_capacity: int = 512,
        kernel_bandwidth: float = 0.55,
        horizon: int = 5,
        ema_momentum: float = 0.20,
        ridge: float = 1.0e-3,
    ) -> None:
        super().__init__()
        if num_heads < 2:
            raise ValueError(f"num_heads={num_heads} must be >= 2 to measure epistemic disagreement.")
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.num_heads = int(num_heads)
        self.epistemic_weight = float(epistemic_weight)
        self.novelty_weight = float(novelty_weight)
        self.novelty_prior_ridge = float(novelty_prior_ridge)
        self.aleatoric_studentization = bool(aleatoric_studentization)
        self.memory_capacity = int(memory_capacity)
        self.kernel_bandwidth = float(kernel_bandwidth)

        cap_default = (
            None
            if subspace_dim is not None
            else (
                max_subspace_dim
                if max_subspace_dim is not None
                else min(self.latent_dim, max(8, 2 * self.action_dim + 2))
            )
        )
        self.anchor = ProcrustesSubspaceAnchor(
            ambient_dim=self.latent_dim,
            subspace_dim=subspace_dim,
            max_subspace_dim=cap_default,
            horizon=horizon,
            ema_momentum=ema_momentum,
            ridge=ridge,
        )
        self._cap_dim = self.anchor.max_subspace_dim
        self._max_feat_dim = self._cap_dim + 1

        in_dim = self._cap_dim + self.action_dim
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, self._cap_dim),
                )
                for _ in range(self.num_heads)
            ]
        )
        self.aleatoric_head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self._cap_dim),
            nn.Softplus(),
        )

        self.register_buffer("s_mean", torch.zeros(1, self._cap_dim, dtype=torch.float32))
        self.register_buffer("s_std", torch.ones(1, self._cap_dim, dtype=torch.float32))
        self.register_buffer("stats_initialized", torch.tensor(False, dtype=torch.bool))
        self.register_buffer(
            "visitation_gram",
            self.novelty_prior_ridge * torch.eye(self._max_feat_dim, dtype=torch.float64),
        )
        self.register_buffer(
            "visitation_inv",
            torch.eye(self._max_feat_dim, dtype=torch.float32) / float(self.novelty_prior_ridge + 0.08),
        )
        self.register_buffer("visitation_samples", torch.tensor(0.0, dtype=torch.float64))
        # Ambient-frame visitation ring (Theorem 11 Part 3): stores raw ambient z_t [M, D] so online
        # updates to anchor.u_basis never mix stale pre-rotation subspace coordinates with new queries.
        self.register_buffer(
            "visited_ambient_ring",
            torch.zeros(self.memory_capacity, self.latent_dim, dtype=torch.float32),
        )
        self.register_buffer("visited_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("visited_ptr", torch.tensor(0, dtype=torch.long))
        self._cached_n_vis: int = 0
        self._synced_basis_version: int = -1

    @property
    def subspace_dim(self) -> int:
        return self.anchor.subspace_dim

    @property
    def feat_dim(self) -> int:
        return self.subspace_dim + 1

    def _pad_to_cap(self, x: Tensor) -> Tensor:
        rem = self._cap_dim - x.shape[-1]
        return x if rem == 0 else F.pad(x, (0, rem))

    @torch.no_grad()
    def reset_visitation_memory(self) -> None:
        """Reset controllable elliptical & kernel visitation memory back to the unvisited prior."""
        self.visitation_gram.copy_(
            self.novelty_prior_ridge
            * torch.eye(self._max_feat_dim, device=self.visitation_gram.device, dtype=torch.float64)
        )
        self.visitation_inv.copy_(
            torch.eye(self._max_feat_dim, device=self.visitation_inv.device, dtype=torch.float32)
            / float(self.novelty_prior_ridge + 0.08)
        )
        self.visitation_samples.zero_()
        self.visited_ambient_ring.zero_()
        self.visited_count.zero_()
        self.visited_ptr.zero_()
        self._cached_n_vis = 0
        self._synced_basis_version = self.anchor.basis_version

    def _normalize_subspace(self, s_sub: Tensor) -> Tensor:
        d_cur = self.subspace_dim
        mu = self.s_mean[:, :d_cur].to(device=s_sub.device, dtype=torch.float32)
        sd = self.s_std[:, :d_cur].to(device=s_sub.device, dtype=torch.float32)
        return (s_sub.to(dtype=torch.float32) - mu) / torch.clamp(sd, min=1.0e-3)

    def _affine_features(self, s_sub: Tensor) -> Tensor:
        sn = self._normalize_subspace(s_sub)
        ones = torch.ones((sn.shape[0], 1), device=sn.device, dtype=sn.dtype)
        return torch.cat([sn, ones], dim=-1)

    @torch.no_grad()
    def reproject_visitation_memory(self) -> None:
        """Rebuild `s_mean`, `s_std`, and `visitation_inv` in the current `anchor.u_basis` frame."""
        d_cur = self.subspace_dim
        fd = self.feat_dim
        n_vis = self._cached_n_vis
        dev = self.visitation_gram.device
        if n_vis == 0:
            self.visitation_gram[:fd, :fd].copy_(
                self.novelty_prior_ridge * torch.eye(fd, device=dev, dtype=torch.float64)
            )
            self.visitation_inv[:fd, :fd].copy_(
                torch.eye(fd, device=dev, dtype=torch.float32) / float(self.novelty_prior_ridge + 0.08)
            )
            self._synced_basis_version = self.anchor.basis_version
            return

        s_hist = self.anchor.project(self.visited_ambient_ring[:n_vis])  # [n_vis, d_cur]
        if n_vis >= 2:
            self.s_mean[:, :d_cur].copy_(s_hist.mean(dim=0, keepdim=True))
            self.s_std[:, :d_cur].copy_(torch.clamp(s_hist.std(dim=0, unbiased=False, keepdim=True), min=1.0e-2))
            self.stats_initialized.fill_(True)

        with no_tf32_float64_context():
            phi = self._affine_features(s_hist).to(dtype=torch.float64)  # [n_vis, fd]
            prior = self.novelty_prior_ridge * torch.eye(fd, device=dev, dtype=torch.float64)
            gram_cur = prior + (phi.T @ phi)
            self.visitation_gram[:fd, :fd].copy_(gram_cur)
            self.visitation_samples.fill_(float(n_vis))
            g_avg = (gram_cur / float(max(1, n_vis))) + (0.08 * torch.eye(fd, device=dev, dtype=torch.float64))
            self.visitation_inv[:fd, :fd].copy_(torch.linalg.inv(g_avg).to(dtype=torch.float32))
        self._synced_basis_version = self.anchor.basis_version

    def _ensure_basis_synced(self) -> None:
        if self._synced_basis_version != self.anchor.basis_version:
            self.reproject_visitation_memory()

    @torch.no_grad()
    def subspace_elliptical_novelty(self, s_sub: Tensor) -> Tensor:
        """Evaluate sample-rate-normalized elliptical Mahalanobis leverage + local RBF density novelty `[...,]`."""
        self._ensure_basis_synced()
        d_cur = self.subspace_dim
        fd = self.feat_dim
        orig_shape = s_sub.shape[:-1]
        s_flat = s_sub.reshape(-1, d_cur).to(dtype=torch.float32)
        phi = self._affine_features(s_flat)  # [N, d+1]
        g_inv = self.visitation_inv[:fd, :fd].to(device=phi.device, dtype=torch.float32)
        ellip = ((phi @ g_inv) * phi).sum(dim=-1) / float(fd)

        n_vis = self._cached_n_vis
        if n_vis == 0:
            kde_nov = torch.ones_like(ellip)
        else:
            mem_s = self.anchor.project(self.visited_ambient_ring[:n_vis].to(device=s_flat.device))
            mem = self._normalize_subspace(mem_s)  # [M_v, d]
            q_n = self._normalize_subspace(s_flat)  # [N, d]
            d2 = torch.cdist(q_n, mem, p=2.0).pow(2) / float(d_cur)  # [N, M_v]
            k_sim = torch.exp(-d2 / (2.0 * (self.kernel_bandwidth ** 2)))
            top_k = min(8, n_vis)
            local_density = torch.topk(k_sim, k=top_k, dim=-1, largest=True).values.mean(dim=-1)
            kde_nov = 1.0 - local_density

        return (0.35 * ellip + kde_nov).reshape(orig_shape)

    @torch.no_grad()
    def _record_visitation(self, z_or_s: Tensor) -> None:
        """Record visited points in raw ambient coordinates (accepts `[..., D]` ambient or `[..., d]` subspace)."""
        self._ensure_basis_synced()
        d_cur = self.subspace_dim
        fd = self.feat_dim
        last_d = int(z_or_s.shape[-1])
        if last_d == self.latent_dim:
            z_flat = z_or_s.reshape(-1, self.latent_dim).detach().to(dtype=torch.float32)
            s_flat = self.anchor.project(z_flat)
        elif last_d == d_cur:
            s_flat = z_or_s.reshape(-1, d_cur).detach().to(dtype=torch.float32)
            z_flat = self.anchor.lift(s_flat)
        else:
            raise ValueError(
                f"Expected ambient dim {self.latent_dim} or subspace dim {d_cur}, got {last_d}."
            )

        with no_tf32_float64_context():
            phi = self._affine_features(s_flat).to(dtype=torch.float64)
            self.visitation_gram[:fd, :fd].add_(phi.T @ phi)
            self.visitation_samples.add_(float(s_flat.shape[0]))
            denom_n = max(1.0, float(self.visitation_samples.item()))
            g_avg = (self.visitation_gram[:fd, :fd] / denom_n) + (
                0.08 * torch.eye(fd, device=self.visitation_gram.device, dtype=torch.float64)
            )
            self.visitation_inv[:fd, :fd].copy_(torch.linalg.inv(g_avg).to(dtype=torch.float32))

        cap = self.memory_capacity
        cur_cnt = self._cached_n_vis
        max_chunk = cap if cur_cnt < cap else max(64, cap // 4)
        if z_flat.shape[0] > max_chunk:
            stride = max(1, z_flat.shape[0] // max_chunk)
            pts = z_flat[::stride][:max_chunk]
        else:
            pts = z_flat
        n_add = int(pts.shape[0])
        ptr = int(self.visited_ptr.item())
        if ptr + n_add <= cap:
            self.visited_ambient_ring[ptr : ptr + n_add].copy_(pts.to(device=self.visited_ambient_ring.device))
        else:
            first = cap - ptr
            self.visited_ambient_ring[ptr:cap].copy_(pts[:first].to(device=self.visited_ambient_ring.device))
            rem = n_add - first
            self.visited_ambient_ring[:rem].copy_(pts[first : first + rem].to(device=self.visited_ambient_ring.device))
        self.visited_ptr.fill_((ptr + n_add) % cap)
        new_cnt = min(cap, cur_cnt + n_add)
        self.visited_count.fill_(new_cnt)
        self._cached_n_vis = new_cnt

    def _ensemble_predict_delta(self, s_t: Tensor, a_t: Tensor) -> Tensor:
        """Predict `[K, B, d]` controllable increments across all `K` ensemble heads."""
        d_cur = self.subspace_dim
        s_norm_pad = self._pad_to_cap(self._normalize_subspace(s_t))
        inp = torch.cat([s_norm_pad, a_t.to(dtype=torch.float32)], dim=-1)
        preds = [head(inp)[:, :d_cur] for head in self.heads]
        return torch.stack(preds, dim=0)

    def _epistemic_information_gain(self, s_t: Tensor, a_t: Tensor, preds_k: Tensor) -> Tensor:
        """Compute heteroscedastic-studentized Shannon epistemic information gain `[B]` inside `U_ctrl`."""
        epist_var = preds_k.var(dim=0, unbiased=False)  # [B, d]
        if not self.aleatoric_studentization:
            return epist_var.sum(dim=-1)
        d_cur = self.subspace_dim
        s_norm_pad = self._pad_to_cap(self._normalize_subspace(s_t))
        inp = torch.cat([s_norm_pad, a_t.to(dtype=torch.float32)], dim=-1)
        aleatoric_var = self.aleatoric_head(inp)[:, :d_cur]  # [B, d] >= 0
        info_gain = 0.5 * torch.log1p(epist_var / (aleatoric_var + 1.0e-3))
        return info_gain.sum(dim=-1)

    def observe_and_update(
        self,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        update_subspace: bool = True,
        include_bilinear_actions: bool = False,
        record_visitation: bool = True,
        bootstrap_prob: float = 0.75,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, GramianCuriosityDiagnostics]:
        """Update Procrustes `U_ctrl`, record controllable visitation, and compute ensemble loss."""
        if update_subspace:
            self.anchor.update_from_transitions(
                z_t.detach(),
                a_t.detach(),
                z_next.detach(),
                include_bilinear_actions=include_bilinear_actions,
            )
            self._ensure_basis_synced()

        d_cur = self.subspace_dim
        with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
            z0 = z_t.to(dtype=torch.float32).detach()
            z1 = z_next.to(dtype=torch.float32).detach()
            u0 = a_t.to(dtype=torch.float32).detach()

            s0 = self.anchor.project(z0)
            s1 = self.anchor.project(z1)
            target_delta = s1 - s0

            with torch.no_grad():
                b_mu = s0.mean(dim=0, keepdim=True)
                b_sd = torch.clamp(s0.std(dim=0, unbiased=False, keepdim=True), min=1.0e-2)
                if not bool(self.stats_initialized.item()):
                    self.s_mean[:, :d_cur].copy_(b_mu)
                    self.s_std[:, :d_cur].copy_(b_sd)
                    self.stats_initialized.fill_(True)
                else:
                    self.s_mean[:, :d_cur].lerp_(b_mu, 0.15)
                    self.s_std[:, :d_cur].lerp_(b_sd, 0.15)

            preds_k = self._ensemble_predict_delta(s0, u0)  # [K, B, d]
            bsz = z0.shape[0]
            if bsz >= 4 and bootstrap_prob < 1.0:
                masks = (
                    torch.rand((self.num_heads, bsz, 1), generator=generator, device=z0.device) < bootstrap_prob
                ).to(dtype=torch.float32)
                masks = torch.where(masks.sum(dim=1, keepdim=True) < 1.0, torch.ones_like(masks), masks)
            else:
                masks = torch.ones((self.num_heads, bsz, 1), device=z0.device, dtype=torch.float32)

            sq_err = (preds_k - target_delta.unsqueeze(0)) ** 2  # [K, B, d]
            ens_loss = (masks * sq_err).sum() / torch.clamp(masks.sum() * float(d_cur), min=1.0)
            inp_al = torch.cat([self._pad_to_cap(self._normalize_subspace(s0)), u0], dim=-1)
            mean_sq_err = (preds_k.mean(dim=0).detach() - target_delta) ** 2
            aleatoric_loss = torch.mean((self.aleatoric_head(inp_al)[:, :d_cur] - mean_sq_err) ** 2)
            loss = ens_loss + 0.5 * aleatoric_loss

            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            with torch.no_grad():
                mean_delta = preds_k.mean(dim=0)
                z_next_pred = z0 + self.anchor.lift(mean_delta)
                ctrl_surp, rej_null = gramian_curiosity_reward(
                    z_next_pred, z1, self.anchor.u_basis, return_rejected_energy=True
                )
                epist = preds_k.var(dim=0, unbiased=False).sum(dim=-1)
                nov = self.subspace_elliptical_novelty(s1)
                total_intr = self.epistemic_weight * (ctrl_surp + epist) + self.novelty_weight * nov
                if record_visitation:
                    self._record_visitation(z0)
                    self._record_visitation(z1)

        diag = GramianCuriosityDiagnostics(
            ensemble_loss=float(loss.detach().item()),
            mean_intrinsic_reward=float(total_intr.mean().item()),
            mean_epistemic_disagreement=float(epist.mean().item()),
            mean_elliptical_novelty=float(nov.mean().item()),
            nullspace_energy_rejected=float(rej_null.mean().item()),
            procrustes_drift_frob=self.anchor.last_drift_frob,
            subspace_dim=d_cur,
            ambient_dim=self.latent_dim,
        )
        return loss, diag

    @torch.no_grad()
    def intrinsic_reward(self, z_t: Tensor, a_t: Tensor, z_next: Tensor) -> Tensor:
        """Compute retrospective Noisy-TV-immune intrinsic reward `[B]` on realized transitions."""
        with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
            z0 = z_t.to(dtype=torch.float32)
            z1 = z_next.to(dtype=torch.float32)
            u0 = a_t.to(dtype=torch.float32)
            s0 = self.anchor.project(z0)
            s1 = self.anchor.project(z1)
            preds_k = self._ensemble_predict_delta(s0, u0)
            mean_delta = preds_k.mean(dim=0)
            pred_err = ((mean_delta - (s1 - s0)) ** 2).sum(dim=-1)
            epist = preds_k.var(dim=0, unbiased=False).sum(dim=-1)
            nov = self.subspace_elliptical_novelty(s1)
            return self.epistemic_weight * (pred_err + epist) + self.novelty_weight * nov

    @torch.no_grad()
    def score_candidate_actions(self, z_t: Tensor, candidate_actions: Tensor) -> Tensor:
        """Score prospective candidate actions `[B, M, m]` or multi-step plans `[B, M, H, m]` -> `[B, M]`."""
        self._ensure_basis_synced()
        d_cur = self.subspace_dim
        with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
            z0 = z_t.to(dtype=torch.float32)
            s_cur = self.anchor.project(z0)  # [B, d]
            if candidate_actions.ndim == 3:
                plans = candidate_actions.unsqueeze(2).to(dtype=torch.float32)  # [B, M, 1, m]
            elif candidate_actions.ndim == 4:
                plans = candidate_actions.to(dtype=torch.float32)  # [B, M, H, m]
            else:
                raise ValueError(
                    f"candidate_actions must have shape [B, M, m] or [B, M, H, m], got {tuple(candidate_actions.shape)}."
                )

            bsz, m_cand, h_steps, act_d = plans.shape
            s_roll = s_cur.unsqueeze(1).expand(bsz, m_cand, d_cur).reshape(bsz * m_cand, d_cur)
            total_score = torch.zeros(bsz * m_cand, device=z0.device, dtype=torch.float32)

            sd = torch.clamp(self.s_std[:, :d_cur].to(device=z0.device, dtype=torch.float32), min=1.0e-3)
            for h_i in range(h_steps):
                a_step = plans[:, :, h_i, :].reshape(bsz * m_cand, act_d)
                preds_k = self._ensemble_predict_delta(s_roll, a_step)  # [K, B*M, d]
                epist_ig = self._epistemic_information_gain(s_roll, a_step, preds_k)
                mean_delta = preds_k.mean(dim=0)
                kin_gate = torch.tanh(2.5 * torch.linalg.norm(mean_delta / sd, dim=-1))
                s_roll = s_roll + mean_delta
                nov = kin_gate * self.subspace_elliptical_novelty(s_roll)
                total_score = total_score + (self.epistemic_weight * epist_ig + self.novelty_weight * nov)

            return total_score.reshape(bsz, m_cand)

    @torch.no_grad()
    def select_action(
        self,
        z_t: Tensor,
        *,
        num_candidates: int = 128,
        plan_horizon: int = 3,
        action_low: float = -1.0,
        action_high: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Select curiosity-maximizing continuous action `[B, action_dim]` via coherent `U_ctrl` shooting."""
        bsz = z_t.shape[0]
        span = float(action_high - action_low)
        half = max(1, num_candidates // 2)
        rem = num_candidates - half

        u_const = float(action_low) + span * torch.rand(
            (bsz, half, 1, self.action_dim),
            generator=generator,
            device=z_t.device,
            dtype=torch.float32,
        )
        plans_const = u_const.expand(bsz, half, plan_horizon, self.action_dim)

        if rem > 0:
            raw_noise = float(action_low) + span * torch.rand(
                (bsz, rem, plan_horizon, self.action_dim),
                generator=generator,
                device=z_t.device,
                dtype=torch.float32,
            )
            ar_steps = [raw_noise[:, :, 0, :]]
            for h_i in range(1, plan_horizon):
                nxt_u = torch.clamp(0.65 * ar_steps[-1] + 0.35 * raw_noise[:, :, h_i, :], action_low, action_high)
                ar_steps.append(nxt_u)
            plans_ar = torch.stack(ar_steps, dim=2)
            plans = torch.cat([plans_const, plans_ar], dim=1)
        else:
            plans = plans_const

        scores = self.score_candidate_actions(z_t, plans)  # [B, M]
        best_idx = torch.argmax(scores, dim=-1)  # [B]
        batch_arange = torch.arange(bsz, device=z_t.device)
        chosen = plans[batch_arange, best_idx, 0, :]
        return chosen.to(dtype=z_t.dtype if z_t.dtype.is_floating_point else torch.float32)
