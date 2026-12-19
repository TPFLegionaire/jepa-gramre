"""v0.9.0 Benchmark Suite: Hugging Face `LeRobot` Real Recorded Manipulation Benchmarks
(`lerobot/pusht_image` + 14-DoF Bimanual `lerobot/aloha_sim_insertion_human_image`, both `MIT`).

Evaluates across 5 seeds (`11, 23, 37, 53, 71`) on real human-teleoperated episodes held out
strictly by `episode_index` under >85% dynamic video background clutter and unseen shifted
goal-frame backgrounds (`A_goal != A_curr != A_train`):
  1. `DINOv2 AvgPool + SIGReg` (`LeWorldModel` isotropic baseline)
  2. `DINOv2 AvgPool + A^2-JEPA` (`SIGReg + IDM`)
  3. `DINOv2 Spotlight + SIGReg + IDM` (keypoint ablation isolating `GramReg` vs `SIGReg`!)
  4. `jepa-gramreg v0.9.0` (`LeRobotGramRegWorldModel`: `DINOv2ControlAdapter` +
     `SupplyCoupledBalancedGramReg` + Auto-Rank `GramianSubspaceFlowPredictor(subspace_dim=None)`)

All four methods share identical training step counts (`320` steps), batch size (`256`), latent
dimension (`24`), optimizer learning rate (`3.5e-3`), and 3-layer MLP goal-conditioned action heads.

Outputs:
  - `results/v09_lerobot_benchmark_results.json`
  - `docs/assets/card12_v09_lerobot_benchmarks.png`
  - `docs/assets/card12_lerobot_aloha_pusht_spotlight.gif`
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

import v05_dinov2_community_benchmarks as b5
from jepa_gramreg import (
    GatedResidualPredictor,
    LeRobotActionNormalizer,
    LeRobotGramRegWorldModel,
    PretrainedViTGramRegAdapter,
    SupplyCoupledBalancedGramReg,
    infer_controllable_subspace,
)

DEFAULT_SEEDS = [11, 23, 37, 53, 71]
RES = b5.RES  # 140x140 (10x10 DINOv2-S/14 patch grid)


def _load_optional_hf_token(repo_root: Path) -> str | None:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    for cand in (repo_root / ".env", repo_root.parent / ".env"):
        if cand.exists():
            for ln in cand.read_text(encoding="utf-8").splitlines():
                if "=" in ln and not ln.strip().startswith("#"):
                    k, v = ln.split("=", 1)
                    if k.strip() == "HF_TOKEN":
                        return v.strip().strip('"').strip("'")
    return None


def _decode_parquet_rgb(cell: Any, out_res: int = RES) -> np.ndarray:
    raw = cell["bytes"] if isinstance(cell, dict) else cell
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if im.size != (out_res, out_res):
        im = im.resize((out_res, out_res), resample=Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.uint8).copy()


def _composite_pusht_with_clutter(rgb_u8: np.ndarray, scene_id: int, phase: float) -> tuple[np.ndarray, float]:
    """Replace `lerobot/pusht_image` flat white studio backdrop (`>236`) with moving video clutter,
    preserving 100% of the real human-teleoperated T-block, goal tee, and blue pusher pixels.
    """
    bg = b5.make_dcs_video_bg(scene_id, phase)
    mask_bg = (rgb_u8[..., 0] > 236) & (rgb_u8[..., 1] > 236) & (rgb_u8[..., 2] > 236)
    comp = np.where(mask_bg[..., None], bg, rgb_u8)
    return comp.astype(np.uint8), float(mask_bg.mean() * 100.0)


def _composite_aloha_with_clutter(rgb_u8: np.ndarray, scene_id: int, phase: float) -> tuple[np.ndarray, float]:
    """Replace `lerobot/aloha_sim_insertion_human_image` studio black backdrop (`<20`) and flat outer
    table gray with moving video clutter, keeping both 14-DoF ViperX arms, red peg, and blue socket intact.
    """
    bg = b5.make_dcs_video_bg(scene_id, phase)
    r = rgb_u8[..., 0].astype(np.int16)
    g = rgb_u8[..., 1].astype(np.int16)
    b = rgb_u8[..., 2].astype(np.int16)
    is_black = (r < 22) & (g < 22) & (b < 22)
    # Neutral gray table surface outside the colored peg/socket and specular metallic robot arms
    yy, xx = np.mgrid[0:RES, 0:RES]
    outer_zone = (yy < int(0.30 * RES)) | (yy > int(0.84 * RES)) | ((xx > int(0.32 * RES)) & (xx < int(0.68 * RES)) & (yy < int(0.46 * RES)))
    is_flat_gray = (np.abs(r - g) < 7) & (np.abs(g - b) < 7) & (r > 52) & (r < 148) & outer_zone
    mask_bg = is_black | is_flat_gray
    comp = np.where(mask_bg[..., None], bg, rgb_u8)
    return comp.astype(np.uint8), float(mask_bg.mean() * 100.0)


def _prepare_lerobot_dataset_cache(
    stem_cache: b5.DINOv2StemCache,
    *,
    dataset_id: str,
    shard_files: list[str],
    image_col: str,
    train_ep_max: int,
    step_stride: int,
    max_train_pairs: int,
    max_test_pairs: int,
    compositor_fn: Any,
    hf_token: str | None,
) -> dict[str, Any]:
    """Download real Hugging Face `LeRobot` Parquet image shards, split strictly by `episode_index`,
    composite dynamic video clutter (train scenes `0..399`, test curr `500..699`, test shifted goal `750..949`),
    and extract frozen `DINOv2-S/14` patch tokens once on GPU.
    """
    tables = []
    for sf in shard_files:
        local_p = hf_hub_download(dataset_id, sf, repo_type="dataset", token=hf_token)
        tables.append(pq.read_table(local_p, columns=[image_col, "observation.state", "action", "episode_index", "frame_index"]))

    ep_all: list[int] = []
    act_all: list[list[float]] = []
    st_all: list[list[float]] = []
    img_cells: list[Any] = []
    for t in tables:
        ep_all.extend(int(x) for x in t["episode_index"].to_pylist())
        act_all.extend(t["action"].to_pylist())
        st_all.extend(t["observation.state"].to_pylist())
        img_cells.extend(t[image_col].to_pylist())

    ep_np = np.asarray(ep_all, dtype=np.int64)
    act_np = np.asarray(act_all, dtype=np.float32)
    st_np = np.asarray(st_all, dtype=np.float32)
    n_tot = len(ep_np)

    # Valid intra-episode macro-transitions (t -> t + step_stride) with zero cross-episode leakage!
    valid_starts = [
        i for i in range(0, n_tot - step_stride, max(1, step_stride // 2)) if ep_np[i] == ep_np[i + step_stride]
    ]
    train_cand = [i for i in valid_starts if ep_np[i] <= train_ep_max]
    test_cand = [i for i in valid_starts if ep_np[i] > train_ep_max]

    rng = np.random.default_rng(2026)
    if len(train_cand) > max_train_pairs:
        sel_tr = np.sort(rng.choice(train_cand, size=max_train_pairs, replace=False)).tolist()
    else:
        sel_tr = train_cand
    if len(test_cand) > max_test_pairs:
        sel_te = np.sort(rng.choice(test_cand, size=max_test_pairs, replace=False)).tolist()
    else:
        sel_te = test_cand

    def _build_split(indices: list[int], sc_lo: int, sc_hi: int, shifted_goal: bool) -> dict[str, Any]:
        imgs_0, imgs_1, imgs_0_alt, acts_m, sts_0, sts_1, bg_pcts = [], [], [], [], [], [], []
        for k_idx, i0 in enumerate(indices):
            i1 = i0 + step_stride
            raw0 = _decode_parquet_rgb(img_cells[i0])
            raw1 = _decode_parquet_rgb(img_cells[i1])
            sc0 = int(rng.integers(sc_lo, sc_hi))
            ph0 = float(rng.uniform(0.0, 20.0))
            c0, bp0 = compositor_fn(raw0, sc0, ph0)
            if shifted_goal:
                # Shifted unseen background on the goal frame (A_goal != A_curr) + paired alt BG for nuisance metric!
                sc_g = int(rng.integers(sc_hi + 50, sc_hi + 250))
                ph_g = float(rng.uniform(0.0, 20.0))
                c1, _ = compositor_fn(raw1, sc_g, ph_g)
                c0_alt, _ = compositor_fn(raw0, sc_g, ph_g + 1.7)
                imgs_0_alt.append(c0_alt)
            else:
                c1, _ = compositor_fn(raw1, sc0, ph0 + 0.12)
            imgs_0.append(c0)
            imgs_1.append(c1)
            bg_pcts.append(bp0)
            # Macro-step integrated human action command over [i0, i1)
            acts_m.append(act_np[i0:i1].mean(axis=0))
            sts_0.append(st_np[i0])
            sts_1.append(st_np[i1])

        tok0 = stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(imgs_0))).float()
        tok1 = stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(imgs_1))).float()
        tok0_alt = (
            stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(imgs_0_alt))).float()
            if shifted_goal
            else None
        )
        return {
            "tok0": tok0,
            "tok1": tok1,
            "tok0_alt": tok0_alt,
            "act": torch.tensor(np.asarray(acts_m), device=stem_cache.device, dtype=torch.float32),
            "state0": torch.tensor(np.asarray(sts_0), device=stem_cache.device, dtype=torch.float64),
            "state_delta": torch.tensor(
                np.asarray(sts_1) - np.asarray(sts_0), device=stem_cache.device, dtype=torch.float64
            ),
            "sample_rgb": imgs_0[:24],
            "mean_bg_clutter_pct": float(np.mean(bg_pcts)),
            "num_transitions": len(indices),
        }

    tr_split = _build_split(sel_tr, 0, 400, shifted_goal=False)
    te_split = _build_split(sel_te, 500, 700, shifted_goal=True)
    return {
        "dataset_id": dataset_id,
        "train": tr_split,
        "test": te_split,
        "train_episodes": int(len(set(ep_np[i] for i in sel_tr))),
        "test_episodes": int(len(set(ep_np[i] for i in sel_te))),
        "action_dim": int(act_np.shape[1]),
        "state_dim": int(st_np.shape[1]),
    }


def _isotropic_sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    zf = z.to(dtype=torch.float32)
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / float(max(1, zf.shape[0] - 1))
    return F.mse_loss(cov, torch.eye(zf.shape[1], device=zf.device, dtype=torch.float32))


def _paired_background_nuisance_pct(z_a: torch.Tensor, z_b: torch.Tensor) -> float:
    """Model-agnostic ground-truth background nuisance share (%):
    Measures `E[||z(I, bg_A) - z(I, bg_B)||^2] / (2 * E[||z(I, bg_A) - mean(z)||^2]) * 100`.
    Equals `0%` for perfectly background-invariant latents and `100%` for pure background memorization.
    """
    with torch.no_grad():
        za = z_a.detach().to(dtype=torch.float64)
        zb = z_b.detach().to(dtype=torch.float64)
        diff_var = float(((za - zb) ** 2).sum(dim=-1).mean().item())
        tot_var = float(((za - za.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1).mean().item())
        return float(np.clip((diff_var / max(2.0 * tot_var, 1.0e-12)) * 100.0, 0.0, 100.0))


def _r2_score_tensors(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    with torch.no_grad():
        yp = y_pred.detach().to(dtype=torch.float64)
        yt = y_true.detach().to(dtype=torch.float64)
        ss_res = ((yt - yp) ** 2).sum(dim=0)
        ss_tot = ((yt - yt.mean(dim=0, keepdim=True)) ** 2).sum(dim=0)
        valid = ss_tot > 1.0e-8
        if int(valid.sum().item()) == 0:
            return 0.0
        r2_per_dim = 1.0 - (ss_res[valid] / ss_tot[valid])
        return float(r2_per_dim.mean().item())


class _AvgPoolEncoder(nn.Module):
    def __init__(self, token_dim: int = 384, latent_dim: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, 64),
            nn.SiLU(),
            nn.Linear(64, latent_dim),
        )

    def forward(self, toks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = toks[:, 1:, :].mean(dim=1)
        return self.net(pooled), pooled


class _SpotlightSceneEncoder(nn.Module):
    """Multi-stream ViT control encoder combining `PretrainedViTGramRegAdapter` spatial keypoints
    with global `[CLS] + AvgPool` scene context (preserving static tabletop socket/fixture landmarks).
    Shared identically between `dinov2_spotlight_sigreg_ablation` and `lerobot_gramreg_v09` to isolate
    `SIGReg` vs `SupplyCoupledBalancedGramReg + Auto-Rank U_ctrl` cleanly!
    """

    def __init__(self, token_dim: int = 384, latent_dim: int = 24) -> None:
        super().__init__()
        self.spotlight = PretrainedViTGramRegAdapter(
            token_dim=token_dim,
            latent_dim=latent_dim,
            spatial_channels=12,
            attended_value_dim=8,
            num_prefix_tokens=1,
            softmax_temp=0.14,
        )
        self.scene_branch = nn.Sequential(
            nn.LayerNorm(token_dim * 2),
            nn.Linear(token_dim * 2, 32),
            nn.SiLU(),
        )
        pre_dim = self.spotlight.spatial_channels * (3 + self.spotlight.attended_value_dim) + 32
        self.proj = nn.Sequential(
            nn.LayerNorm(pre_dim),
            nn.Linear(pre_dim, 2 * latent_dim),
            nn.SiLU(),
            nn.Linear(2 * latent_dim, latent_dim),
        )

    def forward(self, toks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hp_spot = self.spotlight.encode_pre_projector(toks)
        cls_tok = toks[:, 0, :]
        avg_tok = toks[:, 1:, :].mean(dim=1)
        hp_scene = self.scene_branch(torch.cat([cls_tok, avg_tok], dim=-1))
        hp = torch.cat([hp_spot, hp_scene], dim=-1)
        return self.proj(hp), hp


def evaluate_lerobot_suite(
    cache: dict[str, Any],
    seeds: list[int],
    *,
    latent_dim: int = 24,
    train_steps: int = 320,
    batch_size: int = 256,
) -> tuple[dict[str, Any], PretrainedViTGramRegAdapter | None]:
    device = cache["train"]["tok0"].device
    tr = cache["train"]
    te = cache["test"]
    act_dim = cache["action_dim"]
    n_tr = tr["tok0"].shape[0]

    methods = [
        "dinov2_avgpool_sigreg",
        "dinov2_avgpool_a2jepa",
        "dinov2_spotlight_sigreg_ablation",
        "lerobot_gramreg_v09",
    ]
    mpc_act_r2: dict[str, list[float]] = {m: [] for m in methods}
    mpc_top1_acc: dict[str, list[float]] = {m: [] for m in methods}
    idm_act_r2: dict[str, list[float]] = {m: [] for m in methods}
    state_r2: dict[str, list[float]] = {m: [] for m in methods}
    nuis_pct: dict[str, list[float]] = {m: [] for m in methods}
    auto_ranks: list[int] = []
    trained_v09_adapter: PretrainedViTGramRegAdapter | None = None

    act_norm = LeRobotActionNormalizer(act_dim).to(device)
    act_norm.fit(tr["act"])
    tr_a_z = act_norm.normalize(tr["act"])
    te_a_z = act_norm.normalize(te["act"])

    for idx_s, seed in enumerate(seeds):
        for m in methods:
            torch.manual_seed(seed)
            g = torch.Generator(device=device).manual_seed(seed)

            if m in ("dinov2_avgpool_sigreg", "dinov2_avgpool_a2jepa"):
                enc_m: nn.Module = _AvgPoolEncoder(384, latent_dim=latent_dim).to(device)
            else:
                enc_m = _SpotlightSceneEncoder(384, latent_dim=latent_dim).to(device)

            fwd_m = GatedResidualPredictor(latent_dim, act_dim, hidden_dim=128).to(device)
            idm_m = nn.Sequential(
                nn.Linear(2 * latent_dim, 96),
                nn.SiLU(),
                nn.Linear(96, 96),
                nn.SiLU(),
                nn.Linear(96, act_dim),
            ).to(device)
            gram_reg = SupplyCoupledBalancedGramReg(
                horizon=4,
                nullspace_weight=0.65,
                ctrl_threshold_rel=1.0e-4,
                supply_weight=0.30,
                min_var_per_ctrl_dim=0.90,
            )

            opt = torch.optim.AdamW(
                [
                    {"params": enc_m.parameters(), "lr": 3.5e-3, "weight_decay": 3.0e-2},
                    {"params": [*fwd_m.parameters(), *idm_m.parameters()], "lr": 3.5e-3, "weight_decay": 1.0e-2},
                ]
            )

            def _encode_tok(tk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                return enc_m(tk)

            # Stage 1: Identical 320-step representation + world-model training across all 4 methods!
            for st in range(train_steps):
                ix = torch.randint(0, n_tr, (min(batch_size, n_tr),), generator=g, device=device)
                opt.zero_grad()
                z0, hp0 = _encode_tok(tr["tok0"][ix])
                z1, _ = _encode_tok(tr["tok1"][ix])
                p1 = fwd_m(z0, tr_a_z[ix])
                l_pred = F.mse_loss(p1, z1)

                if m == "dinov2_avgpool_sigreg":
                    l_reg = _isotropic_sigreg_loss(z0)
                    l_idm = F.mse_loss(idm_m(torch.cat([z0.detach(), (z1 - z0).detach()], dim=-1)), tr_a_z[ix])
                    loss = 1.0 * l_pred + 3.0 * l_reg + 1.0 * l_idm
                elif m in ("dinov2_avgpool_a2jepa", "dinov2_spotlight_sigreg_ablation"):
                    l_reg = _isotropic_sigreg_loss(z0)
                    l_idm = F.mse_loss(idm_m(torch.cat([z0, z1 - z0], dim=-1)), tr_a_z[ix])
                    loss = 1.0 * l_pred + 2.0 * l_idm + 3.5 * l_reg
                else:
                    l_idm = F.mse_loss(idm_m(torch.cat([z0, z1 - z0], dim=-1)), tr_a_z[ix])
                    l_reg = (
                        gram_reg(z0, tr_a_z[ix], z1, h_t=hp0[:, : min(hp0.shape[1], 32)])
                        if st >= 15
                        else F.relu(1.0 - torch.sqrt(z0.var(dim=0, unbiased=False) + 1.0e-4)).mean()
                    )
                    loss = 1.0 * l_pred + 2.0 * l_idm + 1.5 * l_reg

                loss.backward()
                opt.step()

            enc_m.eval()
            fwd_m.eval()
            idm_m.eval()
            if m == "lerobot_gramreg_v09" and idx_s == 0 and isinstance(enc_m, _SpotlightSceneEncoder):
                trained_v09_adapter = enc_m.spotlight

            with torch.no_grad():
                zt_tr0, _ = _encode_tok(tr["tok0"])
                zt_tr1, _ = _encode_tok(tr["tok1"])
                zt_te0, _ = _encode_tok(te["tok0"])
                zt_te1_shifted, _ = _encode_tok(te["tok1"])
                zt_te0_alt, _ = _encode_tok(te["tok0_alt"])

                if m == "lerobot_gramreg_v09":
                    u_ctrl, rank_diag = infer_controllable_subspace(zt_tr0, tr_a_z, zt_tr1, horizon=4)
                    auto_ranks.append(int(rank_diag.inferred_rank))
                    p_ctrl = u_ctrl @ u_ctrl.T
                    z_eval0 = zt_te0 @ p_ctrl
                    z_eval1 = zt_te1_shifted @ p_ctrl
                    z_alt0 = zt_te0_alt @ p_ctrl
                else:
                    u_ctrl = None
                    z_eval0 = zt_te0
                    z_eval1 = zt_te1_shifted
                    z_alt0 = zt_te0_alt

                # 1. Pure World-Model Latent MPC Shooting (`V-JEPA 2-AC` / `DINO-WM` / `LeWM` Q=I planner!):
                # For each held-out human transition i, score M=32 candidate human actions (true action + 31 distractors)
                # strictly by forward world-model Euclidean goal distance `||fwd(z_t, a_cand) - z_goal_shifted||_2^2`!
                n_te = zt_te0.shape[0]
                g_mpc = torch.Generator(device=device).manual_seed(seed + 888)
                top1_hits = 0
                mpc_chosen_list = []
                n_cands = 32
                for i_te in range(n_te):
                    distract_ix = torch.randint(0, n_te, (n_cands - 1,), generator=g_mpc, device=device)
                    cand_a = torch.cat([te_a_z[i_te : i_te + 1], te_a_z[distract_ix]], dim=0)  # [32, m]
                    z_rep = zt_te0[i_te : i_te + 1].expand(n_cands, -1)
                    z_pred_c = fwd_m(z_rep, cand_a)
                    if u_ctrl is not None:
                        diff_c = (z_pred_c - zt_te1_shifted[i_te : i_te + 1]) @ u_ctrl
                    else:
                        diff_c = z_pred_c - zt_te1_shifted[i_te : i_te + 1]
                    costs_c = (diff_c ** 2).sum(dim=-1)
                    best_c = int(torch.argmin(costs_c).item())
                    if best_c == 0:
                        top1_hits += 1
                    # Softmin continuous MPC action estimate across top-4 elites (CEM 1-iter mean)
                    el_ix = torch.topk(costs_c, k=4, largest=False).indices
                    w_el = F.softmax(-costs_c[el_ix] / max(float(costs_c[el_ix].std().item()), 1.0e-3), dim=0).unsqueeze(-1)
                    mpc_chosen_list.append((w_el * cand_a[el_ix]).sum(dim=0))

                a_mpc_z = torch.stack(mpc_chosen_list, dim=0)
                r2_mpc = _r2_score_tensors(a_mpc_z, te_a_z)
                acc_top1 = (top1_hits / float(max(1, n_te))) * 100.0

                # 2. Direct IDM goal-action R^2
                a_idm_z = idm_m(torch.cat([zt_te0, zt_te1_shifted - zt_te0], dim=-1))
                r2_idm = _r2_score_tensors(a_idm_z, te_a_z)

                # 3. Scale-invariant linear probe to held-out proprioceptive robot state under shifted clutter
                if u_ctrl is not None:
                    z_pr_tr = (zt_tr0 @ (u_ctrl @ u_ctrl.T)).double()
                    z_pr_te = torch.cat([z_eval0.double(), z_alt0.double()], dim=0)
                else:
                    z_pr_tr = zt_tr0.double()
                    z_pr_te = torch.cat([zt_te0.double(), zt_te0_alt.double()], dim=0)
                mu_pr = z_pr_tr.mean(dim=0, keepdim=True)
                sd_pr = torch.clamp(z_pr_tr.std(dim=0, unbiased=False, keepdim=True), min=1.0e-4)
                zn_tr = (z_pr_tr - mu_pr) / sd_pr
                zn_te = (z_pr_te - mu_pr) / sd_pr
                x_tr = torch.cat([zn_tr, torch.ones((zn_tr.shape[0], 1), device=device, dtype=torch.float64)], dim=-1)
                x_te = torch.cat([zn_te, torch.ones((zn_te.shape[0], 1), device=device, dtype=torch.float64)], dim=-1)
                st_te_pair = torch.cat([te["state0"], te["state0"]], dim=0)
                w_probe = torch.linalg.solve(
                    x_tr.T @ x_tr + 1.0e-1 * torch.eye(x_tr.shape[1], device=device, dtype=torch.float64),
                    x_tr.T @ tr["state0"],
                )
                r2_st = _r2_score_tensors(x_te @ w_probe, st_te_pair)

                # 4. Ground-truth paired-frame background nuisance variance share (%)
                nuis = _paired_background_nuisance_pct(z_eval0, z_alt0)

            mpc_act_r2[m].append(r2_mpc)
            mpc_top1_acc[m].append(acc_top1)
            idm_act_r2[m].append(r2_idm)
            state_r2[m].append(r2_st)
            nuis_pct[m].append(nuis)

        print(
            f"[{cache['dataset_id']} seed={seed}] Latent-MPC R2: "
            f"SIGReg={mpc_act_r2['dinov2_avgpool_sigreg'][-1]:+.3f} | "
            f"A2={mpc_act_r2['dinov2_avgpool_a2jepa'][-1]:+.3f} | "
            f"Spot+SIGReg={mpc_act_r2['dinov2_spotlight_sigreg_ablation'][-1]:+.3f} | "
            f"v0.9={mpc_act_r2['lerobot_gramreg_v09'][-1]:+.3f} || "
            f"Top1%: SIG={mpc_top1_acc['dinov2_avgpool_sigreg'][-1]:4.1f}% | "
            f"Spot+SIG={mpc_top1_acc['dinov2_spotlight_sigreg_ablation'][-1]:4.1f}% | "
            f"v0.9={mpc_top1_acc['lerobot_gramreg_v09'][-1]:4.1f}% || "
            f"Nuis%: SIG={nuis_pct['dinov2_avgpool_sigreg'][-1]:4.1f}% | "
            f"Spot+SIG={nuis_pct['dinov2_spotlight_sigreg_ablation'][-1]:4.1f}% | "
            f"v0.9={nuis_pct['lerobot_gramreg_v09'][-1]:4.1f}% (rank={auto_ranks[-1]})",
            flush=True,
        )

    summary = {
        "dataset_id": cache["dataset_id"],
        "license": "MIT",
        "train_episodes": cache["train_episodes"],
        "heldout_test_episodes": cache["test_episodes"],
        "action_dim": cache["action_dim"],
        "state_dim": cache["state_dim"],
        "latent_dim": latent_dim,
        "mean_background_clutter_pixels_pct": round(cache["test"]["mean_bg_clutter_pct"], 1),
        "seeds": seeds,
        "v09_auto_inferred_ranks_per_seed": auto_ranks,
        "mean_shifted_bg_latent_mpc_action_r2": {m: round(float(np.mean(mpc_act_r2[m])), 3) for m in methods},
        "std_shifted_bg_latent_mpc_action_r2": {m: round(float(np.std(mpc_act_r2[m])), 3) for m in methods},
        "per_seed_shifted_bg_latent_mpc_action_r2": {m: [round(v, 3) for v in mpc_act_r2[m]] for m in methods},
        "mean_shifted_bg_latent_mpc_top1_pct": {m: round(float(np.mean(mpc_top1_acc[m])), 1) for m in methods},
        "per_seed_shifted_bg_latent_mpc_top1_pct": {m: [round(v, 1) for v in mpc_top1_acc[m]] for m in methods},
        "mean_shifted_bg_idm_action_r2": {m: round(float(np.mean(idm_act_r2[m])), 3) for m in methods},
        "mean_heldout_state_probe_r2": {m: round(float(np.mean(state_r2[m])), 3) for m in methods},
        "per_seed_heldout_state_probe_r2": {m: [round(v, 3) for v in state_r2[m]] for m in methods},
        "mean_paired_background_nuisance_pct": {m: round(float(np.mean(nuis_pct[m])), 1) for m in methods},
        "per_seed_paired_background_nuisance_pct": {m: [round(v, 1) for v in nuis_pct[m]] for m in methods},
    }
    return summary, trained_v09_adapter


def _overlay_spotlight(
    stem_cache: b5.DINOv2StemCache,
    rgb_u8: np.ndarray,
    ad: PretrainedViTGramRegAdapter,
) -> np.ndarray:
    tok = stem_cache.finish_frozen(stem_cache.extract_stem10(rgb_u8[None])).float()
    with torch.no_grad():
        _, attn, hw = ad.encode_pre_projector_with_attention(tok)
    heat = attn[0].amax(dim=0).reshape(hw[0], hw[1]).detach().cpu().numpy()
    hn = (heat - heat.min()) / max(float(heat.max() - heat.min()), 1.0e-6)
    hi = Image.fromarray((hn * 255.0).astype(np.uint8)).resize((RES, RES), resample=Image.Resampling.BILINEAR)
    h_f = np.asarray(hi, dtype=np.float32) / 255.0
    ov = rgb_u8.astype(np.float32) * (0.35 + 0.65 * h_f[:, :, None])
    ov[:, :, 0] = np.clip(ov[:, :, 0] + 145.0 * (h_f ** 1.5), 0.0, 255.0)
    ov[:, :, 1] = np.clip(ov[:, :, 1] + 55.0 * (h_f ** 2.0), 0.0, 255.0)
    return ov.astype(np.uint8)


def save_lerobot_spotlight_gif(
    stem_cache: b5.DINOv2StemCache,
    pusht_frames: list[np.ndarray],
    pusht_ad: PretrainedViTGramRegAdapter,
    aloha_frames: list[np.ndarray],
    aloha_ad: PretrainedViTGramRegAdapter,
    out_gif: Path,
) -> None:
    n_f = min(len(pusht_frames), len(aloha_frames), 22)
    left_ov = [_overlay_spotlight(stem_cache, pusht_frames[i], pusht_ad) for i in range(n_f)]
    right_ov = [_overlay_spotlight(stem_cache, aloha_frames[i], aloha_ad) for i in range(n_f)]
    b5._save_side_by_side_gif(
        left_ov,
        right_ov,
        left_title="LeRobot PushT (DINOv2 GramReg Spotlight)",
        right_title="LeRobot 14-DoF ALOHA Peg Insertion",
        out_gif=out_gif,
    )


def plot_card12_lerobot_summary(
    res_pusht: dict[str, Any],
    res_aloha: dict[str, Any],
    out_png: Path,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.9), dpi=180)
    methods = [
        "dinov2_avgpool_sigreg",
        "dinov2_avgpool_a2jepa",
        "dinov2_spotlight_sigreg_ablation",
        "lerobot_gramreg_v09",
    ]
    labels = [
        "AvgPool +\nSIGReg\n(LeWM)",
        "AvgPool +\nA²-JEPA\n(SIGReg+IDM)",
        "Spotlight +\nSIGReg+IDM\n(Ablation)",
        "LeRobotGramReg\nWorldModel\n(v0.9.0)",
    ]
    cols = ["#64748b", "#f59e0b", "#3b82f6", "#16a34a"]

    # Panel A: lerobot/pusht_image Shifted-BG Latent-MPC Top-1 Human Action Retrieval (%)
    v_pt = [res_pusht["mean_shifted_bg_latent_mpc_top1_pct"][m] for m in methods]
    r2_pt = [res_pusht["mean_shifted_bg_latent_mpc_action_r2"][m] for m in methods]
    b1 = ax1.bar(labels, v_pt, color=cols, width=0.58)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Shifted-BG Latent-MPC Top-1 Action (%)", fontweight="bold")
    ax1.set_title("A. Hugging Face lerobot/pusht_image (206 eps)", fontweight="bold", fontsize=10.1)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.tick_params(axis="x", labelsize=7.7)
    for b, vp, rp in zip(b1, v_pt, r2_pt):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            vp + 2.5,
            f"{vp:.1f}% Top-1\n(MPC R²={rp:+.2f})",
            ha="center",
            fontweight="bold",
            fontsize=6.9,
        )

    # Panel B: lerobot/aloha_sim_insertion_human_image 14-DoF Bimanual Shifted-BG Latent-MPC Top-1 (%)
    v_al = [res_aloha["mean_shifted_bg_latent_mpc_top1_pct"][m] for m in methods]
    r2_al = [res_aloha["mean_shifted_bg_latent_mpc_action_r2"][m] for m in methods]
    b2 = ax2.bar(labels, v_al, color=cols, width=0.58)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("14-DoF Shifted-BG Latent-MPC Top-1 (%)", fontweight="bold")
    ax2.set_title("B. LeRobot 14-DoF Bimanual ALOHA Peg Insertion", fontweight="bold", fontsize=10.1)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.tick_params(axis="x", labelsize=7.7)
    for b, va, ra in zip(b2, v_al, r2_al):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            va + 2.5,
            f"{va:.1f}% Top-1\n(MPC R²={ra:+.2f})",
            ha="center",
            fontweight="bold",
            fontsize=6.9,
        )

    # Panel C: Ground-Truth Paired-Frame Background Nuisance Share (%) (lower is better!)
    x_pos = np.arange(len(methods))
    w_bar = 0.34
    n_pt = [res_pusht["mean_paired_background_nuisance_pct"][m] for m in methods]
    n_al = [res_aloha["mean_paired_background_nuisance_pct"][m] for m in methods]
    b3a = ax3.bar(x_pos - w_bar / 2, n_pt, width=w_bar, color="#ef4444", alpha=0.82, label="lerobot/pusht_image")
    b3b = ax3.bar(x_pos + w_bar / 2, n_al, width=w_bar, color="#0ea5e9", alpha=0.88, label="lerobot/aloha_14dof")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(labels, fontsize=7.7)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Paired-Frame Background Nuisance (% · Lower=Better)", fontweight="bold", fontsize=8.8)
    ax3.set_title("C. True Background Nuisance Variance Share", fontweight="bold", fontsize=10.1)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(loc="upper right", fontsize=7.8)
    for b, nv in zip(b3a, n_pt):
        ax3.text(b.get_x() + b.get_width() / 2, nv + 2.0, f"{nv:.1f}%", ha="center", fontweight="bold", fontsize=6.7)
    for b, nv in zip(b3b, n_al):
        ax3.text(b.get_x() + b.get_width() / 2, nv + 2.0, f"{nv:.1f}%", ha="center", fontweight="bold", fontsize=6.7)

    for ax in (ax1, ax2):
        ax.set_xlim(-0.58, 3.58)
    ax3.set_xlim(-0.62, 3.62)
    plt.tight_layout(pad=1.6, w_pad=2.0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run v0.9.0 Hugging Face LeRobot 5-seed benchmarks.")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    hf_tok = _load_optional_hf_token(repo_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()
    print(f"Running v0.9.0 Hugging Face LeRobot benchmarks on {device} across seeds={args.seeds} ...", flush=True)

    stem_cache = b5.DINOv2StemCache(device=device)

    pusht_cache = _prepare_lerobot_dataset_cache(
        stem_cache,
        dataset_id="lerobot/pusht_image",
        shard_files=["data/chunk-000/file-000.parquet"],
        image_col="observation.image",
        train_ep_max=159,
        step_stride=4,
        max_train_pairs=1200,
        max_test_pairs=360,
        compositor_fn=_composite_pusht_with_clutter,
        hf_token=hf_tok,
    )
    res_pusht, ad_pusht = evaluate_lerobot_suite(pusht_cache, seeds=args.seeds)

    aloha_cache = _prepare_lerobot_dataset_cache(
        stem_cache,
        dataset_id="lerobot/aloha_sim_insertion_human_image",
        shard_files=["data/chunk-000/file-000.parquet", "data/chunk-000/file-001.parquet"],
        image_col="observation.images.top",
        train_ep_max=9,
        step_stride=10,
        max_train_pairs=1100,
        max_test_pairs=320,
        compositor_fn=_composite_aloha_with_clutter,
        hf_token=hf_tok,
    )
    res_aloha, ad_aloha = evaluate_lerobot_suite(aloha_cache, seeds=args.seeds)

    out_png = repo_root / "docs" / "assets" / "card12_v09_lerobot_benchmarks.png"
    out_gif = repo_root / "docs" / "assets" / "card12_lerobot_aloha_pusht_spotlight.gif"
    plot_card12_lerobot_summary(res_pusht, res_aloha, out_png)
    if ad_pusht is not None and ad_aloha is not None:
        save_lerobot_spotlight_gif(
            stem_cache,
            pusht_cache["test"]["sample_rgb"],
            ad_pusht,
            aloha_cache["test"]["sample_rgb"],
            ad_aloha,
            out_gif,
        )

    payload = {
        "version": "0.9.0",
        "backbone": "vit_small_patch14_dinov2.lvd142m",
        "backbone_license": "Apache-2.0",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(device),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "seeds": args.seeds,
        "benchmark_a_lerobot_pusht_image": res_pusht,
        "benchmark_b_lerobot_aloha_14dof_insertion": res_aloha,
    }
    out_json = repo_root / "results" / "v09_lerobot_benchmark_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\n=== v0.9.0 LEROBOT BENCHMARK SUMMARY ===")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
