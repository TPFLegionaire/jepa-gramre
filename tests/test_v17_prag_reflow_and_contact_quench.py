"""Unit and intent tests for jepa-gramreg v1.7.0 (Lean Theorem 19):
  1. Contact-Guarded Selective Nullspace Quenching (`selective_contact_nullspace_mask`, Theorem 19 Part 2)
  2. 1-Step Markovian PRAG-Selected Reflow Action-Chunk Distillation (`PRAGReflowActionDistiller`, Theorem 19 Parts 1 & 3)
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import jepa_gramreg
from jepa_gramreg import (
    ContactGuardedQuenchDiagnostics,
    PRAGReflowActionDistiller,
    PRAGReflowDiagnostics,
    selective_contact_nullspace_mask,
)


def test_v17_version_and_public_exports() -> None:
    assert tuple(int(x) for x in jepa_gramreg.__version__.split(".")) >= (1, 7, 0)
    for sym in (
        "ContactGuardedQuenchDiagnostics",
        "PRAGReflowActionDistiller",
        "PRAGReflowDiagnostics",
        "selective_contact_nullspace_mask",
    ):
        assert hasattr(jepa_gramreg, sym), f"Missing v1.7.0 public export {sym}"


def test_selective_contact_nullspace_mask_hadamard_8point_cube() -> None:
    """Verify Theorem 19 Part 2 on the exact 8-point Hadamard cube:
    bilinear contact impulse ds = kappa * (s_arm * a_act) has zero marginal linear correlation
    with both s_arm and a_act, yet is rescued by contact-guarded screening while the orthogonal
    Hadamard TV distractor is quenched."""
    s_arm = torch.tensor([[-1.0], [-1.0], [-1.0], [-1.0], [1.0], [1.0], [1.0], [1.0]])
    a_act = torch.tensor([[-1.0], [-1.0], [1.0], [1.0], [-1.0], [-1.0], [1.0], [1.0]])
    xi_tv0 = torch.tensor([[-1.0], [1.0], [-1.0], [1.0], [-1.0], [1.0], [-1.0], [1.0]])
    xi_tv1 = torch.tensor([[1.0], [-1.0], [-1.0], [1.0], [-1.0], [1.0], [1.0], [-1.0]])

    ds_contact = 0.85 * (s_arm * a_act)
    # Confirm zero marginal linear correlation with s_arm and a_act (why naive linear-residual rules fail!)
    assert abs(float((s_arm * ds_contact).sum().item())) < 1.0e-6
    assert abs(float((a_act * ds_contact).sum().item())) < 1.0e-6

    z_cand = torch.cat([torch.zeros_like(ds_contact), xi_tv0], dim=1)
    z_cand_next = torch.cat([ds_contact, 1.4 * xi_tv1], dim=1)

    mask, diag = selective_contact_nullspace_mask(
        z_cand,
        z_cand_next,
        s_arm,
        a_act,
        return_diagnostics=True,
    )
    assert isinstance(diag, ContactGuardedQuenchDiagnostics)
    assert mask.tolist() == [False, True], f"Expected [rescue contact, quench TV], got {mask.tolist()} ({diag})"
    assert diag.num_contact_rescued == 1
    assert diag.num_quenched == 1
    assert diag.max_contact_r2 > 0.99
    assert diag.max_quenched_contact_r2 < 1.0e-5


def test_selective_contact_nullspace_mask_realistic_manipulator_regimes_and_guards() -> None:
    """Verify multi-regime separation (pre-contact linear observable, nonlinear contact, static wall,
    and dynamic AR(1) distractor) plus K=0, bf16, and error guards."""
    torch.manual_seed(1702)
    n_rows, d_ctrl, m_dim = 512, 4, 4
    s_ctrl = torch.randn(n_rows, d_ctrl)

    # 2 pre-contact passive target coordinates driving expert residual action
    z_pre = torch.randn(n_rows, 2)
    z_pre_next = 0.80 * z_pre + 0.45 * torch.randn(n_rows, 2)
    a_noise = torch.randn(n_rows, m_dim)
    actions = 0.5 * s_ctrl[:, :m_dim] + F.pad(1.15 * z_pre, (0, m_dim - 2)) + 0.45 * a_noise

    # 2 nonlinear bilinear latch/wrench contact coordinates (zero linear trend, strong s_ctrl * actions impulse)
    z_ctc = 0.3 * torch.randn(n_rows, 2)
    ds_ctc = torch.stack(
        [
            1.1 * (s_ctrl[:, 0] * actions[:, 2]) + 0.15 * torch.randn(n_rows),
            1.1 * (s_ctrl[:, 1] * actions[:, 3]) + 0.15 * torch.randn(n_rows),
        ],
        dim=1,
    )
    z_ctc_next = z_ctc + ds_ctc

    # 1 static background wall (zero innovation -> not a dynamic variance hijacker)
    z_static = torch.full((n_rows, 1), 2.5)
    z_static_next = z_static.clone()

    # 3 animated PiP / lighting distractors independent of (s_ctrl, actions)
    z_tv = torch.randn(n_rows, 3)
    z_tv_next = 0.45 * z_tv + 0.90 * torch.randn(n_rows, 3)

    z_cand = torch.cat([z_pre, z_ctc, z_static, z_tv], dim=1)
    z_cand_next = torch.cat([z_pre_next, z_ctc_next, z_static_next, z_tv_next], dim=1)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        mask, diag = selective_contact_nullspace_mask(
            z_cand.to(torch.bfloat16),
            z_cand_next.to(torch.bfloat16),
            s_ctrl.to(torch.bfloat16),
            actions.to(torch.bfloat16),
            return_diagnostics=True,
        )

    assert mask.tolist() == [False, False, False, False, False, True, True, True], f"Got {mask.tolist()} ({diag})"
    assert diag.num_linear_rescued >= 2
    assert diag.num_contact_rescued >= 2
    assert diag.num_quenched == 3

    # K = 0 empty candidate matrix
    empty_m, empty_d = selective_contact_nullspace_mask(
        z_cand[:, :0], z_cand_next[:, :0], s_ctrl, actions, return_diagnostics=True
    )
    assert empty_m.shape == (0,) and empty_d.num_candidates == 0

    # Validation errors
    with pytest.raises(ValueError, match="N must be >= 4"):
        selective_contact_nullspace_mask(z_cand[:3], z_cand_next[:3], s_ctrl[:3], actions[:3])
    bad_nan = z_cand.clone()
    bad_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        selective_contact_nullspace_mask(bad_nan, z_cand_next, s_ctrl, actions)


def test_prag_reflow_distiller_avoids_midpoint_collapse_and_ignores_ambient_bg_shift() -> None:
    """Verify Theorem 19 Parts 1 & 3:
    1. On symmetric bimodal detours (+a*, -a*) where dataset labels alternate 50/50, naive supervised
       regression collapses to 0 while PRAGReflowActionDistiller commits sharply to +a* in 1 step.
    2. PRAG branch scoring inside U_world is invariant to large ambient z_bg shifts in ker(U_world^T)
       and rejects off-manifold corrupted branches.
    3. Checkpoint state_dict round-trip, B=0, valid_mask, sample_weights, and bf16 work cleanly."""
    torch.manual_seed(1703)
    bsz, d_amb, d_world, chunk_sz, a_dim = 32, 10, 2, 4, 2
    u_world = torch.eye(d_amb, d_world, dtype=torch.float32)

    def predictor_fn(z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # True dynamics live strictly in first 2 world coordinates; coords 2..9 are uncontrollable clutter
        return z + F.pad(0.75 * a, (0, d_amb - a_dim))

    def idm_fn(z0: torch.Tensor, z1: torch.Tensor) -> torch.Tensor:
        return (z1[:, :a_dim] - z0[:, :a_dim]) / 0.75

    distiller = PRAGReflowActionDistiller(
        cond_dim=d_world,
        chunk_size=chunk_sz,
        action_dim=a_dim,
        hidden_dim=64,
    )
    naive_mlp = nn.Sequential(
        nn.Linear(d_world, 64),
        nn.SiLU(),
        nn.Linear(64, chunk_sz * a_dim),
    )

    opt_rf = torch.optim.AdamW(distiller.parameters(), lr=8.0e-3)
    opt_nv = torch.optim.AdamW(naive_mlp.parameters(), lr=8.0e-3)

    # Identical world state s0 with symmetric valid detours +a* and -a*
    cond_s0 = torch.tensor([[0.4, -0.3]], dtype=torch.float32).expand(bsz, d_world).clone()
    a_star = torch.tensor([0.85, -0.65], dtype=torch.float32).view(1, 1, a_dim).expand(bsz, chunk_sz, a_dim).clone()
    # Dataset target_chunk alternates 50% +a* and 50% -a* at the exact same state s0!
    signs = torch.where(torch.arange(bsz) % 2 == 0, 1.0, -1.0).view(bsz, 1, 1)
    alternating_labels = signs * a_star
    # Antipodal flow teacher produces branch 0 = +a* (from +e0) and branch 1 = -a* (from -e0)
    teacher_branches = torch.stack([a_star, -a_star], dim=1)
    z_world = F.pad(cond_s0, (0, d_amb - d_world))

    last_diag: PRAGReflowDiagnostics | None = None
    for _ in range(120):
        loss_rf, last_diag = distiller.distillation_loss(
            cond_s0,
            z_world,
            teacher_branches,
            predictor_fn,
            idm_fn,
            target_chunk=alternating_labels,
            u_world=u_world,
            teacher_mix=0.30,
            return_diagnostics=True,
        )
        opt_rf.zero_grad(set_to_none=True)
        loss_rf.backward()
        opt_rf.step()

        pred_nv = naive_mlp(cond_s0).view(bsz, chunk_sz, a_dim)
        loss_nv = F.mse_loss(pred_nv, alternating_labels)
        opt_nv.zero_grad(set_to_none=True)
        loss_nv.backward()
        opt_nv.step()

    assert last_diag is not None
    assert last_diag.bifurcated_fraction > 0.99
    assert last_diag.effective_teacher_mix > 0.99

    with torch.no_grad():
        pred_1step = distiller.predict_one_step(cond_s0[:4], clamp_range=(-1.0, 1.0))
        pred_naive = naive_mlp(cond_s0[:4]).view(4, chunk_sz, a_dim)

    # Naive regression collapses to obstacle midpoint 0, whereas 1-step PRAG-Reflow commits to +a*!
    assert float(pred_naive.norm(dim=-1).mean().item()) < 0.12
    assert float((pred_1step - a_star[:4]).abs().max().item()) < 0.08

    # Theorem 19.3 background-shift invariance in U_world + off-manifold branch rejection
    z_shifted = z_world.clone()
    z_shifted[:, d_world:] = 75.0 * torch.randn_like(z_shifted[:, d_world:])
    best_clean, idx_clean, mse_clean = distiller.select_prag_teacher_branch(
        z_world[:6], teacher_branches[:6], predictor_fn, idm_fn, u_world=u_world
    )
    best_shift, idx_shift, mse_shift = distiller.select_prag_teacher_branch(
        z_shifted[:6], teacher_branches[:6], predictor_fn, idm_fn, u_world=u_world
    )
    assert torch.equal(idx_clean, idx_shift)
    assert float((best_clean - best_shift).abs().max().item()) < 1.0e-5
    assert float((mse_clean - mse_shift).abs().max().item()) < 1.0e-5

    # Corrupt branch 0 off-manifold (bad IDM cycle consistency via nonlinear saturation predictor)
    def saturated_pred(z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # Actions with a[:, 0] > 0 hit a jammed wall (zero motion -> high IDM reconstruction error!)
        jammed = (a[:, 0:1] > 0.0).to(dtype=a.dtype)
        eff_a = (1.0 - jammed) * a
        return z + F.pad(0.75 * eff_a, (0, d_amb - a_dim))

    _, idx_jammed, _ = distiller.select_prag_teacher_branch(
        z_world[:6], teacher_branches[:6], saturated_pred, idm_fn, u_world=u_world
    )
    assert idx_jammed.tolist() == [1] * 6, f"Expected PRAG to reject jammed branch 0, got {idx_jammed.tolist()}"

    # Checkpoint state_dict round-trip, B=0 empty batch, valid_mask/sample_weights, and bf16
    reloaded = PRAGReflowActionDistiller(cond_dim=d_world, chunk_size=chunk_sz, action_dim=a_dim, hidden_dim=64)
    reloaded.load_state_dict(distiller.state_dict())
    with torch.no_grad():
        assert float((reloaded(cond_s0[:2]) - distiller(cond_s0[:2])).abs().max().item()) == 0.0
        empty_out = reloaded.predict_one_step(cond_s0[:0])
        assert empty_out.shape == (0, chunk_sz, a_dim)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        vm = torch.ones((4, chunk_sz), dtype=torch.bool)
        sw = torch.tensor([1.0, 0.5, 0.8, 0.2])
        loss_bf16 = reloaded.distillation_loss(
            cond_s0[:4].to(torch.bfloat16),
            z_world[:4].to(torch.bfloat16),
            teacher_branches[:4].to(torch.bfloat16),
            predictor_fn,
            idm_fn,
            target_chunk=None,
            u_world=u_world,
            valid_mask=vm,
            sample_weights=sw,
        )
    assert torch.isfinite(loss_bf16)

    # Verify 2D [B, T], 3D [B, T, 1], and full 3D [B, T, M] valid_mask equivalence + zero-valid-row safety
    vm_2d = torch.tensor([[True, True, False, False], [True, False, False, False], [False, False, False, False], [True, True, True, True]])
    vm_3d_1 = vm_2d.unsqueeze(-1)
    vm_3d_m = vm_3d_1.expand(4, chunk_sz, a_dim).clone()
    l_2d = reloaded.distillation_loss(cond_s0[:4], z_world[:4], teacher_branches[:4], predictor_fn, idm_fn, valid_mask=vm_2d)
    l_3d1 = reloaded.distillation_loss(cond_s0[:4], z_world[:4], teacher_branches[:4], predictor_fn, idm_fn, valid_mask=vm_3d_1)
    l_3dm = reloaded.distillation_loss(cond_s0[:4], z_world[:4], teacher_branches[:4], predictor_fn, idm_fn, valid_mask=vm_3d_m)
    assert abs(float((l_2d - l_3d1).item())) < 1.0e-6
    assert abs(float((l_2d - l_3dm).item())) < 1.0e-6
    assert torch.isfinite(l_3dm)


def test_prag_reflow_float64_gradcheck_bf16_modules_nan_branch_and_validation() -> None:
    """Regression test for pre-PyPI senior reviewer findings:
    1. float64 precision preservation (passing torch.autograd.gradcheck).
    2. Standalone bfloat16/float16 nn.Modules passed directly as predictor_fn and idm_fn.
    3. NaN candidate branch rejection (never chosen by argmin, finite loss & gradients).
    4. Strict shape validation on valid_mask, cond_world, sample_weights, and 0-column u_world.
    """
    import pytest

    torch.manual_seed(2026199)
    dist64 = PRAGReflowActionDistiller(cond_dim=2, chunk_size=2, action_dim=2, hidden_dim=12).double()
    c64 = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: dist64.predict_one_step(x), (c64,), eps=1.0e-6, atol=1.0e-5)

    z64 = torch.randn(3, 4, dtype=torch.float64)
    tb64 = torch.randn(3, 2, 2, 2, dtype=torch.float64)
    uw64 = torch.eye(4, 2, dtype=torch.float64)
    pred64 = lambda z, a: z + F.pad(0.5 * a, (0, 2))
    idm64 = lambda z0, z1: (z1[:, :2] - z0[:, :2]) / 0.5
    assert torch.autograd.gradcheck(
        lambda x: dist64.distillation_loss(x, z64, tb64, pred64, idm64, u_world=uw64),
        (c64,),
        eps=1.0e-6,
        atol=1.0e-5,
    )

    # Standalone bfloat16 nn.Modules passed directly as predictor_fn / idm_fn
    class _BF16Pred(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(6, 4)

        def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            return z + self.lin(torch.cat([z, a], dim=-1))

    class _BF16Idm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 2)

        def forward(self, z0: torch.Tensor, z1: torch.Tensor) -> torch.Tensor:
            return self.lin(torch.cat([z0, z1 - z0], dim=-1))

    pred_mod = _BF16Pred().to(dtype=torch.bfloat16)
    idm_mod = _BF16Idm().to(dtype=torch.bfloat16)
    dist_bf = PRAGReflowActionDistiller(cond_dim=2, chunk_size=2, action_dim=2, hidden_dim=16).to(dtype=torch.bfloat16)
    loss_mod = dist_bf.distillation_loss(
        c64.detach().to(torch.bfloat16),
        z64.to(torch.bfloat16),
        tb64.to(torch.bfloat16),
        pred_mod,
        idm_mod,
        u_world=uw64.to(torch.bfloat16),
    )
    assert torch.isfinite(loss_mod)
    loss_mod.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in dist_bf.parameters())

    # NaN in Branch 1 must NEVER be selected over clean finite Branch 0
    dist32 = PRAGReflowActionDistiller(cond_dim=2, chunk_size=2, action_dim=2, hidden_dim=16)
    tb_nan1 = tb64.float().clone()
    tb_nan1[:, 1, 0, 0] = float("nan")
    best_br, best_ix, best_mse = dist32.select_prag_teacher_branch(
        z64.float(), tb_nan1, pred64, idm64, u_world=uw64.float()
    )
    assert best_ix.tolist() == [0, 0, 0]
    assert torch.isfinite(best_br).all() and torch.isfinite(best_mse).all()
    loss_nan1 = dist32.distillation_loss(
        c64.detach().float(), z64.float(), tb_nan1, pred64, idm64, u_world=uw64.float()
    )
    assert torch.isfinite(loss_nan1)
    loss_nan1.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in dist32.parameters())

    # All branches NaN must raise ValueError cleanly
    tb_all_nan = torch.full_like(tb_nan1, float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        dist32.select_prag_teacher_branch(z64.float(), tb_all_nan, pred64, idm64)

    # Validation guards: 1D valid_mask, 0D cond_world, 0-column u_world, malformed sample_weights
    with pytest.raises(ValueError, match="valid_mask"):
        dist32.distillation_loss(
            c64.detach().float(), z64.float(), tb64.float(), pred64, idm64, valid_mask=torch.tensor([True, False])
        )
    with pytest.raises(ValueError, match="cond_world"):
        dist32.distillation_loss(
            torch.tensor(1.0), z64.float(), tb64.float(), pred64, idm64
        )
    with pytest.raises(ValueError, match=">= 1 column"):
        dist32.select_prag_teacher_branch(z64.float(), tb64.float(), pred64, idm64, u_world=torch.zeros(4, 0))
    with pytest.raises(ValueError, match="sample_weights"):
        dist32.distillation_loss(
            c64.detach().float(), z64.float(), tb64.float(), pred64, idm64, sample_weights=torch.ones(5)
        )

