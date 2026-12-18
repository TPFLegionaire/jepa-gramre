# `jepa-gramreg`

**Controllability-Gramian Spectral Regularization, Directed Latent Metrics, and Cached-Plan Drift Adapters for JEPA World Models**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25316851.svg)](https://doi.org/10.5281/zenodo.25316851)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Lean 4.36.0](https://img.shields.io/badge/Lean-4.36.0%20(0%20sorry)-blue.svg)](lean/)

`jepa-gramreg` is a lightweight, drop-in PyTorch plugin layer designed to plug directly into [`facebookresearch/eb_jepa`](https://github.com/facebookresearch/eb_jepa) (`arXiv:2602.03604`), [`rbalestr-lab/lejepa`](https://github.com/rbalestr-lab/lejepa) (`arXiv:2511.08544`), and action-conditioned world models (`stable-worldmodel` / `le-wm`).

Standard collapse-prevention regularizers (`VICReg` covariance/variance penalties and `SIGReg` isotropic Gaussian sketching) whiten all latent dimensions toward isotropic unit covariance ($\Sigma_z \to I_D$). On open-loop unstable plants ($|\lambda_{\max}(A)| > 1$, such as inverted pendulums, cartpoles, bipedal balance, and attitude control), isotropic whitening exponentially compresses unstable rollout displacements by $|\lambda_{\max}|^{-H}$, starving inverse-dynamics and LQR control sensitivity. `BalancedGramReg` replaces $\Sigma_z \to I_D$ with a basis-invariant, log-tempered finite-horizon controllability-Gramian target $\Sigma_{\text{Gram}} = U_{\text{ctrl}} \operatorname{diag}(w) U_{\text{ctrl}}^\top$ while quenching uncontrollable visual-distractor nullspaces.

---

## Formal vs. Empirical Scope

To prevent ambiguity between machine-checked algebraic theorems and continuous deep-learning optimization, the table below separates what is formally verified in the Lean 4.36.0 kernel from what is empirically benchmarked in PyTorch:

| Claim / Property | Verification Layer | Exact Scope & Assumptions | Location |
| :--- | :--- | :--- | :--- |
| **Theorem 1:** Isotropic whitening (`Sigma_z = I`) induces exponential inverse-Lipschitz blow-up $\ge (p/q)^{2H} \ge 1 + 2Hq$ on unstable modes $p/q > 1$ | **Lean 4.36.0 Kernel** (`0 sorry`, axioms: `propext`, `Quot.sound` / core `Nat`) | Exact discrete rational/natural variance scaling identity `e_num^2 * vH = e_den^2 * v0` | [`lean/ProblemStatement.lean`](lean/ProblemStatement.lean), [`lean/Proof.lean`](lean/Proof.lean) |
| **Theorem 2:** Un-tempered raw Gramian targets starve secondary controllable modes (`v_slow / (v_fast + v_slow) <= 1 / (M + 1)`) | **Lean 4.36.0 Kernel** (`0 sorry`, zero external Mathlib deps) | Multi-mode dominance ratio `M * v_slow <= v_fast` | [`lean/Proof.lean`](lean/Proof.lean) |
| **Theorem 3:** Floor-anchored log-tempered `Balanced-GramReg` reconciles non-collapse, unstable gain amplification (`w_slow < w_fast`), and secondary-mode trace floor $\ge 1/(K+2)$ | **Lean 4.36.0 Kernel** (`0 sorry`, zero external Mathlib deps) | Bounded tempered excess `0 < delta_fast <= K * v_floor` | [`lean/Proof.lean`](lean/Proof.lean) |
| **Nonlinear ConvNet / ViT SGD Convergence & Pixel Stabilization** (`100.0%` RGB Pendulum, `82.3%` RGB CartPole under moving distractors vs `0.0%-3.6%` isotropic baselines) | **Empirical PyTorch** (5-seed `64x64` RGB + standard continuous-control benchmarks) | Continuous Adam/AdamW optimization over nonlinear encoders; Lean does **not** verify non-convex SGD trajectories | Zenodo [`10.5281/zenodo.25316851`](https://doi.org/10.5281/zenodo.25316851) |
| **High-Dimension ViT & Mixed-Precision Numerical Safety** (`D = 256..1536 >> m*H`, `B < D`, `bf16` / `fp16` / Apple MPS / CUDA TF32) | **Unit-Tested Numerics** (`pytest` CPU/CUDA/MPS guardrails) | `float64` (`allow_tf32=False`) low-rank SVD / Lorentzian-damped `eigh`, Ledoit-Wolf shrinkage, and step-45 DARE residual guard (`<= 1e-4`) | [`src/jepa_gramreg/numerics.py`](src/jepa_gramreg/numerics.py), [`tests/`](tests/) |

---

## Installation

```bash
pip install -e .
# With pytest test suite:
pip install -e ".[dev]"
```

Pure Python + PyTorch (`torch>=2.1`, `numpy>=1.24`). No local CUDA version pins (`+cuXXX`) and no `elan` / Lean binary required to install or run the Python package.

---

## Drop-In Ecosystem Usage

### 1. With `facebookresearch/eb_jepa` (`AC-Video-JEPA`, `arXiv:2602.03604`)

Replace isotropic `alpha * L_var + beta * L_cov` in `AC-Video-JEPA` (Eq. 13) with `EBJEPAGramRegLoss`:

```python
from jepa_gramreg import EBJEPAGramRegLoss

criterion = EBJEPAGramRegLoss(
    pred_coeff=1.0,
    gramreg_coeff=1.2,
    idm_coeff=1.0,
    horizon=6,
)

loss, logs = criterion(
    z_t=z_t,               # [B, D] current latent (fp32, fp16, or bf16)
    a_t=a_t,               # [B, m] applied continuous action
    z_next=z_next,         # [B, D] next latent
    z_next_pred=z_pred,    # [B, D] predictor rollout
    a_t_pred=idm_pred,     # [B, m] optional inverse-dynamics prediction
)
loss.backward()
```

### 2. With `rbalestr-lab/lejepa` (`arXiv:2511.08544`, `bfloat16`-safe)

```python
from jepa_gramreg import LeJEPAGramRegLoss

# Safe under bf16 mixed precision and ViT dimensions D=512..1536 with batch size B < D
reg_fn = LeJEPAGramRegLoss(horizon=6, temper_alpha=0.25, nullspace_weight=0.40)
reg_loss = reg_fn(z_t, a_t, z_next)
reg_loss.backward()
```

### 3. Frozen Pretrained JEPA Checkpoints (`NullspaceGramianAdapter`)

When retraining a large pretrained JEPA backbone is undesirable, fit a post-hoc controllable-subspace projection in seconds on frozen `(z_t, a_t, z_next)` transitions:

```python
from jepa_gramreg import NullspaceGramianAdapter, require_upstream_license_opt_in

# Explicit license opt-in guard prevents silent CC-BY-NC-4.0 / GPL contamination in MIT pipelines
require_upstream_license_opt_in("external/checkpoint-name", "Apache-2.0")

adapter = NullspaceGramianAdapter(in_dim=512, out_dim=8, horizon=6)
stats = adapter.fit_closed_form(z_t_frozen, a_t, z_next_frozen)
z_ctrl = adapter(z_t_frozen)
u_lqr = -(z_ctrl @ adapter.lqr_gain.T)
```

### 4. Topological Waypoints & Cached-Plan Drift Invalidation (`WaypointAdapter`)

Couples episode-start topological reachability planners (such as `Preplay`, `arXiv:2612.21260`) to `<0.5 ms` local controllers using asymmetric `DirectedLatentMetric` costs and identifiable `k`-step action block-sum drift triggers (after Tian et al., `arXiv:2611.27124`):

```python
from jepa_gramreg import (
    AsymmetricQuasimetricHead,
    BlockSumRoundTripDriftTrigger,
    WaypointAdapter,
)

metric = AsymmetricQuasimetricHead(latent_dim=32)
drift = BlockSumRoundTripDriftTrigger(latent_dim=32, action_dim=2, block_size=4, threshold=0.45)

adapter = WaypointAdapter(
    fast_actor=lambda z, z_wp: fast_policy(z, z_wp),
    metric=metric,
    drift_trigger=drift,
    arrival_radius=0.20,
)
adapter.set_waypoints(global_graph_waypoints, initial_z=z0)
step_out = adapter.act(z0)
if step_out.needs_global_replan:
    # Re-query global boundary-value / reachability graph only on genuine trajectory drift
    ...
```

---

## Verifying Unit Tests & Lean 4.36.0 Proofs

```bash
# Run Python unit tests (ViT D=512 >> m*H, bf16, guarded Riccati, planner interfaces)
pytest -q

# Verify Lean 4.36.0 proofs (0 sorry, standard kernel axioms only; ~3 seconds, zero Mathlib download)
python scripts/verify_lean_zero_sorry.py
```

## Citation

```bibtex
@misc{boissiere2026balancedgramreg,
  title  = {Balanced-GramReg: Reconciling Collapse Prevention and Unstable Continuous Control in Joint-Embedding Predictive Architectures},
  author = {Boissiere, Manuel},
  year   = {2026},
  doi    = {10.5281/zenodo.25316851},
  url    = {https://zenodo.org/records/25316851}
}
```
