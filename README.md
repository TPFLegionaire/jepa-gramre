# jepa-gramreg

Controllability-Gramian spectral regularization, multi-chart manifold atlases, and cached-plan drift triggers for Joint-Embedding Predictive Architecture (JEPA) world models.

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25316851.svg)](https://doi.org/10.5281/zenodo.25316851)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Lean 4.36.0](https://img.shields.io/badge/Lean-4.36.0%20(6%20theorems%2C%200%20sorry)-blue.svg)](lean/)
[![Version](https://img.shields.io/badge/Release-v0.3.0-16a34a.svg)](pyproject.toml)

<p align="center">
  <img src="docs/assets/card1_pixel_rollout_comparison.gif" alt="Closed-loop 64x64 RGB CartPole stabilization under moving visual distractors: Balanced-GramReg keeps the pole upright while isotropic LeJEPA SIGReg drops it" width="840" />
</p>
<p align="center">
  <em>v0.1.0 Upright Stabilization: Closed-loop 64x64 RGB CartPole control from raw camera pixels with three high-contrast bouncing distractor sprites. Isotropic whitening (LeJEPA / SIGReg, left, 0.0% success) crushes the unstable tilt signal beneath distractor variance and drops the pole. Balanced-GramReg (right, 82.3% success across 5 seeds) amplifies controllable unstable directions, suppresses the distractor nullspace, and holds the pole upright.</em>
</p>

## What this package does

`jepa-gramreg` is a pure-PyTorch plugin layer for action-conditioned JEPA world models. It imports directly into [`facebookresearch/eb_jepa`](https://github.com/facebookresearch/eb_jepa), [`galilai-group/lejepa`](https://github.com/galilai-group/lejepa), [`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm), and [`galilai-group/stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel).

Self-supervised world models predict future states in an abstract embedding space rather than reconstructing every camera pixel. To stop the encoder from collapsing every input to the same constant vector, standard libraries add an isotropic variance and covariance penalty (`VICReg` or `SIGReg`) that forces every embedding axis to have equal unit variance ($\Sigma_z \to I_D$).

Equal variance works well for static image classification and stable tabletop pushing. It breaks continuous physical control across three failure walls, which `jepa-gramreg` solves across three modular layers:

1. **Unstable balance under visual clutter (`v0.1.0` `BalancedGramReg`):** An unstable tilt grows exponentially over $H$ prediction steps, so forcing unit variance forces the encoder to shrink small initial tilt angles exponentially by $|\lambda_{\max}|^{-H}$ while giving background clutter equal variance. `BalancedGramReg` shapes latent covariance toward a floor-anchored, log-tempered **Controllability Gramian** $\Sigma_{\text{Gram}} = U_{\text{ctrl}} \operatorname{diag}(w) U_{\text{ctrl}}^\top$ and quenches uncontrollable distractor nullspaces.
2. **Dead-end detours and mid-episode disturbances (`v0.2.0` `WaypointAdapter` + `BlockSumRoundTripDriftTrigger`):** Fast `<0.5 ms` action operators get trapped inside U-shaped dead-end walls, while querying a global reachability graph at every step is computationally expensive. `WaypointAdapter` tracks episode-start topological waypoints at `<0.2 ms` per step and uses identifiable $k$-step action block-sums to re-query the global graph only when an external shove or dynamic obstacle deflects the agent (`90.8%` RGB goal reach at **`5.0x` fewer global planner calls**).
3. **Full $360^\circ$ rotary swing-up on closed manifolds (`v0.3.0` `AtlasGramReg` + `LocalChartLQRAtlas`):** Across a full $360^\circ$ circle ($S^1$), any single global linear control matrix cancels $+B_z(0^\circ)$ at the top against $-B_z(180^\circ)$ at the bottom ($\oint_{S^1} \frac{\partial h}{\partial \theta}\,d\theta = 0$). `AtlasGramReg` partitions the embedding manifold into overlapping local coordinate charts via farthest-point seeding, lifting `180-degree` downward-to-upright RGB swing-up under moving distractors from `3.4%` (single-chart GramReg) and `16.2%` (`SIGReg`) to **`66.2%` across 5 seeds** (`96.9%` to `100.0%` on converged chart seeds).

## Plain-English guide

### 1. Balancing a falling broomstick in front of flashing televisions (`BalancedGramReg`)

Imagine balancing an upright broomstick on the palm of your hand while three brightly colored televisions flash behind it. To keep the broomstick upright, your eyes must spot tiny millimeter tilts at the top of the stick immediately, and you must ignore the televisions because moving your hand does not control what appears on the screens.

Standard JEPA training forces every axis of the neural network's memory to have the same fixed size of `1.0`. Because a falling broomstick accelerates rapidly over time, squeezing its huge future motion into a box of size `1.0` forces the network to zoom way out on the broomstick axis, making early tilts invisible. Meanwhile, the flashing televisions also get stretched to size `1.0`, tricking the planner into chasing television colors instead of catching the stick.

`BalancedGramReg` tests which directions in memory actually respond when the motors push. Directions that do not respond to the motors (the televisions) get shrunk toward zero. Fast-falling physical directions get an amplified budget so tiny tilts stay sharp, while slower physical directions keep a guaranteed floor of `1.0` so nothing controllable gets lost.

<p align="center">
  <img src="docs/assets/card2_architecture_diagram.png" alt="Geometric comparison between isotropic SIGReg whitening and Balanced-GramReg controllability-Gramian shaping" width="840" />
</p>

### 2. Driving around U-shaped cul-de-sacs without recalculating GPS every millisecond (`DriftTrigger`)

Suppose your destination sits straight ahead on the other side of a brick cul-de-sac wall. A greedy reflex driver steers straight toward the destination beacon and gets stuck nose-first against the brick wall. Checking whether one step of driving obeys the laws of physics does not warn you before entering the cul-de-sac, because driving *into* an open cul-de-sac obeys normal road physics until the bumper hits the bricks (`0.0%` early warning).

Instead, a smart driver computes one coarse map route around the wall at the start of the trip (`WaypointAdapter`), follows the waypoints rapidly with reflexes, and checks a 4-step **odometer sum** (`BlockSumRoundTripDriftTrigger`): *"Did my last four steering inputs add up to the total movement I actually observed?"* If a sudden crosswind or obstacle shoves the car off course, the 4-step sum disagrees and triggers a fresh GPS route immediately, cutting global map queries by **`5.0x`**.

<p align="center">
  <img src="docs/assets/card5_umaze_drift_comparison.gif" alt="64x64 RGB U-Maze with moving distractors and outer-corridor crosswind shove: Naive 1-Step Gate gets trapped while WaypointAdapter + DriftTrigger detours, detects the shove, replans, and reaches the goal" width="760" />
</p>

### 3. Swinging a heavy pendulum all the way up from the bottom (`AtlasGramReg`)

When a pendulum hangs straight down at `180 degrees`, pushing the motor clockwise moves the tip to the **left**. When the same pendulum stands straight up at `0 degrees`, pushing the motor clockwise moves the tip to the **right**. If a neural network tries to fit **one single average rule** across the entire `360-degree` circle, "pushing clockwise moves left" and "pushing clockwise moves right" cancel out to zero (`3.4%` success).

`AtlasGramReg` divides the circle into eight local neighborhoods (like a map atlas of local city street grids instead of one distorted flat globe) and applies `BalancedGramReg` separately inside each neighborhood, with gravity-cancelling handoffs from the bottom all the way to the top.

<p align="center">
  <img src="docs/assets/card6_atlas_360_swingup.gif" alt="64x64 RGB 180-degree downward-to-upright swing-up with 3 moving distractors: LeJEPA SIGReg fails near the bottom while Atlas-GramReg swings up through 90 degrees and locks upright" width="760" />
</p>

## Formal vs. empirical scope

To keep machine-checked algebra separate from non-convex deep-learning experiments, the table below lists what the Lean 4.36.0 kernel proves (`6` theorems, `0 sorry`) versus what PyTorch benchmarks measure.

| Claim or property | Verification method | Exact assumptions and scope | Source files |
| :--- | :--- | :--- | :--- |
| **Theorem 1:** Isotropic whitening ($\Sigma_z = I$) forces squared inverse-dynamics Lipschitz gain to grow exponentially $\ge (p/q)^{2H} \ge 1 + 2Hq$ on any unstable rational mode $p/q > 1$. | **Lean 4.36.0 kernel** (`0 sorry`, core `Nat`, axioms: `propext`, `Quot.sound`) | Discrete rational variance identity $e_{\text{num}}^2 v_H = e_{\text{den}}^2 v_0$. | [`lean/ProblemStatement.lean`](lean/ProblemStatement.lean), [`lean/Proof.lean`](lean/Proof.lean) |
| **Theorem 2:** Un-tempered raw Gramian targets starve secondary controllable modes, bounding slow-mode trace share by $v_{\text{slow}} / (v_{\text{fast}} + v_{\text{slow}}) \le 1 / (M + 1)$. | **Lean 4.36.0 kernel** (`0 sorry`, zero external Mathlib dependencies) | Multi-mode dominance ratio $M \cdot v_{\text{slow}} \le v_{\text{fast}}$. | [`lean/Proof.lean`](lean/Proof.lean) |
| **Theorem 3:** Floor-anchored `Balanced-GramReg` achieves non-collapse, unstable gain amplification ($w_{\text{slow}} < w_{\text{fast}}$), and slow-mode trace floor $\ge 1 / (K + 2)$. | **Lean 4.36.0 kernel** (`0 sorry`, zero external Mathlib dependencies) | Tempered excess $0 < \delta_{\text{fast}} \le K \cdot v_{\text{floor}}$. | [`lean/Proof.lean`](lean/Proof.lean) |
| **Theorem 4 (`v0.2`):** Any local forward-inverse gate inside an open dead-end pocket ($y + a \le L < y_{\text{goal}}$) has exact zero model discrepancy while shrinking Euclidean goal distance. | **Lean 4.36.0 kernel** (`0 sorry`, core `Nat`) | Piecewise pocket clamping dynamics `PocketTrueStep L y a`. | [`lean/DriftStatement.lean`](lean/DriftStatement.lean), [`lean/DriftProof.lean`](lean/DriftProof.lean) |
| **Theorem 5 (`v0.2`):** Per-step inverse dynamics over $k \ge 2$ steps is unidentifiable under nullspace shifts $(a_1 + \delta, a_2 - \delta)$, whereas the action block-sum $a_1 + a_2$ uniquely detects non-zero external drift $w \neq 0$. | **Lean 4.36.0 kernel** (`0 sorry`, core `Int`) | Additive linear block transition $z_{\text{end}} - z_{\text{start}} = b(a_1 + a_2) + w$. | [`lean/DriftProof.lean`](lean/DriftProof.lean) |
| **Theorem 6 (`v0.3`):** Around any closed periodic cycle $h_N = h_0$ (discrete $S^1$), global tangent increments sum identically to zero, whereas a two-chart atlas at any separated posture $h_m \neq h_0$ preserves strictly positive squared sensitivity on both charts. | **Lean 4.36.0 kernel** (`0 sorry`, core `Int`) | Periodic discrete embedding $h: \mathbb{N} \to \mathbb{Z}$ with $h_N = h_0$ and $h_m \neq h_0$. | [`lean/AtlasStatement.lean`](lean/AtlasStatement.lean), [`lean/AtlasProof.lean`](lean/AtlasProof.lean) |
| **Nonlinear RGB ConvNet control across 5 seeds (`11, 23, 37, 53, 71`):** `100.0%` upright RGB Pendulum, `82.3%` upright RGB CartPole, `90.8%` RGB U-Maze drift recovery (`5.0x` fewer graph calls), and `66.2%` RGB `180-deg` Swing-Up (`vs 16.2% SIGReg, 3.4% Global-GramReg`). | **Empirical PyTorch** (`64x64` RGB pairs with high-contrast moving distractors) | Continuous Adam optimization over nonlinear CoordConv encoders; Lean does not verify non-convex SGD trajectories. | [`benchmarks/`](benchmarks/), [`results/`](results/) |
| **High-dimension ViT and mixed-precision numerical guards:** zero `NaN` backward gradients at `D = 512 >> m*H = 64` and `B = 32 < D` across `fp32`, `bf16`, CUDA (TF32 off), and Apple MPS CPU fallback. | **Automated `pytest` suite** (`10/10` unit tests + `autograd.gradcheck`) | `float64` low-rank SVD and Lorentzian-damped `eigh`, Ledoit-Wolf shrinkage, and step-45 DARE residual guard (`<= 1e-4`). | [`src/jepa_gramreg/numerics.py`](src/jepa_gramreg/numerics.py), [`tests/`](tests/) |

## Benchmark evidence (5 seeds: `11, 23, 37, 53, 71`)

### v0.1.0: Unstable upright continuous control under visual distractors

| Environment | LeJEPA / SIGReg | EP-IDM + SIGReg | AnisoWM (learned diag) | Raw-GramReg | **Balanced-GramReg (`v0.1`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **12D Multi-Mode Unstable Plant** | `8.5%` | `2.6%` | `20.5%` | `80.9%` (`erank 1.83`) | **`87.8%`** `[80.1, 94.2]` (`erank 2.91`) |
| **64x64 RGB InvertedPendulum + 3 Moving Distractors** | `1.1%` | `3.0%` | `3.6%` | n/a | **`100.0%`** `[100.0, 100.0]` |
| **64x64 RGB CartPole + 3 Moving Distractors** | `0.0%` | `0.8%` | `0.2%` | n/a | **`82.3%`** `[65.0, 95.5]` (`erank 3.57`) |

<p align="center">
  <img src="docs/assets/card4_benchmark_ci_bars.png" alt="5-seed 95% confidence interval stabilization rates across 12D Multi-Mode, RGB InvertedPendulum, and RGB CartPole" width="840" />
</p>

<p align="center">
  <img src="docs/assets/card3_horizon_and_rank_curves.png" alt="Horizon scaling and Roy-Vetterli effective rank comparison showing raw Gramian rank starvation versus Balanced-GramReg spectral floor" width="840" />
</p>

<p align="center">
  <img src="docs/assets/card1_pixel_rollout_filmstrip.png" alt="Frame-by-frame RGB CartPole rollout filmstrip comparing SIGReg pole collapse against Balanced-GramReg stabilization" width="840" />
</p>

### v0.2.0: 64x64 RGB U-Maze detour + outer-corridor crosswind shove

| Planner strategy | RGB Goal Reach Rate (5 seeds) | Global Graph Calls / Episode | Compute Reduction |
| :--- | :---: | :---: | :---: |
| **Direct Search-Free Actor (`<0.2 ms`)** | `0.0%` | `0.0` | Trapped in U-pocket |
| **Naive 1-Step Round-Trip Gate + Local CEM** | `0.0%` | `0.0` | Blind pre-contact + CEM local minimum |
| **Every-Step Global Reachability Graph** | `98.3%` | `17.0` | `1.0x` baseline |
| **`WaypointAdapter` + `BlockSumRoundTripDriftTrigger` (`v0.2`)** | **`90.8%`** | **`3.4`** | **`5.0x` fewer global graph calls** |

<p align="center">
  <img src="docs/assets/card5_umaze_drift_summary.png" alt="5-seed 64x64 RGB U-Maze goal reach rate and 5.0x reduction in global graph planner calls via BlockSumRoundTripDriftTrigger" width="840" />
</p>

### v0.3.0: 64x64 RGB `180-degree` downward-to-upright swing-up + 3 moving distractors

| Regularizer (shared 5-chart affine LQR evaluation on `SIGReg` & `Atlas-GramReg`) | `180-deg` RGB Swing-Up Success (5 seeds) | `cos(theta)` Hemisphere Probe $R^2$ | Peak Seed Success |
| :--- | :---: | :---: | :---: |
| **Single-Chart Global `Balanced-GramReg`** ($S^1$ cancellation) | `3.4%` | `0.059` | `14.1%` |
| **LeJEPA / `SIGReg`** (isotropic unit covariance) | `16.2%` | `0.465` | `34.4%` |
| **`Atlas-GramReg` (`v0.3`, 8 local $S^1$ charts)** | **`66.2%`** (`4.1x` vs `SIGReg`) | **`0.787`** (up to `0.996`) | **`100.0%`** (`3/5` seeds at `96.9%-100%`) |

<p align="center">
  <img src="docs/assets/card6_atlas_360_summary.png" alt="5-seed 64x64 RGB 180-degree downward-to-upright swing-up and S1 hemisphere cos(theta) linear-probe R2 comparing SIGReg, Single-Chart Global GramReg, and Atlas-GramReg" width="840" />
</p>

## Architecture

```mermaid
flowchart LR
    subgraph Global["Global Topological Planner (Episode Start)"]
        P["Reachability Graph (e.g. Preplay BVP)"]
    end

    subgraph Mid["Mid-Level Planner Bridge (jepa-gramreg v0.2)"]
        WA["WaypointAdapter + DirectedLatentMetric"]
        DT["BlockSumRoundTripDriftTrigger (k-step action sum)"]
    end

    subgraph Low["Low-Level Stabilizing World Model (jepa-gramreg v0.1 + v0.3)"]
        BG["BalancedGramReg / AtlasGramReg (8 local charts)"]
        LQR["Guarded float64 DARE + Affine Gravity-Compensated LQR"]
    end

    P -->|"Coarse waypoints [z_w1 ... z_wm]"| WA
    WA -->|"Active subgoal z_wk"| LQR
    LQR -->|"Continuous torque u_t"| Plant["Unstable Visual Plant + Distractors"]
    Plant -->|"RGB frames"| BG
    BG -->|"Nullspace-quenched latent z_t"| DT
    DT -->|"Replan only on physical drift (5.0x fewer calls)"| P
```

## Installation

Install the package from a local clone with `pip`:

```bash
git clone https://github.com/TPFLegionaire/jepa-gramre.git
cd jepa-gramre
pip install -e .

# Include pytest for running the verification suite:
pip install -e ".[dev]"
```

The Python wheel requires only `torch>=2.1` and `numpy>=1.24`. It contains no local CUDA wheel pins (`+cuXXX`) and does not require Lean or `elan` at runtime.

## Quickstart and ecosystem integration

### 1. Drop-in replacement in `facebookresearch/eb_jepa`

In `EB-JEPA` (`AC-Video-JEPA`, Equation 13), replace isotropic `alpha * L_var + beta * L_cov` with `EBJEPAGramRegLoss`:

```python
from jepa_gramreg import EBJEPAGramRegLoss

criterion = EBJEPAGramRegLoss(
	pred_coeff=1.0,
	gramreg_coeff=1.2,
	idm_coeff=1.0,
	horizon=6,
)

loss, logs = criterion(
	z_t=z_t,             # [B, D] current latent (fp32, fp16, or bf16)
	a_t=a_t,             # [B, m] continuous action
	z_next=z_next,       # [B, D] next latent
	z_next_pred=z_pred,  # [B, D] predictor output
	a_t_pred=idm_pred,   # [B, m] optional inverse-dynamics prediction
)
loss.backward()
```

### 2. Drop-in regularizer in `galilai-group/lejepa` (`bfloat16`-safe)

```python
from jepa_gramreg import LeJEPAGramRegLoss

reg_fn = LeJEPAGramRegLoss(horizon=6, temper_alpha=0.25, nullspace_weight=0.40)
reg_loss = reg_fn(z_t, a_t, z_next)
reg_loss.backward()
```

### 3. Multi-chart `AtlasGramReg` for $360^\circ$ rotary manifolds (`v0.3.0`)

```python
from jepa_gramreg import AtlasGramReg, fit_affine_dynamics_ridge, solve_discrete_lqr_guarded

atlas_reg = AtlasGramReg(
	num_charts=8,
	chart_coord_dim=4,
	horizon=5,
	nullspace_weight=0.50,
	global_spread_weight=0.35,
)
loss, diag = atlas_reg(z_t, a_t, z_next, return_diagnostics=True)
loss.backward()
```

### 4. Cached-plan drift invalidation (`WaypointAdapter` + `BlockSumRoundTripDriftTrigger`, `v0.2.0`)

```python
from jepa_gramreg import (
	AsymmetricQuasimetricHead,
	BlockSumRoundTripDriftTrigger,
	WaypointAdapter,
)

metric = AsymmetricQuasimetricHead(latent_dim=32)
drift = BlockSumRoundTripDriftTrigger(latent_dim=32, action_dim=2, block_size=4, threshold=0.35)

adapter = WaypointAdapter(
	fast_actor=lambda z, z_wp: fast_policy(z, z_wp),
	metric=metric,
	drift_trigger=drift,
	arrival_radius=0.20,
)
adapter.set_waypoints(global_graph_waypoints, initial_z=z0)
step_result = adapter.act(z0)
if step_result.needs_global_replan:
	# Re-query the global reachability planner only on confirmed trajectory drift
	pass
```

## Reproducing unit tests, Lean 4 proofs, and RTX 3090 benchmarks

```bash
# 1. Run all 10 Python unit tests (ViT D=512 >> m*H=64, B=32 < D, bf16, gradcheck, guarded DARE, DriftTrigger, AtlasGramReg)
pytest -q

# 2. Compile and audit all 6 Lean 4.36.0 theorems (0 sorry, core Nat/Int, ~3 seconds, zero Mathlib download)
python scripts/verify_lean_zero_sorry.py

# 3. Reproduce the Paper #2 Gate probes and 5-seed v0.2 / v0.3 RGB benchmarks + animated GIFs
python benchmarks/paper2_gate_probe.py
python benchmarks/v02_v03_visual_benchmarks.py
```

## Lineage, related repositories, and acknowledgments

`jepa-gramreg` builds directly on the open-source JEPA, world-modeling, and control-theory literature. We thank the authors and maintainers of the following works and repositories:

### Foundational JEPA architectures and open-source libraries
- **I-JEPA & V-JEPA 2:** Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, Mike Rabbat, Yann LeCun, Nicolas Ballas, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes, Koustuv Sinha, Artem Zholus, and collaborators at Meta FAIR (*I-JEPA*, CVPR 2023, [`arXiv:2301.08243`](https://arxiv.org/abs/2301.08243); *V-JEPA 2*, 2025, [`arXiv:2506.09985`](https://arxiv.org/abs/2506.09985)).
- **EB-JEPA (`facebookresearch/eb_jepa`):** Basile Terver, Randall Balestriero, Megi Dervishi, David Fan, Quentin Garrido, Tushar Nagarajan, Koustuv Sinha, Wancong Zhang, Mike Rabbat, Yann LeCun, and Amir Bar (*A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures*, 2026, [`arXiv:2602.03604`](https://arxiv.org/abs/2602.03604), [GitHub](https://github.com/facebookresearch/eb_jepa), Apache-2.0).
- **LeJEPA (`galilai-group/lejepa`):** Randall Balestriero and Yann LeCun (*LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*, 2025, [`arXiv:2511.08544`](https://arxiv.org/abs/2511.08544), [GitHub](https://github.com/galilai-group/lejepa)).
- **LeWorldModel & stable-worldmodel (`lucas-maes/le-wm`, `galilai-group/stable-worldmodel`):** Lucas Maes, Quentin Le Lidec, Damien Scieur, Luiz Facury, Nassim Massaudi, Ayush Chaurasia, Francesco Capuano, Richard Gao, Taj Gillin, Dan Haramati, Yann LeCun, and Randall Balestriero (*LeWorldModel*, 2026, [`arXiv:2603.19312`](https://arxiv.org/abs/2603.19312), [GitHub](https://github.com/lucas-maes/le-wm); *stable-worldmodel*, 2026, [`arXiv:2605.21800`](https://arxiv.org/abs/2605.21800), [GitHub](https://github.com/galilai-group/stable-worldmodel), MIT).
- **DINO-WM (`gaoyuezhou/dino_wm`):** Gaoyue Zhou, Hengkai Pan, Yann LeCun, and Lerrel Pinto (*DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning*, 2024, [`arXiv:2411.04983`](https://arxiv.org/abs/2411.04983), [GitHub](https://github.com/gaoyuezhou/dino_wm)).

### Anisotropic regularization, identifiability, and manifold geometry
- **AnisoWM:** H. Kang et al. (*AnisoWM: Learnable Anisotropic Regularization for World Models*, 2026, `arXiv:2609.37441`).
- **EP-IDM:** M. Toso et al. (*EP-IDM: Action-Grounded Latent World Models via Inverse Dynamics Regularization*, 2026, `arXiv:2610.07540`).
- **LeJEPA phase transitions & identifiability (`klindtlab/lejepa-identifiability`):** David Klindt and collaborators (*From Gas to Solid: Phase Transitions in Isotropic LeJEPA Representations*, 2026, `arXiv:2605.26379`).
- **Representation topology in V-JEPA 2:** Vishal Das and Vivek Khetan (*Topology Governs Steerability: Geometry and Causal Control of Physical Variables in V-JEPA 2*, 2026, `arXiv:2612.18975`).
- **Spectral entropy effective rank:** Olivier Roy and Martin Vetterli (*The Effective Rank: A Measure of Effective Dimensionality*, EUSIPCO 2007).

### Search-free actors, topological planning, and round-trip consistency
- **Preplay:** Zihan Jin, Shawn Li, Yuehan Qin, Defu Cao, and Yue Zhao (*Don't Shoot from One End: A Preplay Planner for Frozen JEPA World Models*, 2026, `arXiv:2612.21260`).
- **Round-Trip Check:** Huiyuan Tian, Chih-Yung Wen, and Shijian Li (*A Plan or an Adversarial Example? A Round-Trip Check for Latent World Models*, 2026, `arXiv:2611.27124`).
- **INTACT (`zju3dv/INTACT-JEPA`):** Junhan Sun, Qizhao Geng, Jiawei Du, Haoyan Xu, Yuchen Wang, Yuke Zhu, Hao Zhao, Guofeng Zhang, and collaborators (*INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models*, 2026, `arXiv:2607.26056`).
- **Fast-JEPA & Fast-LeWorldModel (`Yuntian-Gao/Fast-LeWorldModel`):** Yao Zhang, Bin Yu, Shijie Lian, Haishan Liu, Changti Wu, Yu Wu, and Kai Chen (*Fast-JEPA*, 2026, `arXiv:2611.25927`); Yuntian Gao (`arXiv:2606.26217`).
- **Drift-JEPA & InSpatio-R2S2R (`inspatio/InSpatio-R2S2R`):** Menghao Yin, Jiaju Yin, Ke Zhang, Kangye Ji, Zhenhui Zhang, Taoguang Dai, Xiyue Dong, and Renjing Xu (*Drift-JEPA*, 2026, `arXiv:2612.22331`); InSpatio Team (`arXiv:2612.21930`).
- **Community pedagogy:** `@paradite_` for the widely shared 0%-to-100% visual taxonomy of encoder-predictor-planner JEPA pipelines.

## Citation

If you use `jepa-gramreg`, `Balanced-GramReg`, `BlockSumRoundTripDriftTrigger`, or `Atlas-GramReg` in academic or industrial work, cite:

```bibtex
@misc{boissiere2026balancedgramreg,
  title        = {Balanced-GramReg: Reconciling Collapse Prevention and Unstable Continuous Control in Joint-Embedding Predictive Architectures},
  author       = {Boissiere, Manuel},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25316851},
  url          = {https://zenodo.org/records/25316851}
}
```

## License

Released under the [MIT License](LICENSE). External model weights and third-party repositories retain their own upstream licenses (`Apache-2.0`, `MIT`, or `CC-BY-NC-4.0`); `jepa_gramreg.require_upstream_license_opt_in` enforces explicit user acknowledgment before loading restricted third-party checkpoints.
