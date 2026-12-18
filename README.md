# jepa-gramreg

Controllability-Gramian spectral regularization, asymmetric latent metrics, and cached-plan drift triggers for Joint-Embedding Predictive Architecture (JEPA) world models.

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25316851.svg)](https://doi.org/10.5281/zenodo.25316851)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Lean 4.36.0](https://img.shields.io/badge/Lean-4.36.0%20(0%20sorry)-blue.svg)](lean/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)

<p align="center">
  <img src="docs/assets/card1_pixel_rollout_comparison.gif" alt="Closed-loop 64x64 RGB CartPole stabilization under moving visual distractors: Balanced-GramReg keeps the pole upright while isotropic LeJEPA SIGReg drops it" width="840" />
</p>
<p align="center">
  <em>Closed-loop 64x64 RGB CartPole control from raw camera pixels with three high-contrast bouncing distractor sprites. Isotropic whitening (LeJEPA / SIGReg, left, 0.0% success) crushes the unstable tilt signal beneath distractor variance and drops the pole. Balanced-GramReg (right, 82.3% success across 5 seeds) amplifies controllable unstable directions, suppresses the distractor nullspace, and holds the pole upright.</em>
</p>

## What this package does

`jepa-gramreg` is a pure-PyTorch plugin layer for action-conditioned JEPA world models. It imports directly into [`facebookresearch/eb_jepa`](https://github.com/facebookresearch/eb_jepa), [`galilai-group/lejepa`](https://github.com/galilai-group/lejepa), [`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm), and [`galilai-group/stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel).

Modern self-supervised world models predict future states in an abstract embedding space rather than reconstructing every camera pixel. To stop the encoder from collapsing every input to the same constant vector, standard libraries add an isotropic variance and covariance penalty (`VICReg` or `SIGReg`) that forces every embedding axis to have equal unit variance ($\Sigma_z \to I_D$).

Equal variance works well for static image classification and stable tabletop pushing. It breaks open-loop unstable machines such as inverted pendulums, cartpoles, bipedal robots, rockets, and quadrotors. Because an unstable tilt grows exponentially over $H$ prediction steps, forcing the embedding back to unit variance forces the encoder to shrink small initial tilt angles exponentially by $|\lambda_{\max}|^{-H}$. At the same time, unpredictable background motion receives the same unit variance budget as the physical body you need to steer.

`jepa-gramreg` replaces isotropic whitening with **Balanced-GramReg**:
1. It estimates local latent dynamics $(A_z, B_z)$ and computes the $H$-step finite-horizon **Controllability Gramian** $W_H = \sum_{k=0}^{H-1} A_z^k B_z B_z^\top (A_z^\top)^k$ in guarded `float64` precision.
2. It shapes the embedding covariance toward a basis-invariant, floor-anchored, log-tempered Gramian target $\Sigma_{\text{Gram}} = U_{\text{ctrl}} \operatorname{diag}(w) U_{\text{ctrl}}^\top$ so unstable controllable modes retain high signal-to-noise ratio without starving slower secondary controllable modes.
3. It quenches variance in the orthogonal uncontrollable nullspace $(I - U_{\text{ctrl}} U_{\text{ctrl}}^\top)$ so moving background distractors collapse toward zero instead of hijacking planner costs.
4. It exposes asymmetric directed cost protocols (`DirectedLatentMetric`) and identifiable action block-sum drift detectors (`WaypointAdapter` and `BlockSumRoundTripDriftTrigger`) so fast sub-millisecond controllers couple cleanly to global topological reachability planners.

## Plain-English guide

Imagine trying to balance an upright broomstick on the palm of your hand while three brightly colored televisions flash behind it.

To keep the broomstick from falling, your eyes have to notice tiny millimeter tilts at the very top of the stick before gravity pulls it past the point of no return. You also have to ignore the flashing televisions because moving your hand does not control what is on the screens.

A standard JEPA world model learns by compressing the camera feed into a short list of numbers (an embedding). To prevent the neural network from cheating and outputting zeros for everything, standard training rules force every number in that list to spread out equally to a fixed size of `1.0`. That rule creates two failures on unstable machines:

1. **The zoom-out trap on falling objects.** Because a falling broomstick accelerates rapidly over a multi-step prediction window, its future motion covers a huge range. To squeeze that huge future range down into a fixed box of size `1.0`, the network zooms way out on the broomstick axis. Tiny early tilts become microscopic inside the embedding, so the controller cannot feel the stick tipping until it is already crashing.
2. **The distractor trap.** The flashing televisions in the background also get stretched or squeezed to size `1.0`. To a blind planner measuring distances in that embedding space, matching the colors on the background televisions looks three times more urgent than catching the falling broomstick.

**How `jepa-gramreg` fixes both traps:**
During training, `jepa-gramreg` asks a simple physical question of every direction in the embedding space: *"When I move the motors, how strongly does this direction respond over the next few steps?"*
- Directions that do **not** respond to your motors at all (the flashing televisions, clouds, and background clutter) sit in the uncontrollable nullspace. `jepa-gramreg` shrinks them out of the way.
- Fast-falling physical directions (the tipping angle of the broomstick) get an amplified variance budget so small early tilts stay sharp and readable.
- Slower physical directions (such as keeping your feet centered in the room while balancing the stick) keep a guaranteed baseline floor of `1.0` so the fast unstable axis never crowds them out.

<p align="center">
  <img src="docs/assets/card2_architecture_diagram.png" alt="Geometric comparison between isotropic SIGReg whitening and Balanced-GramReg controllability-Gramian shaping" width="840" />
</p>

## Formal vs. empirical scope

To keep machine-checked algebra separate from non-convex deep-learning experiments, the table below lists what the Lean 4.36.0 kernel proves versus what PyTorch benchmarks measure.

| Claim or property | Verification method | Exact assumptions and scope | Source files |
| :--- | :--- | :--- | :--- |
| **Theorem 1:** Isotropic whitening ($\Sigma_z = I$) forces squared inverse-dynamics Lipschitz gain to grow exponentially $\ge (p/q)^{2H} \ge 1 + 2Hq$ on any unstable rational mode $p/q > 1$. | **Lean 4.36.0 kernel** (`0 sorry`, core `Nat`, axioms: `propext`, `Quot.sound`) | Discrete rational variance identity $e_{\text{num}}^2 v_H = e_{\text{den}}^2 v_0$ under open-loop variance growth. | [`lean/ProblemStatement.lean`](lean/ProblemStatement.lean), [`lean/Proof.lean`](lean/Proof.lean) |
| **Theorem 2:** Un-tempered raw Gramian targets starve secondary controllable modes, bounding slow-mode trace share by $v_{\text{slow}} / (v_{\text{fast}} + v_{\text{slow}}) \le 1 / (M + 1)$ as dominance $M \to \infty$. | **Lean 4.36.0 kernel** (`0 sorry`, zero external Mathlib dependencies) | Multi-mode spectral dominance $M \cdot v_{\text{slow}} \le v_{\text{fast}}$. | [`lean/Proof.lean`](lean/Proof.lean) |
| **Theorem 3:** Floor-anchored, bounded-excess `Balanced-GramReg` achieves non-collapse, strict unstable gain amplification ($w_{\text{slow}} < w_{\text{fast}}$), and slow-mode spectral floor $\ge 1 / (K + 2)$. | **Lean 4.36.0 kernel** (`0 sorry`, zero external Mathlib dependencies) | Tempered excess $0 < \delta_{\text{fast}} \le K \cdot v_{\text{floor}}$ anchored above floor $v_{\text{floor}} > 0$. | [`lean/Proof.lean`](lean/Proof.lean) |
| **Nonlinear RGB ConvNet control under moving distractors:** `100.0%` upright stabilization on RGB InvertedPendulum and `82.3%` on RGB CartPole (`96.5%` causal pixel attribution) versus `0.0%` to `3.6%` for isotropic baselines. | **Empirical PyTorch** (5 seeds: `11, 23, 37, 53, 71`, `64x64` RGB pairs) | Continuous Adam optimization over nonlinear CoordConv encoders; Lean does not verify non-convex SGD convergence. | Zenodo [`10.5281/zenodo.25316851`](https://doi.org/10.5281/zenodo.25316851) |
| **High-dimension ViT and mixed-precision numerical guards:** zero `NaN` backward gradients at `D = 512 >> m*H = 64` and `B = 32 < D` across `fp32`, `bf16`, CUDA (TF32 off), and Apple MPS CPU fallback. | **Automated `pytest` suite** (`9/9` unit tests + `autograd.gradcheck`) | `float64` low-rank SVD and Lorentzian-damped `eigh`, Ledoit-Wolf shrinkage, and step-45 DARE residual guard (`<= 1e-4`). | [`src/jepa_gramreg/numerics.py`](src/jepa_gramreg/numerics.py), [`tests/`](tests/) |

## Benchmark evidence

Across five random seeds (`11, 23, 37, 53, 71`), all methods share the same encoder architecture, exploratory rollout dataset, 420-step Adam optimization budget, and discrete algebraic Riccati (DARE) LQR controller. Only the latent covariance regularizer changes.

| Environment | LeJEPA / SIGReg | EP-IDM + SIGReg | AnisoWM (learned diag) | Raw-GramReg (un-tempered) | **Balanced-GramReg (ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **12D Multi-Mode Unstable Plant** (12 sensors, fast + slow unstable modes + noise) | `8.5%` | `2.6%` | `20.5%` | `80.9%` (`erank 1.83`) | **`87.8%`** `[80.1, 94.2]` (`erank 2.91`) |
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

## Architecture and roadmap

`jepa-gramreg` is structured as a three-layer control stack for JEPA world models:

```mermaid
flowchart LR
    subgraph Global["Global Topological Planner (Episode Start)"]
        P["Reachability Graph (e.g. Preplay BVP)"]
    end

    subgraph Mid["Mid-Level Planner Bridge (jepa-gramreg v0.1 / v0.2)"]
        WA["WaypointAdapter + DirectedLatentMetric"]
        DT["BlockSumRoundTripDriftTrigger (k-step action sum)"]
    end

    subgraph Low["Low-Level Stabilizing World Model (jepa-gramreg v0.1 / v0.3)"]
        BG["BalancedGramReg / Atlas-GramReg Loss"]
        LQR["Guarded float64 DARE LQR / Fast Actor (<0.5 ms)"]
    end

    P -->|"Coarse waypoints [z_w1 ... z_wm]"| WA
    WA -->|"Active subgoal z_wk"| LQR
    LQR -->|"Continuous torque u_t"| Plant["Unstable Visual Plant + Distractors"]
    Plant -->|"RGB frames"| BG
    BG -->|"Nullspace-quenched latent z_t"| DT
    DT -->|"Replan only on physical drift"| P
```

- **`v0.1.0` (Shipped):** `BalancedGramReg` core loss, `EBJEPAGramRegLoss` and `LeJEPAGramRegLoss` drop-in ecosystem wrappers, ViT `D >> m*H` `float64` spectral and Riccati guards, `NullspaceGramianAdapter` for frozen checkpoints, `DirectedLatentMetric` + `WaypointAdapter` + `BlockSumRoundTripDriftTrigger`, and Lean 4.36.0 proofs of Theorems 1 to 3.
- **`v0.2.0` (In progress):** Formal Lean 4.36.0 proofs of open-corridor local-gate blindness ($k < L$) and $k$-step action block-sum identifiability, paired with a `64x64` RGB dynamic-obstacle U-maze benchmark demonstrating `5x` to `10x` lower amortized planning cost via `WaypointAdapter` + `BlockSumRoundTripDriftTrigger`.
- **`v0.3.0` (Planned):** **Atlas-GramReg** (multi-step local-chart controllability-Gramian regularization) overcoming the closed-loop zero-integral obstruction $\oint_{S^1} \frac{\partial h}{\partial \theta}\,d\theta = 0$ on compact rotary manifolds ($S^1$ and $SO(3)$) for full $360^\circ$ RGB CartPole-Swingup and Acrobot control.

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

`LeJEPAGramRegLoss` accepts `bfloat16` ViT embeddings directly, upcasts spectral and Ledoit-Wolf shrinkage operations to `float64` with CUDA TF32 disabled, and supports optional `lejepa` univariate slicing tests on standardized residuals:

```python
from jepa_gramreg import LeJEPAGramRegLoss

reg_fn = LeJEPAGramRegLoss(horizon=6, temper_alpha=0.25, nullspace_weight=0.40)
reg_loss = reg_fn(z_t, a_t, z_next)
reg_loss.backward()
```

### 3. Cached-plan drift invalidation (`WaypointAdapter` + `BlockSumRoundTripDriftTrigger`)

Local 1-step forward-inverse discrepancy gates cannot detect open dead-end U-pockets before wall contact because walking into an open pocket obeys local physics (`0.0%` pre-contact recall in [`benchmarks/paper2_gate_probe.py`](benchmarks/paper2_gate_probe.py)). Instead, feed global reachability waypoints at episode start to `WaypointAdapter` and use `BlockSumRoundTripDriftTrigger` to trigger global replanning only when external disturbances or dynamic obstacles deflect the trajectory:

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

### 4. Post-hoc controllable subspace projection (`NullspaceGramianAdapter`)

When inspecting frozen embeddings, `NullspaceGramianAdapter` runs a two-stage Canonical Correlation Analysis (CCA) + Controllability-Gramian projection in closed form (`~150 ms`) and enforces explicit upstream license opt-in for non-commercial (`CC-BY-NC-4.0`) or copyleft (`GPL`) external weights:

```python
from jepa_gramreg import NullspaceGramianAdapter, require_upstream_license_opt_in

require_upstream_license_opt_in("facebookresearch/eb_jepa", "Apache-2.0")

adapter = NullspaceGramianAdapter(in_dim=512, out_dim=8, horizon=6)
stats = adapter.fit_closed_form(z_t_frozen, a_t, z_next_frozen)
z_ctrl = adapter(z_t_frozen)
```

> **Empirical scope note on frozen encoders:** As verified in [`results/paper2_gate_results.json`](results/paper2_gate_results.json), if a frozen ConvNet was pretrained exclusively with isotropic `SIGReg` under high-variance visual distractors, early spatial pooling discards roughly half of the unstable velocity signal (`oracle linear-probe R2 = 0.506`, `NullspaceGramianAdapter R2 = 0.540`). For closed-loop unstable stabilization from pixels, apply `BalancedGramReg` during encoder training or fine-tuning rather than relying on post-hoc linear heads alone.

## Reproducing unit tests, Lean 4 proofs, and RTX 3090 gate probes

Run the verification suite from the repository root:

```bash
# 1. Run Python unit tests (ViT D=512 >> m*H=64, B=32 < D, bf16, gradcheck, guarded DARE, DriftTrigger)
pytest -q

# 2. Compile and audit Lean 4.36.0 proofs (0 sorry, core Nat, builds in ~3 seconds with zero Mathlib download)
python scripts/verify_lean_zero_sorry.py

# 3. Run the three empirical Paper #2 Gate probes (frozen adapter, 90-deg Gramian conditioning, U-pocket DriftTrigger)
python benchmarks/paper2_gate_probe.py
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

If you use `jepa-gramreg` or `Balanced-GramReg` in academic or industrial work, cite:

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
