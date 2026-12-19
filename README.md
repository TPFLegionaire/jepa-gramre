# jepa-gramreg

Controllability-Gramian spectral regularization, BatchNorm-free supply-demand coupling, multi-chart manifold atlases, Procrustes-anchored subspace conditional flow matching, Noisy-TV-immune online intrinsic exploration, pretrained ViT micro-adapters, and diagnostic drift triggers for Joint-Embedding Predictive Architecture (JEPA) world models.

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25316851.svg)](https://doi.org/10.5281/zenodo.25316851)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Lean 4.36.0](https://img.shields.io/badge/Lean-4.36.0%20(10%20theorems%2C%200%20sorry%2C%200%20custom%20axioms)-blue.svg)](lean/)
[![Version](https://img.shields.io/badge/Release-v0.7.0-16a34a.svg)](pyproject.toml)

<p align="center">
  <img src="docs/assets/card1_pixel_rollout_comparison.gif" alt="Closed-loop 64x64 RGB CartPole stabilization under moving visual distractors: Balanced-GramReg keeps the pole upright while isotropic LeJEPA SIGReg drops it" width="840" />
</p>
<p align="center">
  <em>v0.1.0 Upright Stabilization: Closed-loop 64x64 RGB CartPole control from raw camera pixels with three high-contrast bouncing distractor sprites. Isotropic whitening (LeJEPA / SIGReg, left, 0.0% success) crushes the unstable tilt signal beneath distractor variance and drops the pole. Balanced-GramReg (right, 82.3% success across 5 seeds) amplifies controllable unstable directions, suppresses the distractor nullspace, and holds the pole upright.</em>
</p>

## What this package does

`jepa-gramreg` is a pure-PyTorch plugin layer for action-conditioned JEPA world models. It imports directly into [`facebookresearch/eb_jepa`](https://github.com/facebookresearch/eb_jepa), [`galilai-group/lejepa`](https://github.com/galilai-group/lejepa), [`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm), [`galilai-group/stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel), [`zju3dv/SADL`](https://github.com/zju3dv/SADL), and [`MinghaoFu/lewam`](https://github.com/MinghaoFu/lewam).

Self-supervised world models predict future states in an abstract embedding space rather than reconstructing every camera pixel. To stop the encoder from collapsing every input to the same constant vector, standard libraries add an isotropic variance and covariance penalty (`VICReg` or `SIGReg`) that forces every embedding axis to have equal unit variance ($\Sigma_z \to I_D$).

Equal variance works well for static image classification, but breaks continuous physical control across seven distinct failure walls, which `jepa-gramreg` resolves across seven modular releases:

1. **Unstable balance under visual clutter (`v0.1.0` `BalancedGramReg`):** An unstable tilt grows exponentially over $H$ prediction steps, so forcing unit variance forces the encoder to shrink small initial tilt angles exponentially by $|\lambda_{\max}|^{-H}$ while giving background clutter equal variance. `BalancedGramReg` shapes latent covariance toward a floor-anchored, log-tempered **Controllability Gramian** $\Sigma_{\text{Gram}} = U_{\text{ctrl}} \operatorname{diag}(w) U_{\text{ctrl}}^\top$ and quenches uncontrollable distractor nullspaces ($\ker W_H$).
2. **Dead-end detours and mid-episode disturbances (`v0.2.0` `WaypointAdapter` + `BlockSumRoundTripDriftTrigger`):** Fast `<0.5 ms` action operators get trapped inside U-shaped dead-end walls, while querying a global reachability graph at every step is computationally expensive (e.g., `16 s/move` for 320-rollout CEM on local GPUs). `WaypointAdapter` tracks episode-start topological waypoints at `<0.2 ms` per step and uses identifiable $k$-step action block-sums to re-query the global graph only when an external shove or dynamic obstacle deflects the agent (`90.8%` RGB goal reach at **`5.0x` fewer global planner calls**), with `v0.4.0` component-level diagnosis separating **encoder OOD visual shifts** from **predictor physical force shifts**.
3. **Full $360^\circ$ rotary swing-up on closed manifolds (`v0.3.0` `AtlasGramReg` + `LocalChartLQRAtlas`):** Across a full $360^\circ$ circle ($S^1$), any single global linear control matrix cancels $+B_z(0^\circ)$ at the top against $-B_z(180^\circ)$ at the bottom ($\oint_{S^1} \frac{\partial h}{\partial \theta}\,d\theta = 0$). `AtlasGramReg` partitions the embedding manifold into overlapping local coordinate charts via farthest-point seeding with affine gravity-feedforward LQR handoffs.
4. **Persistent-background impossibility escape, `5/5`-seed collapse elimination, and `16×16` ViT micro-adaptation (`v0.4.0` `SupplyCoupledBalancedGramReg` + `PretrainedViTGramRegAdapter`):**
   - **Escaping persistent-background & multi-dimensional clutter traps (`Theorems 7 & 8`):** Action-blind objectives (`LeJEPA`, `LeWorldModel`, `SADL`) collapse to `~1%` chance whenever a nuisance background persists longer than the task state (`arXiv:2612.26987`), while keeping isotropic `SIGReg` alongside an inverse-dynamics head (`A²-JEPA`, `arXiv:2612.28528`) still fills the remaining $D - d_{\text{ctrl}}$ channels with unit-variance background clutter (`89.6%` nuisance variance). `SupplyCoupledBalancedGramReg` quenches both slow backgrounds and fast moving distractors to **`4.7%` nuisance variance** (`53.4%` vs `20.6%` `A²-JEPA` and `0.6%–1.4%` `LeWM`/`SADL`/`Frame-Diff` under shifted backgrounds).
   - **BatchNorm-free controllable supply coupling (`5/5` seeds at `100.0%`):** Coupling pre-projector log-determinant capacity $k(H) = \frac{1}{D \log(1+\alpha)}\log\det(I + \alpha \Sigma_{\text{LW}}(H))$ and Hadamard off-diagonal decorrelation strictly to controllable Gramian demand eliminates `v0.3.0`'s `2/5` pre-projector seed collapse—lifting `180-degree` RGB Swing-Up from `66.2%` (`[96.9%, 26.6%, 7.8%, 100%, 100%]`) to **`100.0%` across all `5/5` seeds (`[100%, 100%, 100%, 100%, 100%]`)** without `BatchNorm1d` temporal leakage or cached-`D(0)` batch-size drift.
   - **Zero-inference-overhead `16×16` Patch-ViT micro-adapter:** Replaces spatial `1×1 AvgPool` (capped at `R² = 0.528`, `9.1%` control by the Data Processing Inequality) with a `1×1` token keypoint filter + contrast-invariant `SpatialSoftmaxPool2d` + visible-patch anchoring (`context_weight = 0.50`, `encoder_lr = 2e-6` in `bfloat16`, teacher and token-predictor discarded at test time), reaching **`R² = 0.996`**, **`100.0%` nominal control**, and **`99.4%` OOD shifted-lighting control**.
5. **Pretrained Meta `DINOv2-S/14` (`Apache-2.0`) on 3D MuJoCo `dm_control` and rigid-body `PushT` (`v0.5.0` `DINOv2ControlAdapter` + spotlight-attended sub-patch value readout):** On real `14×14`-pixel `DINOv2` tokens where `>90%` of camera pixels are moving video distractors and goal images come from unseen background scenes ($A_{\text{goal}} \neq A_{\text{ep}}$), spatial `1×1 AvgPool` blurs thin joints and T-blocks (`Finger XY R² = -0.050`, `PushT Pose R² = -0.023`), while coordinate-only `SpatialSoftmax` loses sub-patch orientation inside `14×14` tiles. `DINOv2ControlAdapter` pairs contrast-invariant keypoint coordinates `(exp_x, exp_y)` with spotlight-attended sub-patch `DINOv2` value vectors and `SupplyCoupledBalancedGramReg`, cutting uncontrollable nuisance variance on 3D MuJoCo `cartpole-balance` from `93.6%` (`SIGReg`) and `80.4%` (`A²-JEPA`) down to **`20.9%`** (`719.4 / 1000` return vs `261.4` `SIGReg`), lifting shifted-background 3D MuJoCo `reacher-easy` goal reach **`5.0x` over `SIGReg`** (`25.0%` vs `5.0%`, `XY R² = 0.483`), and lifting rigid-body `PushT` pose decoding from `R² = -0.023` (`SIGReg`) and `-0.007` (`A²-JEPA`) to **`R² = 0.613`** (`34.1%` vs `23.5%–25.6%` polygon IoU).
6. **Multimodal symmetric contact bifurcations without ambient-distractor diffusion (`v0.6.0` `GramianSubspaceFlowPredictor` + `ProcrustesSubspaceAnchor`, closing `C04`):** Whenever symmetric contact or dual-docking splits outcomes into `{z_0 + \Delta, z_0 - \Delta}` (such as head-on T-block pushing or symmetric obstacle deflection), deterministic L2 JEPA predictors (`I-JEPA`, `V-JEPA`, `VL-JEPA`) uniquely output the unbranched midpoint $z_0$ (**Theorem 9**) and drive straight into the dead-zone, while full-ambient latent diffusion wastes generative capacity modeling $K_{\text{null}}$ unpredictable background channels. `GramianSubspaceFlowPredictor` anchors the `d`-dimensional controllable basis $U_{\text{ctrl}}$ continuously across SGD steps via orthogonal Procrustes alignment ($R^* = P Q^\top \in O(d)$) and runs `12`-step Heun Rectified Flow Matching strictly inside $U_{\text{ctrl}}$ (`0.00000` generative spread injected into $\ker W_H$), lifting safe bifurcation-corridor reach **`8.0x` over deterministic L2** (`44.8%` vs `5.6%`, cutting collision crashes `5.0x` from `88.0%` to `17.6%`) and lifting `DINOv2-S/14` symmetric Dual-Dock `PushT` coverage **`2.91x` over `v0.5.0` deterministic L2** (`45.1%` vs `15.5%` IoU, cutting bimodal Chamfer error `2.77x` from `0.736` to `0.266`).
7. **Autonomous Noisy-TV-immune online world-model exploration (`v0.7.0` `GramianCuriosityExplorer` + `gramian_curiosity_reward`, `Theorem 10`):** Online world models that explore by chasing ambient latent prediction error (`ICM`, `RND`, `Plan2Explore` in $\mathbb{R}^D$) get hijacked whenever an uncontrollable background region produces high stochastic or broadcast entropy (**Theorem 10**). `ProcrustesSubspaceAnchor` estimates an $O(D)$-rotationally-invariant Signal-to-Innovation-Noise Gramian $W_{\text{SNR}} = M W_H(\hat{A}, \hat{B}) M$ with $M = (\Sigma_{\text{resid}} + \tau^2 I_D)^{-1/2}$, while `GramianCuriosityExplorer` restricts ensemble Shannon epistemic information gain $\frac{1}{2}\log(1 + \operatorname{Var}_{\text{epist}} / (\hat{\sigma}_{\text{aleatoric}}^2 + 10^{-3}))$ and kinetic-gated Mahalanobis + RBF visitation novelty strictly to $U_{\text{ctrl}}$ (`0` intrinsic reward assigned to $\ker W_H$). Across 5 seeds on a `16D` two-regime Noisy-TV plant, `GramianCuriosityExplorer` cuts Noisy-TV trapping from `70.4%` (`Ambient`) to `33.2%`, lifts workspace coverage from `25.0%` (`Random`) and `41.1%` (`Ambient`) to **`71.1%`**, and lifts zero-shot outer-room goal reaching from **`0.0%` (`Random` and `Ambient`) to `72.8%`**. On real pretrained Meta `DINOv2-S/14` (`140×140` 4-quadrant visual arena with a `21.0x`-entropy broadcast Noisy-TV corner), it cuts TV dwell **`2.24x`** (`21.1%` vs `47.2%`), expands 4-quadrant visual coverage to **`82.2%`**, and reaches **`96.2% ± 5.0%`** zero-shot shifted-background outer-room visual goals vs `32.5% ± 28.9%` (`Ambient`, where TV addiction degrades control below `57.5%` `Random`).

<p align="center">
  <img src="docs/assets/card11_v07_gramian_curiosity.png" alt="v0.7.0 5-seed RTX 3090 GramianCuriosityExplorer benchmarks: (A) 16D two-regime Noisy-TV plant zero-shot outer-room goal reach, (B) pretrained DINOv2-S/14 4-quadrant visual arena coverage and Noisy-TV steps, and (C) 96.2% shifted-background visual control reach vs 32.5% Ambient Curiosity" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card10_v06_subspace_flow.png" alt="v0.6.0 5-seed RTX 3090 benchmarks: (A) 16D symmetric bifurcation corridor safe reach vs crash rate, (B) pretrained DINOv2-S/14 symmetric Dual-Dock PushT IoU and bimodal Chamfer error, and (C) all 5 seeds winning over v0.5.0 deterministic L2" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card8_v05_community_benchmarks.png" alt="v0.5.0 5-seed RTX 3090 community benchmarks on real pretrained Meta DINOv2-S/14 across video-distracted 3D MuJoCo CartPole-Balance, Reacher-Easy, and rigid-body PushT" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card7_v04_chen_escape_and_5seed_atlas.png" alt="v0.4.0 5-seed RTX 3090 results: (A) Chen 10,000-background slow+fast distractor escape at D=16, (B) 100.0% 5/5-seed 180-degree RGB Swing-Up eliminating v0.3 seed collapse, and (C) 16x16 Patch-ViT micro-adapter at 2e-6 LR reaching R2=0.996 and 100.0% nominal / 99.4% OOD control" width="900" />
</p>

## Plain-English guide

### 1. Balancing a falling broomstick in front of flashing televisions (`BalancedGramReg`)

Imagine balancing an upright broomstick on the palm of your hand while three brightly colored televisions flash behind it. To keep the broomstick upright, your eyes must spot tiny millimeter tilts at the top of the stick immediately, and you must ignore the televisions because moving your hand does not control what appears on the screens.

Standard JEPA training forces every axis of the neural network's memory to have the same fixed size of `1.0`. Because a falling broomstick accelerates rapidly over time, squeezing its huge future motion into a box of size `1.0` forces the network to zoom way out on the broomstick axis, making early tilts invisible. Meanwhile, the flashing televisions also get stretched to size `1.0`, tricking the planner into chasing television colors instead of catching the stick.

`BalancedGramReg` tests which directions in memory actually respond when the motors push. Directions that do not respond to the motors (the televisions) get shrunk toward zero. Fast-falling physical directions get an amplified budget so tiny tilts stay sharp, while slower physical directions keep a guaranteed floor of `1.0` so nothing controllable gets lost.

<p align="center">
  <img src="docs/assets/card2_architecture_diagram.png" alt="Geometric comparison between isotropic SIGReg whitening and Balanced-GramReg controllability-Gramian shaping" width="840" />
</p>

### 2. Driving around U-shaped cul-de-sacs—and knowing whether your camera or your tires slipped (`DriftTrigger`)

Suppose your destination sits straight ahead on the other side of a brick cul-de-sac wall. A greedy reflex driver steers straight toward the destination beacon and gets stuck nose-first against the brick wall. Checking whether one step of driving obeys the laws of physics does not warn you before entering the cul-de-sac, because driving *into* an open cul-de-sac obeys normal road physics until the bumper hits the bricks (`0.0%` early warning).

Instead, a smart driver computes one coarse map route around the wall at the start of the trip (`WaypointAdapter`), follows the waypoints rapidly with reflexes, and checks a 4-step **odometer sum** (`BlockSumRoundTripDriftTrigger`): *"Did my last four steering inputs add up to the total movement I actually observed?"* If a sudden crosswind shoves the car off course, the 4-step sum disagrees and triggers a fresh GPS route immediately, cutting global map queries by **`5.0x`**. In `v0.4.0`, the trigger also tells you *what* changed: if the latent vector jumps outside the calibrated visual manifold while dynamics stay consistent, it flags **`encoder_shift`** (lighting or camera change); if the states remain visually normal while the 4-step action sum disagrees, it flags **`predictor_shift`** (physical force, mass, or crosswind change).

<p align="center">
  <img src="docs/assets/card5_umaze_drift_comparison.gif" alt="64x64 RGB U-Maze with moving distractors and outer-corridor crosswind shove: Naive 1-Step Gate gets trapped while WaypointAdapter + DriftTrigger detours, detects the shove, replans, and reaches the goal" width="760" />
</p>

### 3. Swinging a heavy pendulum all the way up from the bottom (`AtlasGramReg`)

When a pendulum hangs straight down at `180 degrees`, pushing the motor clockwise moves the tip to the **left**. When the same pendulum stands straight up at `0 degrees`, pushing the motor clockwise moves the tip to the **right**. If a neural network tries to fit **one single average rule** across the entire `360-degree` circle, "pushing clockwise moves left" and "pushing clockwise moves right" cancel out to zero (`3.4%` success).

`AtlasGramReg` divides the circle into eight local neighborhoods (like a map atlas of local city street grids instead of one distorted flat globe) and applies `BalancedGramReg` separately inside each neighborhood, with gravity-cancelling handoffs from the bottom all the way to the top.

<p align="center">
  <img src="docs/assets/card6_atlas_360_swingup.gif" alt="64x64 RGB 180-degree downward-to-upright swing-up with 3 moving distractors: LeJEPA SIGReg fails near the bottom while Atlas-GramReg swings up through 90 degrees and locks upright" width="760" />
</p>

### 4. Escaping the wallpaper trap, bad random seeds, and blurry patch averaging (`v0.4.0`)

Three subtle traps remained in recent 2026 world-model papers, and `v0.4.0` closes each one:

- **The 10,000-wallpaper trap:** A December 2026 mathematical impossibility paper (`arXiv:2612.26987`) proved that if a room's wallpaper stays put `99.5%` of the time while a robot arm resets `1%` of the time, standard JEPA objectives (`LeJEPA`, `LeWorldModel`, and `SADL`) score a *lower* prediction error by memorizing the wallpaper and throwing away the robot arm completely! Even if you add an action-prediction head while keeping `SIGReg` (`A²-JEPA`), `SIGReg` still insists on filling `14` out of `16` memory slots with wallpaper—so as soon as you ask the robot to reach a goal photographed in front of *different* wallpaper, those `14` wallpaper slots overwhelm the controller. `SupplyCoupledBalancedGramReg` sees that the motors cannot move the wallpaper ($W_H = 0$) and empties those `14` wallpaper slots down to `<5%` variance.
- **Fixing unlucky training seeds (`5/5` at `100%`):** In `v0.3.0`, three random training seeds hit `97%–100%` on `180-degree` swing-up, while two unlucky seeds collapsed early (`27%` and `8%`) because the deep visual backbone went flat before the final projection layer noticed. `v0.4.0` monitors the backbone directly with a BatchNorm-free volume meter (`bn_free_logdet_capacity`), bringing **every single seed (`5/5`) to `100.0%`**.
- **Finding a thin needle across 256 camera tiles (`PretrainedViTGramRegAdapter`):** Modern Vision Transformers (`DINOv3`, `V-JEPA 2.1`) chop an image into `16×16 = 256` tiles. Averaging all `256` tiles together (`1×1 AvgPool`) blurs a 2-pixel pendulum rod into `98%` background color (`9.1%` control). `PretrainedViTGramRegAdapter` places a lightweight keypoint spotlight (`SpatialSoftmaxPool2d`) over the `256` tiles while gently anchoring visible tiles at learning rate `2e-6`, hitting **`100.0%` control** (`99.4%` even when room brightness and contrast shift abruptly) with **zero extra backbone cost at deployment**.

### 5. Reading what is *inside* the spotlight tile on real `DINOv2` + 3D MuJoCo and `PushT` (`v0.5.0`)

When you move from small `4×4`-pixel synthetic tiles to Meta's real pretrained **`DINOv2-S/14`** (`14×14` pixels per tile), a subtle new problem appears: an entire pole tilt or T-block corner rotation can happen *inside a single `14×14`-pixel tile* without changing which tile lights up. If a spotlight readout only reports *"tile `(row 5, col 6)` lit up"* (`(x, y)` coordinates alone), it misses the sub-tile angle; if instead you average all `100` tiles (`1×1 AvgPool`), `91%` of the average is flashing background video.

`DINOv2ControlAdapter` solves both at once: the spatial spotlight zeros out the `91%` uncontrollable background tiles, records where the robot tiles sit `(x, y)`, *and* reads `DINOv2`'s rich edge-orientation features directly from inside the lit-up foreground tiles (`attended_value_dim = 6`), while `SupplyCoupledBalancedGramReg` empties uncontrollable background channels even when the goal photograph was taken in front of a completely different video scene.

<p align="center">
  <img src="docs/assets/card8_dmcontrol_dinov2_comparison.gif" alt="3D MuJoCo dm_control CartPole-Balance with 91% moving video background on pretrained DINOv2-S/14: AvgPool + SIGReg drops the pole while jepa-gramreg v0.5 holds upright" width="620" />
</p>

<p align="center">
  <img src="docs/assets/card9_pusht_dinov2_comparison.gif" alt="2D pymunk rigid-body PushT with moving video table and autonomous bouncing distractor pucks on pretrained DINOv2-S/14: AvgPool + SIGReg vs jepa-gramreg v0.5" width="620" />
</p>

### 6. Committing left or right instead of crashing straight down the middle (`GramianSubspaceFlowPredictor`, `v0.6.0`)

Suppose a robot approaches a fork in the road or needs to park a T-shaped block into *either* a Left green dock or a Right green dock while a red hazard divider sits directly in the center. Standard deterministic JEPA predictors minimize average squared distance (`L2` loss). When Left (`-1`) and Right (`+1`) are equally valid, the single guess that minimizes squared distance to both is **`0` right in the middle**—so a deterministic JEPA world model averages *"turn left"* and *"turn right"* into *"drive straight into the divider"* (`88.0%` crash rate in our 16D corridor, `15.5%` dead-zone overlap on Dual-Dock `PushT`).

Why not simply run a standard generative diffusion model over the entire embedding vector? Because in a cluttered video scene, `85%–90%` of the embedding dimensions in standard world models carry unpredictable background television static, so full-latent diffusion wastes its capacity hallucinating background noise (`19.1%` IoU). `GramianSubspaceFlowPredictor` locks onto **only** the `2` to `5` motor-controllable coordinates ($U_{\text{ctrl}}$), prevents coordinate sign-flips during training with an orthogonal Procrustes compass (`ProcrustesSubspaceAnchor`), and runs a lightweight `12`-step flow ODE inside $U_{\text{ctrl}}$ (`0.00000` noise added to the background axes), committing cleanly to either the Left dock or the Right dock (`45.1%` mean IoU across 5 seeds, up to `54.3%`).

<p align="center">
  <img src="docs/assets/card10_pusht_bifurcation_flow.gif" alt="Symmetric Dual-Dock rigid-body PushT on pretrained DINOv2-S/14: v0.5 Deterministic L2 averages Left and Right docks into the central red dead-zone while v0.6 GramianSubspaceFlow commits cleanly to a dock" width="620" />
</p>

### 7. Ignoring the flashing television to explore the whole room (`GramianCuriosityExplorer`, `v0.7.0`)

Until now, all our benchmarks assumed someone had already recorded a training dataset of movements for the robot. What happens when a robot drops into an unfamiliar multi-room arena and has to **collect its own training data** by exploring?

Standard curiosity-driven agents reward themselves whenever their world model feels surprised by what happened next. That rule has a famous Achilles' heel called the **Noisy-TV problem**: if one corner of the room has a television switching wildly across channels, the television is `100%` unpredictable, so an ambient-curiosity robot parks itself in front of the television forever (`47.2%` to `70.4%` of all steps spent inside the TV corner), never explores the other rooms where steering dynamics change, and fails when asked to drive to an outer-room goal (`0.0%` reach in our 16D plant and `32.5%` on `DINOv2-S/14`, worse than `57.5%` random motor babbling).

`GramianCuriosityExplorer` asks one physical filter question before rewarding any surprise: *"Did my motor commands cause this axis to move?"* Using an $O(D)$-invariant Signal-to-Noise Controllability Gramian, it projects out the flashing television channels (`0` reward for uncontrollable background surprise) and measures ensemble disagreement and unvisited-state novelty **only** on the `2D` motor-controllable coordinates $U_{\text{ctrl}}$. The robot visits the TV corner once to map its floor coordinates, sees nothing else controllable there, sweeps all four quadrants of the `DINOv2-S/14` arena (`82.2%` coverage), and reaches **`96.2%`** of unseen outer-room visual goals across 5 seeds.

<p align="center">
  <img src="docs/assets/card11_gramian_curiosity_exploration.gif" alt="Online pixel exploration on pretrained DINOv2-S/14 140x140 visual arena with a Quadrant-III broadcast Noisy-TV corner: Ambient Curiosity gets addicted to the flashing TV corner while v0.7.0 GramianCuriosityExplorer sweeps all four quadrants" width="620" />
</p>

## Formal vs. empirical scope

To keep machine-checked algebra separate from non-convex deep-learning experiments, the table below lists what the Lean 4.36.0 kernel proves (`10` theorems, `0 sorry`, `0 native_decide`, `0` custom axioms, `-DwarningAsError=true`; full index in [`lean/declarations.tsv`](lean/declarations.tsv)) versus what PyTorch benchmarks measure.

| Claim or property | Verification method | Exact assumptions and scope | Source files |
| :--- | :--- | :--- | :--- |
| **Theorem 1:** Isotropic whitening ($\Sigma_z = I$) forces squared inverse-dynamics Lipschitz gain to grow exponentially $\ge (p/q)^{2H} \ge 1 + 2Hq$ on any unstable rational mode $p/q > 1$. | **Lean 4.36.0 kernel** (`0 sorry`, core `Nat`, axioms: `propext`, `Quot.sound`) | Discrete rational variance identity $e_{\text{num}}^2 v_H = e_{\text{den}}^2 v_0$. | [`lean/ProblemStatement.lean`](lean/ProblemStatement.lean), [`lean/Proof.lean`](lean/Proof.lean) |
| **Theorem 2:** Un-tempered raw Gramian targets starve secondary controllable modes, bounding slow-mode trace share by $v_{\text{slow}} / (v_{\text{fast}} + v_{\text{slow}}) \le 1 / (M + 1)$. | **Lean 4.36.0 kernel** (`0 sorry`, zero external Mathlib dependencies) | Multi-mode dominance ratio $M \cdot v_{\text{slow}} \le v_{\text{fast}}$. | [`lean/Proof.lean`](lean/Proof.lean) |
| **Theorem 3:** Floor-anchored `Balanced-GramReg` achieves non-collapse, unstable gain amplification ($w_{\text{slow}} < w_{\text{fast}}$), and slow-mode trace floor $\ge 1 / (K + 2)$. | **Lean 4.36.0 kernel** (`0 sorry`, zero external Mathlib dependencies) | Tempered excess $0 < \delta_{\text{fast}} \le K \cdot v_{\text{floor}}$. | [`lean/Proof.lean`](lean/Proof.lean) |
| **Theorem 4 (`v0.2`):** Any local forward-inverse gate inside an open dead-end pocket ($y + a \le L < y_{\text{goal}}$) has exact zero model discrepancy while shrinking Euclidean goal distance. | **Lean 4.36.0 kernel** (`0 sorry`, core `Nat`) | Piecewise pocket clamping dynamics `PocketTrueStep L y a`. | [`lean/DriftStatement.lean`](lean/DriftStatement.lean), [`lean/DriftProof.lean`](lean/DriftProof.lean) |
| **Theorem 5 (`v0.2`):** Per-step inverse dynamics over $k \ge 2$ steps is unidentifiable under nullspace shifts $(a_1 + \delta, a_2 - \delta)$, whereas the action block-sum $a_1 + a_2$ uniquely detects non-zero external drift $w \neq 0$. | **Lean 4.36.0 kernel** (`0 sorry`, core `Int`) | Additive linear block transition $z_{\text{end}} - z_{\text{start}} = b(a_1 + a_2) + w$. | [`lean/DriftProof.lean`](lean/DriftProof.lean) |
| **Theorem 6 (`v0.3`):** Around any closed periodic cycle $h_N = h_0$ (discrete $S^1$), global tangent increments sum identically to zero, whereas a two-chart atlas at any separated posture $h_m \neq h_0$ preserves strictly positive squared sensitivity on both charts. | **Lean 4.36.0 kernel** (`0 sorry`, core `Int`) | Periodic discrete embedding $h: \mathbb{N} \to \mathbb{Z}$ with $h_N = h_0$ and $h_m \neq h_0$. | [`lean/AtlasStatement.lean`](lean/AtlasStatement.lean), [`lean/AtlasProof.lean`](lean/AtlasProof.lean) |
| **Theorem 7 (`v0.4`):** Whenever uncontrollable background $A$ ($W_H = 0$) has strictly lower refresh cost than controllable state $D$ ($r_A < r_D$, i.e. $\alpha > \beta$ in `arXiv:2612.26987`), every action-blind marginal objective prefers $A$, whereas `Balanced-GramReg` nullspace quenching + IDM strictly reverses the global preference to $D$ whenever $\lambda_{\text{gram}} v^2 + \lambda_{\text{idm}}(\sigma_u^2 - \text{err}_u) > (r_D - r_A)v$. | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`) | Two-factor refresh cost decomposition at matched unit variance $v > 0$. | [`lean/ChenEscapeStatement.lean`](lean/ChenEscapeStatement.lean), [`lean/ChenEscapeProof.lean`](lean/ChenEscapeProof.lean) |
| **Theorem 8 (`v0.4`):** In $1 + K_{\text{null}}$ latent dimensions ($K_{\text{null}} \ge 1$), isotropic `SIGReg + IDM` (`A²-JEPA`) suffers background-clutter dominance ($K_{\text{null}} \cdot \text{bg\_shift} > \text{ctrl\_signal}$), whereas `Balanced-GramReg` nullspace quenching preserves controllable-signal dominance ($K_{\text{null}} \cdot \varepsilon_{\text{shift}} < \text{ctrl\_signal}$). | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`) | Orthogonal controllable + $K_{\text{null}}$ uncontrollable subspace decomposition under background shift. | [`lean/ChenEscapeProof.lean`](lean/ChenEscapeProof.lean) |
| **Theorem 9 (`v0.6`):** Across any symmetric contact bifurcation $\{z_0 + \Delta, z_0 - \Delta\}$ ($\Delta \neq 0$), deterministic L2 risk decomposes identically as $2(\hat{z} - z_0)^2 + 2\Delta^2$, uniquely forcing midpoint collapse $\hat{z}^* = z_0$ with positive dead-zone error $2\Delta^2 > 0$, whereas a branch-resolved flow achieves $0$ branch error and restricting Flow Matching to $U_{\text{ctrl}}$ strictly lowers rollout error vs. ambient flow across $K_{\text{null}} > 0$ distractor channels ($\varepsilon_{\text{null}} < v_{\text{null}}$). | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`) | Symmetric two-branch contact split and $d_{\text{ctrl}} + K_{\text{null}}$ subspace error decomposition. | [`lean/SubspaceFlowStatement.lean`](lean/SubspaceFlowStatement.lean), [`lean/SubspaceFlowProof.lean`](lean/SubspaceFlowProof.lean) |
| **Theorem 10 (`v0.7`):** Under orthogonal decomposition $\mathbb{R}^{1 + K_{\text{null}}} = U_{\text{ctrl}} \oplus \ker W_H$, ambient prediction-error curiosity is strictly hijacked by a zero-learnability Noisy-TV action whenever $K_{\text{null}} \cdot \text{tv\_noise} > \delta_{\text{frontier}}$, whereas Controllability-Gramian-projected curiosity assigns exact `0` reward to $\ker W_H$ (`= 0` at `ctrl_err = 0`) and strictly reverses action selection toward the unvisited controllable frontier ($\delta_{\text{frontier}} > 0$). | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`) | Orthogonal $U_{\text{ctrl}} \oplus \ker W_H$ prediction-residual decomposition with $K_{\text{null}} > 0$. | [`lean/CuriosityStatement.lean`](lean/CuriosityStatement.lean), [`lean/CuriosityProof.lean`](lean/CuriosityProof.lean) |
| **`GramianCuriosityExplorer` (`v0.7`) autonomous online exploration on 16D Noisy-TV plant & `DINOv2-S/14` visual arena across 5 seeds:** `72.8%` vs `0.0%` (`Random` and `Ambient`) 16D outer-room reach (`33.2%` vs `70.4%` TV trap, `71.1%` vs `25.0%` coverage) and **`96.2% ± 5.0%`** vs `32.5%` `Ambient` / `57.5%` `Random` `DINOv2-S/14` shifted-BG outer-room visual reach (`21.1%` vs `47.2%` TV steps, `XY R² = 0.973`). | **Empirical PyTorch + DINOv2** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`) | $O(D)$-invariant $W_{\text{SNR}} = M W_H M$, studentized Shannon epistemic ensemble + kinetic-gated Mahalanobis/RBF novelty in $U_{\text{ctrl}}$. | [`benchmarks/v07_gramian_curiosity_benchmarks.py`](benchmarks/v07_gramian_curiosity_benchmarks.py), [`results/v07_gramian_curiosity_results.json`](results/v07_gramian_curiosity_results.json) |
| **`GramianSubspaceFlowPredictor` (`v0.6`) on 16D bifurcation corridor & `DINOv2-S/14` Dual-Dock `PushT` across 5 seeds:** `44.8%` vs `5.6%` (`8.0x`) safe corridor reach (`17.6%` vs `88.0%` crash, `0.00000` nullspace spread) and `45.1%` vs `15.5%` (`2.91x`) Shapely Dual-Dock `PushT` IoU (`0.266` vs `0.736` Chamfer). | **Empirical PyTorch + DINOv2 + Pymunk** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`) | `12`-step Heun Rectified Flow ODE inside Procrustes-anchored $U_{\text{ctrl}}$ (`d=2` corridor, `d=5` `PushT`). | [`benchmarks/v06_subspace_flow_benchmarks.py`](benchmarks/v06_subspace_flow_benchmarks.py), [`results/v06_subspace_flow_results.json`](results/v06_subspace_flow_results.json) |
| **Pretrained Meta `DINOv2-S/14` (`Apache-2.0`) on 3D MuJoCo `dm_control` & `pymunk` `PushT` across 5 seeds (`v0.5`):** `719.4 / 1000` return (`20.9%` nuisance vs `93.6%` `SIGReg` / `80.4%` `A²-JEPA`) on `cartpole-balance`, `25.0%` vs `5.0%` (`5.0x`) shifted-BG reach on `reacher-easy`, and `R² = 0.613` vs `-0.023` (`34.1%` vs `25.6%` IoU) on `PushT`. | **Empirical PyTorch + MuJoCo 4.2 + Pymunk** (RTX 3090, `140x140` RGB, `vit_small_patch14_dinov2.lvd142m`) | Identical downstream `Q = I` LQR (`cartpole`) and Latent MPC/CEM (`reacher`, `PushT`); `C04` symmetric split resolved in `v0.6.0`. | [`benchmarks/v05_dinov2_community_benchmarks.py`](benchmarks/v05_dinov2_community_benchmarks.py), [`results/v05_dinov2_benchmark_results.json`](results/v05_dinov2_benchmark_results.json) |
| **Nonlinear RGB ConvNet & `16×16` Patch-ViT control across 5 seeds (`11, 23, 37, 53, 71`):** `100.0%` upright RGB Pendulum, `82.3%` upright RGB CartPole, `90.8%` RGB U-Maze drift recovery (`5.0x` fewer graph calls), **`100.0%` (`5/5` seeds) RGB `180-deg` Swing-Up**, and **`100.0%` nominal / `99.4%` OOD lighting `16×16` ViT control (`R² = 0.996`)**. | **Empirical PyTorch** (RTX 3090, `64x64` RGB pairs with moving distractors) | Continuous Adam/AdamW optimization over nonlinear encoders; Lean does not verify non-convex SGD trajectories. | [`benchmarks/`](benchmarks/), [`results/`](results/) |
| **High-dimension ViT, DINOv2/DINOv3 prefix stripping, Procrustes subspace anchoring, $O(D)$-invariant SNR Gramian, subspace flow, Gramian curiosity, sub-patch value readout, BN-free supply, and security guards:** zero `NaN` backward gradients (`fp32`/`bf16`/MPS), batch-size-invariant log-det supply, affine-lighting invariance, and `weights_only=True` static audit. | **Automated `pytest` suite** (`30/30` unit tests + `autograd.gradcheck`) | `float64` thin-SVD & Orthogonal Procrustes alignment, $O(D)$-invariant $(\Sigma_{\text{resid}} + \tau^2 I)^{-1/2}$ precision weighting, Lorentzian-damped `eigh`, Ledoit-Wolf shrinkage, `slogdet`, and step-45 DARE residual guard (`<= 1e-4`). | [`src/jepa_gramreg/`](src/jepa_gramreg/), [`tests/`](tests/) |

## Benchmark evidence (5 seeds: `11, 23, 37, 53, 71`)

### v0.7.0: Autonomous Noisy-TV-immune online exploration via `GramianCuriosityExplorer` (`Theorem 10`)

Evaluates online active data collection from scratch (starting from a `96`-transition local warm-up near the Quadrant-III Noisy-TV boundary) followed by identical downstream world-model training and zero-shot outer-room goal reaching across 5 seeds (`11, 23, 37, 53, 71`):

| Online Active Exploration Benchmark (5 seeds: `11, 23, 37, 53, 71`) | Metric | `Random Motor Babbling` | `Ambient Latent Curiosity` (`Noisy-TV Hijacked`) | **`v0.7.0 GramianCuriosityExplorer` ($U_{\text{ctrl}}$)** |
| :--- | :--- | :---: | :---: | :---: |
| **A. `16D` Multi-Quadrant Two-Regime Noisy-TV Plant** (`d_ctrl = 2`, `K_null = 14`, `360x` TV variance) | Zero-Shot Outer-Room Goal Reach (`%`) | `0.0% ± 0.0%` | `0.0% ± 0.0%` | **`72.8% ± 37.5%`** (`100.0%` on `2/5` seeds, `75%–100%` on `4/5`) |
| | Noisy-TV Trap Residency (`%`, lower is better) | `3.7%` (local walk) | `70.4%` (hijacked) | **`33.2%`** (`2.12x` lower than `Ambient`) |
| | 4-Quadrant Workspace Coverage (`%`) | `25.0%` | `41.1%` | **`71.1%`** (`2.84x` `Random`, `+30.0 pp` over `Ambient`) |
| **B. Pretrained `DINOv2-S/14` `140×140` Visual Arena + Broadcast Noisy-TV Corner** (`21.0x` token jump) | Zero-Shot Shifted-BG Visual Reach (`%`) | `57.5% ± 23.2%` | `32.5% ± 28.9%` (TV degrades below Random) | **`96.2% ± 5.0%`** (`2.96x` `Ambient`, `5/5` seeds win) |
| | Per-Seed Visual Reach (`11, 23, 37, 53, 71`) | `[18.8, 43.8, 68.8, 81.2, 75.0]` | `[25.0, 6.2, 56.2, 0.0, 75.0]` | **`[93.8, 100.0, 100.0, 87.5, 100.0]`** (`3/5` at `100.0%`) |
| | Noisy-TV Addiction Steps (`%`, lower is better) | `2.9%` (local walk) | `47.2%` (addicted) | **`21.1%`** (`2.24x` lower TV dwell) |
| | 4-Quadrant Visual Arena Coverage (`%`) | `40.6%` | `71.1%` | **`82.2%`** (`2.02x` `Random`) |
| | Held-Out 4-Quadrant `(x, y)` Probe $R^2$ | `0.970` | `0.951` | **`0.973`** |

---

### v0.6.0: Closing the `C04` Multimodal Bifurcation Wall via `GramianSubspaceFlowPredictor` (`Theorem 9`)

Evaluates Procrustes-anchored conditional Rectified Flow Matching inside $U_{\text{ctrl}}$ against full-ambient latent flow (`SIGReg + Ambient Flow`) and `v0.5.0` deterministic L2 JEPA prediction (`GramReg + Det-L2`) across 5 seeds (`11, 23, 37, 53, 71`):

| Multimodal Bifurcation Benchmark (5 seeds: `11, 23, 37, 53, 71`) | Metric | `Ambient Flow + SIGReg` | `v0.5.0 GramReg + Deterministic L2` | **`v0.6.0 GramReg + GramianSubspaceFlow`** |
| :--- | :--- | :---: | :---: | :---: |
| **A. `16D` Symmetric Wedge-Bifurcation Corridor** (`d_ctrl = 2`, `K_null = 14`) | Safe Corridor Goal Reach (`%`) | `9.2% ± 7.2%` | `5.6% ± 11.2%` (`0%` on `4/5` seeds) | **`44.8% ± 8.8%`** (`8.0x` `Det-L2`, `5/5` seeds win) |
| | Wedge Hazard Crash Rate (`%`, lower is better) | `62.0%` | `88.0%` (midpoint trap) | **`17.6%`** (`5.0x` crash reduction) |
| | Nullspace (`14D`) Generative Spread | `0.35877` | n/a (deterministic) | **`0.00000`** (exact $\ker W_H$ isolation) |
| **B. Pretrained `DINOv2-S/14` Symmetric Dual-Dock `PushT`** (video table + 2 pucks) | Shapely Dual-Dock T-Goal IoU (`%`) | `19.1% ± 1.5%` | `15.5% ± 0.7%` (center dead-zone) | **`45.1% ± 11.7%`** (`2.91x` `Det-L2`, up to `54.3%`) |
| | Bimodal Branch Chamfer Error (lower is better) | `1.922` | `0.736` | **`0.266`** (`2.77x` sharper than `Det-L2`, `7.2x` `Ambient`) |
| | Per-Seed Dual-Dock IoU (`11, 23, 37, 53, 71`) | `[18.3, 18.8, 16.8, 20.9, 20.6]` | `[14.4, 15.3, 16.3, 15.5, 16.3]` | **`[53.9, 54.3, 54.1, 25.3, 38.0]`** (`5/5` seeds win) |

---

### v0.5.0: Real pretrained Meta `DINOv2-S/14` (`Apache-2.0`) on video-distracted 3D MuJoCo `dm_control` and rigid-body `PushT`

All three methods train on identical `140×140` video-distracted transitions (`10×10 = 100` `DINOv2-S/14` spatial tokens, `>90%` uncontrollable moving background pixels) and are evaluated closed-loop against visual Goal Images captured in front of **unseen shifted video backgrounds** ($A_{\text{goal}} \neq A_{\text{ep}}$) using **identical** downstream controllers (`Q = I_8` guarded LQR on `cartpole-balance`, 3-step Latent MPC shooting on `reacher-easy`, and 2-iteration Latent CEM on `PushT`):

| Community Benchmark (`vit_small_patch14_dinov2.lvd142m`, 5 seeds: `11, 23, 37, 53, 71`) | Metric | `DINOv2 AvgPool + SIGReg` (`LeWM`) | `DINOv2 AvgPool + A²-JEPA` (`SIGReg + IDM`) | **`jepa-gramreg v0.5.0` (`DINOv2ControlAdapter + GramReg`)** |
| :--- | :--- | :---: | :---: | :---: |
| **3D MuJoCo `dm_control: cartpole-balance`** (`90.6%` video clutter) | Normalized Return (`/ 1000`) | `261.4 ± 67.6` | `615.3 ± 123.9` | **`719.4 ± 109.5`** (`2.75x` `SIGReg`) |
| | Upright Survival (`%`) | `0.0%` | `11.7%` | **`26.7%`** (up to `58.3%`) |
| | Held-Out Pole Angle $R^2$ | `0.117` | `0.583` | **`0.726`** (up to `0.917`) |
| | Uncontrollable Nuisance Variance (`%`) | `93.6%` | `80.4%` (Thm 8) | **`20.9%`** (`3.8x` cleaner than `A²-JEPA`) |
| **3D MuJoCo `dm_control: reacher-easy`** (`91.0%` video clutter) | Shifted-BG Target Reach (`%`) | `5.0%` | `13.3%` | **`25.0%`** (`5.0x` `SIGReg`, up to `41.7%`) |
| | Final Fingertip Distance (`cm`, lower is better) | `24.09 cm` | `23.67 cm` | **`13.55 cm`** (`43%` error reduction) |
| | Held-Out Fingertip `(x, y)` $R^2$ | `-0.050` | `0.093` | **`0.483`** (`5.2x` `A²-JEPA`) |
| **2D Rigid-Body `pymunk + shapely` `PushT`** (video table + 2 pucks) | Held-Out T-Block Pose `(x, y, \phi)` $R^2$ | `-0.023` | `-0.007` | **`0.613`** (up to `0.824`) |
| | Shapely T-Goal Polygon Coverage (`%`) | `25.6%` | `23.5%` | **`34.1%`** (up to `41.9%`) |

---

### v0.4.0: Persistent-background escape (`D = 16`), `5/5`-seed `180°` RGB Swing-Up, and `16×16` Patch-ViT micro-adaptation

#### A. Escaping the `10,000`-background slow ($\alpha = 0.995$) + fast distractor trap (`D_lat = 16`)

| Objective (`D_lat = 16`, 5 seeds, goal captured under shifted background $A_{\text{goal}} \neq A_{\text{ep}}$) | Shifted-Background Stabilization (`%`) | Uncontrollable Nuisance Variance Share (`%`) | Failure / Escape Mechanism |
| :--- | :---: | :---: | :--- |
| **`LeWorldModel` (`Pred + SIGReg`)** (`arXiv:2603.19312`) | `0.64%` | `99.0%` | Collapses onto slow persistent background (`arXiv:2612.26987` Thm 9) |
| **`SADL` (`Pred + SIGReg + Action-Blind Supply`)** (`arXiv:2611.21596`) | `0.76%` | `100.0%` | Both $H$ and $Z$ select slow background (`arXiv:2612.26987` Thm 10) |
| **`Frame-Diff / DCT High-Pass`** (`MotionJEPA` / `E2EWAM` style) | `1.44%` | `99.8%` | Rejects static $A$, hijacked by 8D fast-oscillating distractor $F$ |
| **`A²-JEPA` (`Pred + SIGReg + IDM`)** (`arXiv:2612.28528`) | `20.56%` | `89.6%` | IDM saves 2D state, but `SIGReg` fills 14 channels with background (Thm 8) |
| **`jepa-gramreg v0.4` (`SupplyCoupledBalancedGramReg + IDM`)** | **`53.40%`** (`2.6x` `A²-JEPA`, `83x` `LeWM`) | **`4.7%`** (`19x` cleaner than `A²-JEPA`) | Quenches both slow $A$ and fast $F$ ($W_H = 0$) across all 14 null channels |

#### B. Eliminating `2/5` seed collapse on `64×64` RGB `180°` Swing-Up + 3 moving distractors

| Method (identical `SiameseRotaryEncoder` parameter count & test episodes) | Seed `11` | Seed `23` | Seed `37` | Seed `53` | Seed `71` | **5-Seed Mean** | `cos(theta)` $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single-Chart Global `Balanced-GramReg`** ($S^1$ cancellation) | `0.0%` | `14.1%` | `0.0%` | `3.1%` | `0.0%` | `3.4%` | `0.059` |
| **LeJEPA / `SIGReg`** (isotropic unit covariance) | `15.6%` | `20.3%` | `10.9%` | `18.8%` | `15.6%` | `16.2%` | `0.465` |
| **`Atlas-GramReg` (`v0.3.0`, post-projector only)** | `96.9%` | `26.6%` | `7.8%` | `100.0%` | `100.0%` | `66.2%` | `0.787` |
| **`BN-Free Supply + Atlas-GramReg` (`v0.4.0`)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.989`** |

#### C. Breaking the frozen `1×1 AvgPool` Data Processing Inequality ceiling on a `16×16` (`256`-token) ViT

| Pretrained `16×16` Patch-ViT Readout & Adaptation (`bfloat16`, 5 seeds) | Rod Angle Probe $R^2$ | Closed-Loop Control (Nominal) | Closed-Loop Control (OOD Lighting `0.55× + 0.22`) | Extra Inference Overhead |
| :--- | :---: | :---: | :---: | :---: |
| **Frozen `1×1 AvgPool` + `NullspaceGramianAdapter`** (`Gate 1` DPI ceiling) | `0.528` | `9.1%` | n/a | `0` FLOPs |
| **`PretrainedViTGramRegAdapter` (`v0.4.0`, `encoder_lr = 2e-6` + `0.5` VisPatch + `SpatialSoftmax`)** | **`0.996`** | **`100.0%`** | **`99.4%`** | **`0` backbone FLOPs** (teacher & predictor dropped) |

---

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

<p align="center">
  <img src="docs/assets/card6_atlas_360_summary.png" alt="5-seed 64x64 RGB 180-degree downward-to-upright swing-up and S1 hemisphere cos(theta) linear-probe R2 comparing SIGReg, Single-Chart Global GramReg, and Atlas-GramReg" width="840" />
</p>

## Architecture

```mermaid
flowchart LR
    subgraph Global["Global Topological Planner (Episode Start)"]
        P["Reachability Graph (e.g. Preplay BVP)"]
    end

    subgraph Mid["Mid-Level Planner Bridge (v0.2 + v0.4 Diagnosis)"]
        WA["WaypointAdapter + DirectedLatentMetric"]
        DT["BlockSumRoundTripDriftTrigger\n(Encoder OOD vs Predictor Force Diagnosis)"]
    end

    subgraph Low["Controllable World Model & ViT Adapter (v0.1 + v0.3 + v0.4)"]
        VIT["PretrainedViTGramRegAdapter\n(2e-6 LR + 0.5 VisPatch + SpatialSoftmax)"]
        SUP["BN-Free Log-Det Supply on H\n+ AtlasGramReg / BalancedGramReg on Z"]
        LQR["Guarded float64 DARE + Affine Gravity-Compensated LQR"]
    end

    P -->|"Coarse waypoints [z_w1 ... z_wm]"| WA
    WA -->|"Active subgoal z_wk"| LQR
    LQR -->|"Continuous torque u_t"| Plant["Unstable Visual Plant + Distractors"]
    Plant -->|"RGB frames"| VIT
    VIT -->|"Keypoint features H_t & latent Z_t"| SUP
    SUP -->|"Nullspace-quenched latent z_t"| DT
    DT -->|"Replan only on confirmed drift (5.0x fewer calls)"| P
```

## Installation

Install the package from a local clone with `pip`:

```bash
git clone https://github.com/TPFLegionaire/jepa-gramre.git
cd jepa-gramre
pip install -e .

# Include pytest for running the verification suite:
pip install -e ".[dev]"

# Optional community benchmark & interactive Gradio Space stack (MuJoCo dm_control, timm DINOv2, pymunk PushT, Gradio):
pip install -e ".[benchmarks]"
```

The Python wheel requires only `torch>=2.1` and `numpy>=1.24`. It contains no local CUDA wheel pins (`+cuXXX`) and does not require Lean or `elan` at runtime.

## Quickstart and ecosystem integration

### 1. BN-free supply-coupled `BalancedGramReg` & `AtlasGramReg` (`v0.4.0`)

Pass pre-projector backbone features `h_t` alongside post-projector control latents `z_t` to prevent early seed collapse without `BatchNorm1d` temporal leakage or slow-background selection:

```python
from jepa_gramreg import AtlasGramReg, SupplyCoupledBalancedGramReg, conditional_action_variance_diagnostic

# Optional offline dataset excitation check (A^2-JEPA deterministic-policy detector):
exc = conditional_action_variance_diagnostic(z_t, a_t)
if exc.is_action_starved:
    print(f"Warning: low conditional action variance ratio ({exc.excitation_ratio:.3f}); consider action excitation.")

# Linear / local equilibrium tasks:
reg = SupplyCoupledBalancedGramReg(horizon=6, nullspace_weight=0.50, supply_weight=0.45)
loss, diag = reg(z_t, a_t, z_next, h_t=backbone_h_t, return_diagnostics=True)

# Full 360-degree closed rotary manifolds (S^1 / SO(3)):
atlas = AtlasGramReg(num_charts=8, chart_coord_dim=4, horizon=5, supply_weight=0.55)
atlas_loss, atlas_diag = atlas(z_t, a_t, z_next, h_t=backbone_h_t, return_diagnostics=True)
```

### 2. Turnkey `DINOv2ControlAdapter` & pretrained patch ViTs (`DINOv2` / `DINOv3` / `V-JEPA 2.1`, `v0.4.0` + `v0.5.0`)

```python
import torch
from jepa_gramreg import DINOv2ControlAdapter, PretrainedViTGramRegAdapter

# Turnkey Meta DINOv2-S/14 (Apache-2.0) wrapper with automatic [CLS] stripping,
# spotlight keypoint + sub-patch value pooling, and top-2 block micro-adaptation:
dino_ctrl = DINOv2ControlAdapter.from_pretrained(
    "vit_small_patch14_dinov2.lvd142m",
    upstream_license="Apache-2.0",
    accept_upstream_license=True,
    unfreeze_last_n_blocks=2,
    latent_dim=4,
    spatial_channels=8,
    attended_value_dim=6,
)
z_pair, h_pre, raw_tokens = dino_ctrl.encode_pair(img_prev_01, img_curr_01)

# Or attach PretrainedViTGramRegAdapter directly to DINOv3 (num_prefix_tokens=5: 1 CLS + 4 registers):
adapter = PretrainedViTGramRegAdapter(
    token_dim=1024,          # e.g. DINOv3-L or V-JEPA 2.1-L patch token dim
    latent_dim=8,
    spatial_channels=16,
    attended_value_dim=6,
    num_prefix_tokens=5,
    context_weight=0.50,     # 360-JEPA visible-patch anchor weight
)

# Split optimizer: 2e-6 backbone micro-LR vs 3e-4 adapter LR
opt = torch.optim.AdamW(adapter.parameter_groups(vit_student, encoder_lr=2.0e-6, adapter_lr=3.0e-4))

# Training: supervise both masked and visible tokens + SupplyCoupledBalancedGramReg on z_ctrl
stu_tokens = vit_student(img_t)
with torch.no_grad():
    tea_tokens = vit_teacher(img_t)
patch_loss, _ = adapter.compute_patch_anchor_loss(stu_tokens, tea_tokens, masked_patch_bool)
z_ctrl = adapter(stu_tokens)

# Deployment: discard vit_teacher and adapter.token_predictor (zero extra backbone FLOPs)
```

### 3. Drop-in replacement in `facebookresearch/eb_jepa` and `galilai-group/lejepa`

```python
from jepa_gramreg import EBJEPAGramRegLoss, LeJEPAGramRegLoss

eb_criterion = EBJEPAGramRegLoss(pred_coeff=1.0, gramreg_coeff=1.2, idm_coeff=1.0, horizon=6)
loss, logs = eb_criterion(z_t=z_t, a_t=a_t, z_next=z_next, z_next_pred=z_pred, a_t_pred=idm_pred)

lejepa_reg = LeJEPAGramRegLoss(horizon=6, temper_alpha=0.25, nullspace_weight=0.40)
reg_loss = lejepa_reg(z_t, a_t, z_next)
```

### 4. Cached-plan drift invalidation with encoder-vs-predictor diagnosis (`v0.2.0` + `v0.4.0`)

```python
from jepa_gramreg import AsymmetricQuasimetricHead, BlockSumRoundTripDriftTrigger, WaypointAdapter

metric = AsymmetricQuasimetricHead(latent_dim=32)
drift = BlockSumRoundTripDriftTrigger(latent_dim=32, action_dim=2, block_size=4, threshold=0.35)
drift.calibrate_reference(nominal_training_latents)

adapter = WaypointAdapter(
    fast_actor=lambda z, z_wp: fast_policy(z, z_wp),
    metric=metric,
    drift_trigger=drift,
    arrival_radius=0.20,
)
adapter.set_waypoints(global_graph_waypoints, initial_z=z0)
step_result = adapter.act(z0)
if step_result.needs_global_replan and step_result.drift_decision is not None:
    # `dominant_cause` distinguishes "encoder_shift" (visual/lighting OOD) from "predictor_shift" (physical shove)
    print("Drift detected:", step_result.drift_decision.dominant_cause)
```

### 5. Multimodal contact bifurcation forecasting inside $U_{\text{ctrl}}$ (`v0.6.0`)

```python
from jepa_gramreg import GramianSubspaceFlowPredictor

# Restrict conditional Rectified Flow Matching strictly to the d=5 controllable Gramian axes
# (0 generative parameters or stochastic noise injected into the D-d distractor nullspace):
flow_pred = GramianSubspaceFlowPredictor(latent_dim=32, action_dim=2, subspace_dim=5, hidden_dim=128)

# Training: Procrustes-anchors U_ctrl to prevent eigh sign flips, then computes late-weighted flow MSE
loss_flow, diag = flow_pred.flow_matching_loss(z_t, a_t, z_next, return_diagnostics=True)

# Planning / Branch Rollouts: draw M=8 antipodal-paired future branches [B, 8, 32] via 12-step Heun ODE
branches = flow_pred.sample_branches(z_t, a_t, num_branches=8, num_steps=12)
```

### 6. Autonomous Noisy-TV-immune online exploration inside $U_{\text{ctrl}}$ (`v0.7.0`)

```python
import torch
from jepa_gramreg import GramianCuriosityExplorer, gramian_curiosity_reward

# Active online explorer restricted to the d=2 controllable Gramian subspace (0 reward on ker W_H):
explorer = GramianCuriosityExplorer(latent_dim=16, action_dim=2, subspace_dim=2, num_heads=4)
opt_exp = torch.optim.AdamW(explorer.parameters(), lr=3.0e-3)

# Update Procrustes-anchored SNR Gramian subspace, bootstrapped ensemble, and visitation memory:
loss_ens, cur_diag = explorer.observe_and_update(z_t, a_t, z_next, optimizer=opt_exp)

# Coherent multi-step active shooting toward high-epistemic / unvisited controllable regions:
explore_action = explorer.select_action(z_curr, num_candidates=96, plan_horizon=4)

# Or use the stateless functional prediction-surprise filter directly inside an existing RL / world-model loop:
r_ctrl, rejected_tv_energy = gramian_curiosity_reward(
    z_next_pred, z_next, explorer.anchor.u_basis, return_rejected_energy=True
)
```

## Reproducing unit tests, Lean 4 proofs, RTX 3090 benchmarks, and Gradio Space explorer

```bash
# 1. Run all 30 Python unit tests (GramianCuriosity, O(D)-invariant SNR Gramian, SubspaceFlow, DINOv2/v3, bf16, Gradio app)
pytest -q

# 2. Compile and audit all 10 Lean 4.36.0 theorems (0 sorry, 0 native_decide, 0 custom axioms, -DwarningAsError=true)
python scripts/verify_lean_zero_sorry.py

# 3. Reproduce the 5-seed v0.7.0 GramianCuriosityExplorer Noisy-TV online exploration benchmarks & DINOv2 arena GIF
python benchmarks/v07_gramian_curiosity_benchmarks.py

# 4. Reproduce the 5-seed v0.6.0 GramianSubspaceFlow multimodal bifurcation benchmarks & Dual-Dock PushT GIF
python benchmarks/v06_subspace_flow_benchmarks.py

# 5. Reproduce the 5-seed v0.5.0 real DINOv2-S/14 community benchmarks (MuJoCo dm_control + pymunk PushT) & rollout GIFs
python benchmarks/v05_dinov2_community_benchmarks.py

# 6. Launch the interactive Gradio / Hugging Face Space DINOv2 keypoint & Gramian explorer
python app/gradio_space_app.py

# 7. Reproduce earlier Paper #2 Gate probes and 5-seed v0.2 / v0.3 / v0.4 RGB benchmarks + cards
python benchmarks/paper2_gate_probe.py
python benchmarks/v02_v03_visual_benchmarks.py
python benchmarks/v04_benchmarks_and_cards.py
```

## Lineage, related repositories, and acknowledgments

`jepa-gramreg` builds directly on the open-source JEPA, world-modeling, formal verification, and control-theory literature. We thank the authors and maintainers of the following works and repositories:

### Foundational JEPA architectures and open-source libraries
- **I-JEPA, V-JEPA 2 & V-JEPA 2.1:** Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, Mike Rabbat, Yann LeCun, Nicolas Ballas, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes, Koustuv Sinha, Artem Zholus, and collaborators at Meta FAIR (*I-JEPA*, CVPR 2023, [`arXiv:2301.08243`](https://arxiv.org/abs/2301.08243); *V-JEPA 2*, 2025, [`arXiv:2506.09985`](https://arxiv.org/abs/2506.09985); *V-JEPA 2.1*, 2026, `arXiv:2603.14482`).
- **EB-JEPA (`facebookresearch/eb_jepa`):** Basile Terver, Randall Balestriero, Megi Dervishi, David Fan, Quentin Garrido, Tushar Nagarajan, Koustuv Sinha, Wancong Zhang, Mike Rabbat, Yann LeCun, and Amir Bar (*A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures*, 2026, [`arXiv:2602.03604`](https://arxiv.org/abs/2602.03604), [GitHub](https://github.com/facebookresearch/eb_jepa), Apache-2.0).
- **LeJEPA (`galilai-group/lejepa`):** Randall Balestriero and Yann LeCun (*LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*, 2025, [`arXiv:2511.08544`](https://arxiv.org/abs/2511.08544), [GitHub](https://github.com/galilai-group/lejepa)).
- **LeWorldModel & stable-worldmodel (`lucas-maes/le-wm`, `galilai-group/stable-worldmodel`):** Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, Randall Balestriero, and collaborators (*LeWorldModel*, 2026, [`arXiv:2603.19312`](https://arxiv.org/abs/2603.19312), [GitHub](https://github.com/lucas-maes/le-wm); *stable-worldmodel*, 2026, `arXiv:2605.21800`, [GitHub](https://github.com/galilai-group/stable-worldmodel), MIT).
- **DINO-WM (`gaoyuezhou/dino_wm`) & Meta DINOv2 (`facebookresearch/dinov2`, `huggingface/pytorch-image-models`):** Gaoyue Zhou, Hengkai Pan, Yann LeCun, and Lerrel Pinto (*DINO-WM*, 2024, [`arXiv:2411.04983`](https://arxiv.org/abs/2411.04983), [GitHub](https://github.com/gaoyuezhou/dino_wm)); Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, Mahmoud Assran, Nicolas Ballas, Wojciech Galuba, Russell Howes, Po-Yao Huang, Shang-Wen Li, Ishan Misra, Michael Rabbat, Vasu Sharma, Gabriel Synnaeve, Hu Xu, Hervé Jegou, Julien Mairal, Patrick Labatut, Armand Joulin, and Piotr Bojanowski (*DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024, [`arXiv:2304.07193`](https://arxiv.org/abs/2304.07193), [GitHub](https://github.com/facebookresearch/dinov2), Apache-2.0); Ross Wightman (`timm`, Apache-2.0).
- **Community continuous-control & contact manipulation suites (`google-deepmind/dm_control`, Distracting Control Suite, `Push-T`):** Yuval Tassa, Yotam Doron, Alistair Muldal, Tom Erez, Yazhe Li, Diego de Las Casas, David Budden, Abbas Abdolmaleki, Josh Merel, Andrew Lefrancq, Timothy Lillicrap, and Martin Riedmiller (*DeepMind Control Suite*, 2018, [`arXiv:1801.00690`](https://arxiv.org/abs/1801.00690), Apache-2.0); Austin Stone, Oscar Ramirez, Kurt Konolige, and Rico Jonschkowski (*The Distracting Control Suite*, 2021, [`arXiv:2101.02722`](https://arxiv.org/abs/2101.02722)); Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, and Shuran Song (*Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* / `Push-T`, RSS 2023 / IJRR 2024, [`arXiv:2303.04137`](https://arxiv.org/abs/2303.04137)).

### Impossibility results, demand-supply geometry, identifiability, and slow-feature mitigations
- **Formal JEPA impossibility theorems (`jsmy-CTH/why-jepa-can-fail`):** Tianhao Chen (*Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical Impossibility Result for Predictive Representation Learning*, December 2026, `arXiv:2612.26987`, [GitHub](https://github.com/jsmy-CTH/why-jepa-can-fail)), motivating our Lean 4 Theorems 7–8 and strict `-DwarningAsError=true` / `declarations.tsv` verification hygiene.
- **SADL (`zju3dv/SADL`):** Junhan Sun, Yigui Feng, Mingzhe Liu, Haoyan Xu, Lei Ye, Ziqi Han, Hanru Bai, Yanzhao Zhang, Hao Zhao, and Guofeng Zhang (*SADL: On the Demand-Supply Geometry of Representation Collapse*, 2026, `arXiv:2611.21596`, [GitHub](https://github.com/zju3dv/SADL), MIT), inspiring our BatchNorm-free controllable supply-demand coupling.
- **A²-JEPA:** Jin Li, Yijun Shen, Mingxi Huang, Boyao Yang, Jingheng Ma, Zhiwei Yu, Sen Cui, and Changshui Zhang (*A²-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models*, December 2026, `arXiv:2612.28528`), motivating `conditional_action_variance_diagnostic` and Theorem 8's multi-dimensional `SIGReg + IDM` comparison.
- **Inverse dynamics & non-isotropic JEPA geometry:** Leonardo F. Toso, Yann LeCun, James Anderson, and Othmane Bounou (*Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models*, 2026, `arXiv:2610.07540`); Rishabh Das and Pratik Chaudhari (*LeJEPA Features Are Not Isotropic, and Should Not Be*, 2026, `arXiv:2611.31216`); H. Kang et al. (*AnisoWM*, 2026, `arXiv:2609.37441`); Vishal Das and Vivek Khetan (`arXiv:2612.18975`).
- **Content–Geometry Tradeoff, MotionJEPA & E2EWAM:** Mengye Ren, Ying Wang, Christopher Hoang, Yilun Kuang, and Yann LeCun (*The Content–Geometry Tradeoff in World Models: When JEPA Learns Latent Maps*, 2026, `arXiv:2611.35007`, motivating `GatedResidualPredictor`); Markus Karmann, Shile Li, Christian Internò, Bruno Andreis, David Klindt, Randall Balestriero, Jindong Gu, Philip Torr, and collaborators (*MotionJEPA*, ICLR 2027, `arXiv:2609.23881`); Junming Zhao, Shi Sheng, Jiacheng You, Chenxi Li, Bowen Hu, Chengbo Yuan, Yingdong Hu, Weirui Ye, and Yang Gao (*E2EWAM*, 2026, `arXiv:2611.41351`, motivating `temporal_variance_fraction`).
- **Latent identifiability (`klindtlab/lejepa-identifiability`, `DSReg`, `SplitJEPA`):** David Klindt, Yann LeCun, and Randall Balestriero (*When Does LeJEPA Learn a World Model?*, NeurIPS 2026, `arXiv:2605.26379`, [GitHub](https://github.com/klindtlab/lejepa-identifiability), MIT); Yujia Zheng, David Klindt, Randall Balestriero, and Bernhard Schölkopf (*DSReg*, 2026, `arXiv:2610.09457`); Ruijin Hua, Zichuan Liu, Zhuokai Zhao, and Yujia Zheng (*SplitJEPA*, 2026, `arXiv:2610.12349`).
- **Spectral entropy effective rank:** Olivier Roy and Martin Vetterli (*The Effective Rank: A Measure of Effective Dimensionality*, EUSIPCO 2007).

### Pretrained ViT adaptation, world-action models, topological planning, and diagnostics
- **360°-JEPA (`DeepCybo-PhysAI/360-JEPA`) & PhyState:** Yao Zhang, Shijie Lian, Bin Yu, Haishan Liu, Changti Wu, Hang Phung, Zheng Hu, Ruoqi Yang, Tao Luo, Kai Hu, Yichao Du, Zhirui Zhang, Zhaoyang Zeng, Yu Wu, and Kai Chen (*360°-JEPA: Latent Prediction Is All You Need*, December 2026, `arXiv:2612.22573`, [GitHub](https://github.com/DeepCybo-PhysAI/360-JEPA), MIT, motivating `visible_masked_patch_loss` at `encoder_lr = 2e-6`); Yuqun Wu, Vikram Voleti, Derek Hoiem, Shenlong Wang, Mark Boss, and collaborators (*PhyState*, December 2026, `arXiv:2612.28870`).
- **LeWAM (`MinghaoFu/lewam`) & INTACT (`zju3dv/INTACT-JEPA`):** Minghao Fu, Tavis Siebert, Eryk Halicki, and Randall Balestriero (*LeWAM: End-to-End World and Action Modeling with JEPAs*, 2026, `arXiv:2610.12818`, [GitHub](https://github.com/MinghaoFu/lewam), MIT, validating `SpatialSoftmaxPool2d`); Junhan Sun, Hao Zhao, Guofeng Zhang, and collaborators (*INTACT*, 2026, `arXiv:2607.26056`, [GitHub](https://github.com/zju3dv/INTACT-JEPA), MIT).
- **Preplay, Round-Trip Check & Drift Diagnosis:** Zihan Jin, Shawn Li, Yuehan Qin, Defu Cao, and Yue Zhao (*Preplay*, 2026, `arXiv:2612.21260`); Huiyuan Tian, Chih-Yung Wen, and Shijian Li (*Round-Trip Check*, 2026, `arXiv:2611.27124`); Belén Gotz and collaborators (*Detection Is Free, Diagnosis Is Not*, NeurIPS 2026 InterpScience Workshop, motivating `DriftDecision` encoder-vs-predictor decomposition); Zheyuan Zhang (*ExpJEPA*, 2026).
- **Fast-JEPA, Drift-JEPA & community pedagogy:** Yao Zhang et al. (`arXiv:2611.25927`); Yuntian Gao (`arXiv:2606.26217`); Menghao Yin et al. (`arXiv:2612.22331`); `@paradite_` for the 0%-to-100% visual JEPA pipeline taxonomy.
- **Conditional Flow Matching, Rectified Flow & Orthogonal Procrustes Alignment (`v0.6.0`):** Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le (*Flow Matching for Generative Modeling*, ICLR 2023, [`arXiv:2210.02747`](https://arxiv.org/abs/2210.02747)); Xingchao Liu, Chengyue Gong, and Qiang Liu (*Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*, ICLR 2023, [`arXiv:2209.03003`](https://arxiv.org/abs/2209.03003)); Peter H. Schönemann (*A Generalized Solution of the Orthogonal Procrustes Problem*, Psychometrika 1966).
- **Intrinsic Curiosity, Noisy-TV Exploration, Epistemic World-Model Disagreement & Coherent MPC (`v0.7.0`):** Deepak Pathak, Pulkit Agrawal, Alexei A. Efros, and Trevor Darrell (*Curiosity-driven Exploration by Self-supervised Prediction* / `ICM`, ICML 2017, [`arXiv:1705.05363`](https://arxiv.org/abs/1705.05363)); Yuri Burda, Harrison Edwards, Amos Storkey, and Oleg Klimov (*Exploration by Random Network Distillation* / `RND` & Noisy-TV formulation, ICLR 2019, [`arXiv:1810.12894`](https://arxiv.org/abs/1810.12894)); Pranav Shyam, Wojciech Jaśkowski, and Faustino Gomez (*Model-Based Active Exploration* / `MAX`, ICML 2019, [`arXiv:1810.12162`](https://arxiv.org/abs/1810.12162)); Ramanan Sekar, Oleh Rybkin, Kostas Daniilidis, Pieter Abbeel, Danijar Hafner, and Deepak Pathak (*Planning to Explore via Self-Supervised World Models* / `Plan2Explore`, ICML 2020, [`arXiv:2005.05960`](https://arxiv.org/abs/2005.05960)); Cristina Pinneri, Shambhuraj Sawant, Sebastian Blaes, Jan Achterhold, Joerg Stueckler, Michal Rolinek, and Georg Martius (*Sample-Efficient Cross-Entropy Method for Real-Time Planning* / `iCEM`, CoRL 2020, [`arXiv:2008.06389`](https://arxiv.org/abs/2008.06389)).

## Citation

If you use `jepa-gramreg`, `Balanced-GramReg`, `SupplyCoupledBalancedGramReg`, `BlockSumRoundTripDriftTrigger`, `Atlas-GramReg`, `PretrainedViTGramRegAdapter`, `GramianSubspaceFlowPredictor`, or `GramianCuriosityExplorer` in academic or industrial work, cite:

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
