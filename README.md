# jepa-gramreg

Complete 3-column benchmark sweep (`v1.9.0` / `lerobot_policy_jepa_gramreg v0.9.0`, Lean 4.36.0 Theorem 21): centered second-order spatial orientation moments (`SpatialSoftmaxPool2d(include_second_moments=True)`, `PretrainedViTGramRegAdapter(..., include_second_moments=True)`), zero-privilege causal spatial flicker masking & trimmed-IQR solid-interior white-balance (`fit_unsupervised_causal_spatial_mask`, `TrimmedIQRChannelNorm`), closed-loop mechanism-progress subgoal routing & 2-step midpoint / bifurcation-gated consensus Reflow (`compute_mechanism_guided_subgoal`, `PRAGReflowActionDistiller.predict_bifurcation_gated`, `predict_two_step_midpoint`), Unified Voronoi-subgoal-routed 1-step `PRAG`-Reflow planning, task-queried multi-camera `DINOv2` precision-gated belief filtering, and affine-invariant retina contrast (`HierarchicalPRAGReflowPlanner`, `infer_active_macro_mechanism_subspace`, `DINOv2ControlAdapter.encode_multicam_with_gates`, `PretrainedViTGramRegAdapter(..., task_cond_dim=2)`, `LocalRetinaContrastNorm(affine_invariant=True)`), 1-step Markovian `PRAG`-Reflow action-chunk distillation & contact-guarded selective nullspace quenching (`PRAGReflowActionDistiller`, `selective_contact_nullspace_mask`), live-target clean-latent subspace flow matching & unlabelled video co-training (`GramianSubspaceFlowPredictor(live_target_gradients=True)`), zero-privilege `ORAG + PRAG` dual-residual action grounding (`DualResidualActionGrounder`), zero-gradient surprise-gated tropical Voronoi edge surgery (`HierarchicalGramianPlanner.sever_edge_on_surprise`), Contact-Transitive & Kalman minimal-realization (Controllability + Observability + Contact-Transitive Gramian) spectral regularization, multi-task shared-actuator Gramian co-training & zero-shot `Sim-to-Wild` nullspace quenching (`MultiTaskSharedActuatorGramReg`, `infer_multitask_world_subspace`), complementary 3D stereo observability (`infer_complementary_stereo_subspace`, `LocalRetinaContrastNorm`), directional anisotropic & multi-camera precision-gated occlusion belief filtering & object permanence (`KalmanWorldBeliefFilter` in `U_world`), hierarchical Voronoi-witnessed multi-horizon subgoal planning (`H-JEPA` in `U_world`), holonomic ego-shadow immunity, BatchNorm-free supply-demand coupling, multi-chart manifold atlases, Procrustes-anchored subspace conditional flow matching, Noisy-TV-immune online intrinsic exploration, Marchenko-Pastur automatic rank inference, Hugging Face `LeRobot` camera world models, pretrained ViT micro-adapters, and diagnostic block-sum drift triggers for Joint-Embedding Predictive Architecture (JEPA) world models.

[![CI](https://github.com/TPFLegionaire/jepa-gramre/actions/workflows/ci.yml/badge.svg)](https://github.com/TPFLegionaire/jepa-gramre/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb)
[![Zenodo Paper 2 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25671488.svg)](https://doi.org/10.5281/zenodo.25671488)
[![Zenodo Paper 1 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25316851.svg)](https://doi.org/10.5281/zenodo.25316851)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Lean 4.36.0](https://img.shields.io/badge/Lean-4.36.0%20(21%20theorems%2C%200%20sorry%2C%200%20custom%20axioms)-blue.svg)](lean/)
[![Version](https://img.shields.io/badge/Release-v1.9.0-16a34a.svg)](pyproject.toml)
[![Hugging Face Space](https://img.shields.io/badge/Hugging%20Face%20Space-Live%20Explorer-f59e0b.svg)](https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg)
[![3D Ecosystem Atlas](https://img.shields.io/badge/Three.js%203D%20Atlas-JEPA%20Ecosystem-10b981.svg)](https://tpflegionaire.github.io/jepa-gramre/jepa_ecosystem_3d_atlas.html)
[![Cosmos 3D Odyssey](https://img.shields.io/badge/Three.js%203D%20Story-Cosmos%20Odyssey-f59e0b.svg)](https://tpflegionaire.github.io/jepa-gramre/jepa_cosmos_odyssey_3d.html)

<p align="center">
  <img src="docs/assets/card1_pixel_rollout_comparison.gif" alt="Closed-loop 64x64 RGB CartPole stabilization under moving visual distractors: Balanced-GramReg keeps the pole upright while isotropic LeJEPA SIGReg drops it" width="840" />
</p>
<p align="center">
  <em>v0.1.0 Upright Stabilization: Closed-loop 64x64 RGB CartPole control from raw camera pixels with three high-contrast bouncing distractor sprites. Isotropic whitening (LeJEPA / SIGReg, left, 0.0% success) crushes the unstable tilt signal beneath distractor variance and drops the pole. Balanced-GramReg (right, 82.3% success across 5 seeds) amplifies controllable unstable directions, suppresses the distractor nullspace, and holds the pole upright.</em>
</p>

## What this package does

`jepa-gramreg` is a pure-PyTorch plugin layer for action-conditioned JEPA world models. It imports directly into [`huggingface/lerobot`](https://github.com/huggingface/lerobot), [`WayneJin0918/LatentLab`](https://github.com/WayneJin0918/LatentLab), [`facebookresearch/eb_jepa`](https://github.com/facebookresearch/eb_jepa), [`galilai-group/lejepa`](https://github.com/galilai-group/lejepa), [`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm), [`galilai-group/stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel), [`zju3dv/SADL`](https://github.com/zju3dv/SADL), and [`MinghaoFu/lewam`](https://github.com/MinghaoFu/lewam).

Self-supervised world models predict future states in an abstract embedding space rather than reconstructing every camera pixel. To stop the encoder from collapsing every input to the same constant vector, standard libraries add an isotropic variance and covariance penalty (`VICReg` or `SIGReg`) that forces every embedding axis to have equal unit variance ($\Sigma_z \to I_D$).

Equal variance works well for static image classification, but breaks continuous physical control across nineteen distinct failure walls, which `jepa-gramreg` resolves across nineteen modular releases:

1. **Unstable balance under visual clutter (`v0.1.0` `BalancedGramReg`):** An unstable tilt grows exponentially over $H$ prediction steps, so forcing unit variance forces the encoder to shrink small initial tilt angles exponentially by $|\lambda_{\max}|^{-H}$ while giving background clutter equal variance. `BalancedGramReg` shapes latent covariance toward a floor-anchored, log-tempered **Controllability Gramian** $\Sigma_{\text{Gram}} = U_{\text{ctrl}} \operatorname{diag}(w) U_{\text{ctrl}}^\top$ and quenches uncontrollable distractor nullspaces ($\ker W_H$).
2. **Identifiable $k$-step block-sum drift diagnosis during waypoint tracking (`v0.2.0` `BlockSumRoundTripDriftTrigger` + `WaypointAdapter`):** Hierarchical subgoal and reachability-graph planning in JEPAs is well established in prior work (`H-JEPA` `arXiv:2610.06805`, `Short Hops, Long Plans` `arXiv:2612.11606`, `JEPA-CTS` `arXiv:2612.09657`, `LeShell` `arXiv:2612.27309`, `Preplay` `arXiv:2612.21260`). Our specific `v0.2.0` contribution is **`BlockSumRoundTripDriftTrigger`** (**Theorems 4 & 5**): proving that 1-step forward-inverse gates have zero discrepancy prior to dead-end wall contact and per-step inverse dynamics is unidentifiable under zero-sum perturbations $(a_1 + \delta, a_2 - \delta)$, whereas $k$-step action block-sums trigger global graph re-queries only when an external shove or force disturbance occurs (`90.8%` RGB goal reach at **`5.0x` fewer global planner calls**), with `v0.4.0` separating **encoder OOD visual shifts** from **predictor physical force shifts**.
3. **Full $360^\circ$ rotary swing-up on closed manifolds (`v0.3.0` `AtlasGramReg` + `LocalChartLQRAtlas`):** Across a full $360^\circ$ circle ($S^1$), any single global linear control matrix cancels $+B_z(0^\circ)$ at the top against $-B_z(180^\circ)$ at the bottom ($\oint_{S^1} \frac{\partial h}{\partial \theta}\,d\theta = 0$). `AtlasGramReg` partitions the embedding manifold into overlapping local coordinate charts via farthest-point seeding with affine gravity-feedforward LQR handoffs.
4. **Persistent-background impossibility escape, `5/5`-seed collapse elimination, and `16×16` ViT micro-adaptation (`v0.4.0` `SupplyCoupledBalancedGramReg` + `PretrainedViTGramRegAdapter`):**
   - **Escaping persistent-background & multi-dimensional clutter traps (`Theorems 7 & 8`):** Action-blind objectives (`LeJEPA`, `LeWorldModel`, `SADL`) collapse to `~1%` chance whenever a nuisance background persists longer than the task state (`arXiv:2612.26987`), while keeping isotropic `SIGReg` alongside an inverse-dynamics head (`A²-JEPA`, `arXiv:2612.28528`) still fills the remaining $D - d_{\text{ctrl}}$ channels with unit-variance background clutter (`89.6%` nuisance variance). `SupplyCoupledBalancedGramReg` quenches both slow backgrounds and fast moving distractors to **`4.7%` nuisance variance** (`53.4%` vs `20.6%` `A²-JEPA` and `0.6%-1.4%` `LeWM`/`SADL`/`Frame-Diff` under shifted backgrounds).
   - **BatchNorm-free controllable supply coupling (`5/5` seeds at `100.0%`):** Coupling pre-projector log-determinant capacity $k(H) = \frac{1}{D \log(1+\alpha)}\log\det(I + \alpha \Sigma_{\text{LW}}(H))$ and Hadamard off-diagonal decorrelation strictly to controllable Gramian demand eliminates `v0.3.0`'s `2/5` pre-projector seed collapse, lifting `180-degree` RGB Swing-Up from `66.2%` (`[96.9%, 26.6%, 7.8%, 100%, 100%]`) to **`100.0%` across all `5/5` seeds (`[100%, 100%, 100%, 100%, 100%]`)** without `BatchNorm1d` temporal leakage or cached-`D(0)` batch-size drift.
   - **Zero-inference-overhead `16×16` Patch-ViT micro-adapter:** Replaces spatial `1×1 AvgPool` (capped at `R² = 0.528`, `9.1%` control by the Data Processing Inequality) with a `1×1` token keypoint filter + contrast-invariant `SpatialSoftmaxPool2d` + visible-patch anchoring (`context_weight = 0.50`, `encoder_lr = 2e-6` in `bfloat16`, teacher and token-predictor discarded at test time), reaching **`R² = 0.996`**, **`100.0%` nominal control**, and **`99.4%` OOD shifted-lighting control**.
5. **Pretrained Meta `DINOv2-S/14` (`Apache-2.0`) on 3D MuJoCo `dm_control` and rigid-body `PushT` (`v0.5.0` `DINOv2ControlAdapter` + spotlight-attended sub-patch value readout):** On real `14×14`-pixel `DINOv2` tokens where `>90%` of camera pixels are moving video distractors and goal images come from unseen background scenes ($A_{\text{goal}} \neq A_{\text{ep}}$), spatial `1×1 AvgPool` blurs thin joints and T-blocks (`Finger XY R² = -0.050`, `PushT Pose R² = -0.023`), while coordinate-only `SpatialSoftmax` loses sub-patch orientation inside `14×14` tiles. `DINOv2ControlAdapter` pairs contrast-invariant keypoint coordinates `(exp_x, exp_y)` with spotlight-attended sub-patch `DINOv2` value vectors and `SupplyCoupledBalancedGramReg`, cutting uncontrollable nuisance variance on 3D MuJoCo `cartpole-balance` from `93.6%` (`SIGReg`) and `80.4%` (`A²-JEPA`) down to **`20.9%`** (`719.4 / 1000` return vs `261.4` `SIGReg`), lifting shifted-background 3D MuJoCo `reacher-easy` goal reach **`5.0x` over `SIGReg`** (`25.0%` vs `5.0%`, `XY R² = 0.483`), and lifting rigid-body `PushT` pose decoding from `R² = -0.023` (`SIGReg`) and `-0.007` (`A²-JEPA`) to **`R² = 0.613`** (`34.1%` vs `23.5%-25.6%` polygon IoU).
6. **Multimodal symmetric contact bifurcations without ambient-distractor diffusion (`v0.6.0` `GramianSubspaceFlowPredictor` + `ProcrustesSubspaceAnchor`, closing `C04`):** Whenever symmetric contact or dual-docking splits outcomes into `{z_0 + \Delta, z_0 - \Delta}` (such as head-on T-block pushing or symmetric obstacle deflection), deterministic L2 JEPA predictors (`I-JEPA`, `V-JEPA`, `VL-JEPA`) uniquely output the unbranched midpoint $z_0$ (**Theorem 9**) and drive straight into the dead-zone, while full-ambient latent diffusion wastes generative capacity modeling $K_{\text{null}}$ unpredictable background channels. `GramianSubspaceFlowPredictor` anchors the `d`-dimensional controllable basis $U_{\text{ctrl}}$ continuously across SGD steps via orthogonal Procrustes alignment ($R^* = P Q^\top \in O(d)$) and runs `12`-step Heun Rectified Flow Matching strictly inside $U_{\text{ctrl}}$ (`0.00000` generative spread injected into $\ker W_H$), lifting safe bifurcation-corridor reach **`8.0x` over deterministic L2** (`44.8%` vs `5.6%`, cutting collision crashes `5.0x` from `88.0%` to `17.6%`) and lifting `DINOv2-S/14` symmetric Dual-Dock `PushT` coverage **`2.91x` over `v0.5.0` deterministic L2** (`45.1%` vs `15.5%` IoU, cutting bimodal Chamfer error `2.77x` from `0.736` to `0.266`).
7. **Autonomous Noisy-TV-immune online world-model exploration (`v0.7.0` `GramianCuriosityExplorer` + `gramian_curiosity_reward`, `Theorem 10`):** Online world models that explore by chasing ambient latent prediction error (`ICM`, `RND`, `Plan2Explore` in $\mathbb{R}^D$) get hijacked whenever an uncontrollable background region produces high stochastic or broadcast entropy (**Theorem 10**). `ProcrustesSubspaceAnchor` estimates an $O(D)$-rotationally-invariant Signal-to-Innovation-Noise Gramian $W_{\text{SNR}} = M W_H(\hat{A}, \hat{B}) M$ with $M = (\Sigma_{\text{resid}} + \tau^2 I_D)^{-1/2}$, while `GramianCuriosityExplorer` restricts ensemble Shannon epistemic information gain $\frac{1}{2}\log(1 + \operatorname{Var}_{\text{epist}} / (\hat{\sigma}_{\text{aleatoric}}^2 + 10^{-3}))$ and kinetic-gated Mahalanobis + RBF visitation novelty strictly to $U_{\text{ctrl}}$ (`0` intrinsic reward assigned to $\ker W_H$). Across 5 seeds on a `16D` two-regime Noisy-TV plant, `GramianCuriosityExplorer` cuts Noisy-TV trapping from `70.4%` (`Ambient`) to `33.2%`, lifts workspace coverage from `25.0%` (`Random`) and `41.1%` (`Ambient`) to **`71.1%`**, and lifts zero-shot outer-room goal reaching from **`0.0%` (`Random` and `Ambient`) to `72.8%`**. On real pretrained Meta `DINOv2-S/14` (`140×140` 4-quadrant visual arena with a `21.0x`-entropy broadcast Noisy-TV corner), it cuts TV dwell **`2.24x`** (`21.1%` vs `47.2%`), expands 4-quadrant visual coverage to **`82.2%`**, and reaches **`96.2% ± 5.0%`** zero-shot shifted-background outer-room visual goals vs `32.5% ± 28.9%` (`Ambient`, where TV addiction degrades control below `57.5%` `Random`).
8. **Zero-hint automatic controllable rank discovery, ambient-frame visitation memory, and live Hugging Face Space (`v0.8.0` `infer_controllable_subspace(..., subspace_dim=None)`, `Theorem 11`):** Early subspace modules required knowing the robot's controllable dimension `subspace_dim` in advance, and storing ring-buffer novelty coordinates in old subspace frames drifted when $U_{\text{ctrl}}$ rotated online. `infer_controllable_subspace` fits $O(D)$-invariant state-whitened dynamics, pulls studentized $W_{\text{SNR}}$ eigenvectors back to ambient space via `QR(M @ U_SNR)`, thresholds against the Marchenko-Pastur Wishart noise edge plus adjusted directional $R^2$ (**Theorem 11**), and stores `visited_ambient_ring` in raw ambient latents with automatic re-projection on every basis update. On the `16D` Noisy-TV plant with `subspace_dim=None`, it discovers the exact `2D` controllable rank across all `5/5` seeds (`[2, 2, 2, 2, 2]`), eliminates `v0.7.0`'s single-seed burst outlier (`seed 53`: `0.0%` to **`97.2%`**), lifts 5-seed outer-room reach to **`92.2%` vs `1.7%` matched Ambient**, cuts TV trapping **`6.3x`** (`11.5%` vs `72.1%`), and powers the live [Hugging Face Space explorer](https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg).
9. **Turnkey Hugging Face `LeRobot` camera world models and 14-DoF bimanual manipulation scaling (`v0.9.0` `LeRobotGramRegWorldModel` + `min_var_per_ctrl_dim`):** Real `LeRobot` datasets concatenate multi-episode Parquet chunks across heterogeneous physical action units (`[12..510]` pixels in `lerobot/pusht_image` vs `[-1.5, 1.5]` joint radians in 14-DoF bimanual `ALOHA`) and mix large-sweep shoulder joints with `1.5`-pixel fine wrist/gripper motions. `extract_lerobot_transition_batch` filters `episode_index` and `next.done` boundaries automatically, `LeRobotActionNormalizer` persists unit statistics in `state_dict`, and `SupplyCoupledBalancedGramReg(min_var_per_ctrl_dim=0.85, ctrl_threshold_rel=1e-4)` scales target controllable trace with active DoF while protecting `1:50` fine gripper modes. Across 5 seeds on real recorded human episodes held out strictly by `episode_index` under unseen shifted goal backgrounds, `LeRobotGramRegWorldModel` lifts Shifted-BG Latent-MPC Top-1 human action retrieval **`17.7x` over `LeWM` (`AvgPool + SIGReg`)** on `lerobot/pusht_image` (`67.1%` vs `3.8%`, MPC $R^2 = 0.951 \pm 0.005$ vs $-1.209$) while cutting true paired-frame background nuisance **`12.2x` below a matched `Spotlight + SIGReg + IDM` ablation** (`2.0%` vs `24.3%`, and `49.2x` below `LeWM` `98.5%`), and lifts 14-DoF bimanual `lerobot/aloha_sim_insertion_human_image` Latent-MPC Top-1 **`3.74x` over `LeWM`** (`22.8%` vs `6.1%`, MPC $R^2 = +0.505$ vs $-0.633$, `7.6%` vs `70.7%` background nuisance) while auto-discovering the bimanual controllable rank (`[17, 14, 13, 16, 15]`, mean `15.0`) with `subspace_dim=None`.
10. **Kalman minimal-realization controllability-observability duality and closed-loop `LeRobot` physics execution (`v1.0.0` / `v1.0.1` `KalmanMinimalGramReg` + `infer_kalman_task_subspace`, `Theorem 12`):** Prior to gripper contact, resting tabletop objects (such as a peg, socket, or block before grasp) have zero immediate motor derivative ($B_z = 0$), causing pure Controllability-Gramian masking ($W_H$) to discard passive task targets (`0.4%` 2-stage reach, `Peg+Socket R² = -0.006`). Drawing on Kalman's (1960) minimal-realization duality, `KalmanMinimalGramReg` augments $U_{\text{ctrl}}$ with orthogonal directions in $U_{\text{ctrl}}^\perp$ whose canonical squared correlation with residualized policy/contact innovations (`obs_targets`) exceeds the Wachter/Marchenko-Pastur extreme-value null edge (**Theorem 12**), quenching only the true distractor nullspace $\ker W_H \cap \ker O_H$. Across 5 seeds on a `16D` $O(16)$-mixed 2-stage pre-contact Pick-and-Insert benchmark ($K = 26$ few-shot adaptation under shifted background clutter, with stage-signed `obs_targets = a_t * (2 * stage - 1)` paired fairly against stage-conditioned baselines), `KalmanMinimalGramReg` discovers the exact `ctrl = 2, obs = 4 -> minimal_task_rank = 6` across all `5/5` seeds, lifts 2-stage Pick-and-Insert success from **`0.4% ± 0.5%` (`v0.9.0` pure $W_H$), `11.2% ± 6.0%` (`LeWM`), and `11.8% ± 4.5%` (`SIGReg + IDM`) to `76.0% ± 22.6%`** (`[65, 100, 88, 90, 37]`, `Peg+Socket R² = +0.972`), and cuts background nuisance **`76.5x` below `SIGReg + IDM`** (`1.2%` vs `91.8%`). On live 22-step closed-loop `DINOv2-S/14` `pymunk` `PushT` physics rollouts driving turnkey `LeRobotGramRegWorldModel.plan_action_cem` (`horizon = 1`) toward unseen shifted-room goal images, separating `ctrl_basis` ($U_{\text{ctrl}}$ for 1-step motor impulses) from `task_basis` ($U_{\text{ctrl}} \oplus U_{\text{obs}}$ for state) reaches **`41.2% ± 6.0%` Shapely IoU** vs `31.3% ± 8.4%` (`Spotlight + SIGReg + IDM`) and `20.5% ± 1.8%` (`LeWM`) (trading `-4.9 pp` against `v0.9.0` pure-pusher `W_H`'s `46.1% ± 2.0%` 1-step CEM IoU in exchange for lifting resting T-block subspace $R^2$ from `-0.030` to `+0.258`, up to `+0.687`, with the lowest shifted-room background nuisance overall at **`4.8%`** vs `42.8%` `Spotlight + SIGReg` and `99.4%` `LeWM`).
11. **Contact-transitive 100% reward-free random-play discovery and holonomic ego-shadow immunity (`v1.1.0` `ContactTransitiveGramReg` / `CTC-JEPA` + `infer_contact_transitive_subspace`, `Theorem 13`):** During undirected random play (`~5-17%` sparse accidental collisions and zero goal-seeking policy), future motor actions do not respond to object positions ($O_H = 0$), so both pure 1-step IDM/controllability (`SMWM`, `CF-JEPA`) and pre-contact Kalman (`v1.0.1`) discard passive tabletop objects, while memoryless nonlinear cast shadows and wrist-camera glare $\psi(s_{\text{ego}})$ carry non-zero motor derivatives ($\nabla_a \psi \neq 0$) that flip motor direction backwards when room illumination reverses (**Theorem 13**). `infer_contact_transitive_subspace` prunes holonomic ego-shadows via degree-2 polynomial Hankel independent-state unmixing, isolates sparse-contact passive objects in $U_{\text{ctrl}}^\perp$ via a Fisher-Wachter contact-to-free innovation ratio paired with causal actuated impulse alignment (rejecting bursty Noisy-TVs and `25x`-variance slow wallpaper), and shapes encoder representations with **precision-dual oblique normal-equation preconditioning** ($\|n^{-1} \Sigma_h^{-1} H^\top ((Z - \mu_Z) - Z_{\text{target}})\|_F^2$) so `300:1` collinear shadow valleys converge cleanly. Across 5 seeds in a 9-method head-to-head against 7 December 2026 JEPA baselines plus `v1.0.1` (`LeWM`, `SADL`, `MotionJEPA`, `LpWM`, `Slow-Feature SVReg`, `SMWM`, `CF-JEPA`, `v1.0.1`), `CTC-JEPA` lifts `16D -> 8D` $O(16)$-mixed random-play 2-object reach under shifted wallpaper and flipped room lighting from **`0.0%-0.6%` across all 8 baselines to `83.0% ± 18.1%`** (`[96, 63, 100, 59, 97]`, exact `ctrl = 2, ctc = 4 -> world_rank = 6` and `holonomic_pruned = 2` on `5/5` seeds, passive-object $R^2 = \mathbf{0.994}$ vs `0.000-0.113`, flipped-lamp arm $R^2 = \mathbf{0.988}$ vs `0.000-0.201`, **`0.5%` vs `99.0%-100.0%` nuisance**), and ranks **`#1` of all 9 methods** on pretrained Meta `DINOv2-S/14` off-axis random-play closed-loop `PushT` (`16.3%` random contacts) in Shapely T-goal IoU (**`24.6% ± 4.2%`**), resting T-block subspace $R^2$ (**`0.865`**, **`7.2x` `v1.0.1` `0.120`** and **`11.5x` `LeWM` `0.075`**), and lowest shifted-room + flipped-lamp nuisance (**`42.4%`** vs `72.1%-99.4%`).
12. **Multi-horizon hierarchical subgoal planning around dead-end barriers and unified zero-contact auto-mode (`v1.2.0` `HierarchicalGramianPlanner` + `min_contact_event_fraction`, `Theorem 14`):** Short-horizon local controllers (`LQR`, greedy `MPC`, and reactive action chunks) stall inside non-convex dead-end pockets because backing out temporarily increases Euclidean distance to the goal, whereas ambient hierarchical slow-feature planners (`H-JEPA` `arXiv:2610.06805` in $\mathbb{R}^D$) get hijacked whenever uncontrollable clouds or room illumination drift more slowly than the robot ($R^2_{\text{bg}} = 0.998 > R^2_{\text{world}}$, **Theorem 14**). `HierarchicalGramianPlanner` projects representations onto $U_{\text{world}} = U_{\text{ctrl}} \oplus U_{\text{ctc}}$ (assigning exact `0` macro score to $\ker W_H$), constructs a density-core Voronoi transition-witnessed reachability graph with sample-density midpoint verification so edges never tunnel across unvisited barriers, solves all-pairs tropical min-plus Bellman shortest paths in $O(\lceil\log_2 V\rceil)$ GPU matrix squarings with IEEE `inf` disconnected-component safety, and selects Delaunay-consistent (`1.38` stretch bound $> 4/\pi$) lookahead subgoals while optionally masking nuisance goal ego-pose onto $U_{\text{ctc}}$. Simultaneously, `min_contact_event_fraction = 0.015` unifies contact-rich manipulation (`ctc_rank >= 2`) with contact-free flight (`ctc_rank = 0` on `5/5` seeds). Across 5 seeds (`11, 23, 37, 53, 71`) on a `16D` $O(16)$-mixed Dead-End U-Pocket under `25x` `0.998` slow AR(1) drift and flipped quadratic glare (`0` expert demonstrations), `HierarchicalGramianPlanner` lifts U-pocket escape from **`0.00%` (`Greedy Subspace MPC`, `Subspace Flow`, and `Ambient Slow-Feature H-JEPA`) and `0.94% ± 0.76%` (`LeWM-SIGReg + H-Planner`, `14.1%` macro purity) to `75.31% ± 5.36%`** (`[78.1%, 79.7%, 73.4%, 65.6%, 79.7%]`, **`99.82%` true physical state $R^2$ purity**, `0.13` vs `0.43-1.02` terminal error, exact `2+0=2` zero-contact auto-rank on `5/5` seeds).

13. **Multi-camera occlusion belief filtering, object permanence, and real physical `SO-101` robot hardware validation (`v1.3.0` `KalmanWorldBeliefFilter` + `compute_spatial_softmax_precision`, `Theorem 15`, paired with `lerobot_policy_jepa_gramreg v0.3.0`):** Single-frame reactive policies break down whenever the robot's forearm, an obstacle pillar, or a dropped USB camera cable occludes a camera view: unweighted multi-camera concatenation `[feat_top, feat_side]` injects arbitrary out-of-distribution error from the occluded camera (`100.0%` latent nuisance, **Theorem 15.1**), while concatenating multiple views into variance-equalizing regularizers whitens small `2%` inter-camera shading residuals up to unit variance. `KalmanWorldBeliefFilter` anchors `U_world` on the primary canonical camera, filters auxiliary camera views through 2D-keypoint group Contact-Transitive unmixing and projective homography alignment, sets dead or blacked-out camera precisions to exact `0.0` (`compute_spatial_softmax_precision`, **Theorem 15.2**), and fuses active cameras with the 1-step causal `U_world` transition prior (`w_{t|t-1} = P_world(F(w_{t-1|t-1}, a_{t-1}))`) to guarantee posterior variance contraction (**Theorem 15.3**), total-blackout object permanence (**Theorem 15.4**), and clutter-free velocity memory (**Theorem 15.5**). Across 5 seeds (`11, 23, 37, 53, 71`) on real physical `LeRobot` `SO-101` 6-DoF dual-webcam recordings (`lerobot/svla_so101_pickplace`, `50` real episodes, `11,939` AV1 frames, `40` train / `10` episode-disjoint test episodes per seed), `JEPAGramRegPolicy v0.3.0` wins **`#1` on all `5/5` seeds** under Overhead Webcam Hardware Blackout (`40.10% +/- 6.52%` sub-`8.0 deg` precision vs `18.97%` `ACTPolicy`, `9.02%` `DiffusionPolicy`, and `5.81%` `v0.2.0 Concat`; **`6.90x` `v0.2.0`**), ranks **`#1` under Intermittent Dual-Webcam Blackout** (`24.47% +/- 6.33%` vs `23.50%` `DiffusionPolicy`, `15.08%` `ACTPolicy`, and `8.41%` `v0.2.0`), achieves **`#1` lowest blackout nuisance** (`52.63% +/- 27.75%`, `[63.69%, 18.33%, 37.61%, 100.0%, 43.50%]`, vs `94.58%-100.00%`), and auto-discovers `6` actuated motor joints on `4/5` seeds with zero hints. On 5-seed 3D `MuJoCo 4.2.0` 6-DoF dual-camera tabletop manipulation, `v0.3.0` cuts Overhead-Blackout + Full-RoboWild latent nuisance **`36.9x`** (`2.71% +/- 1.25%` vs `100.00%` `v0.2.0`/`ACTPolicy` and `60.86%` `DiffusionPolicy`) and ranks **`#1` on both Full 3D `RoboWild` (`18.33%` vs `12.50%` `ACT`, `8.33%` `v0.2.0`, `2.50%` `Diffusion`) and Overhead Camera Blackout `< 3.6 cm` docking (`23.33%` vs `11.66%` `ACT`, `10.00%` `v0.2.0`, `5.00%` `Diffusion`; mean block distance across all 24 episodes `8.35 cm` vs `6.62 cm` `v0.2.0` and `7.57 cm` `ACT`)**.

14. **Complementary 3D stereo observability and anisotropic directional-precision fusion (`v1.4.0` `infer_complementary_stereo_subspace` + `LocalRetinaContrastNorm` + `KalmanWorldBeliefFilter(anisotropic_precision=True)`, `Theorem 16`, paired with `lerobot_policy_jepa_gramreg v0.4.0`):** Slaving auxiliary cameras strictly to predict Camera 0's 2D subspace (`v1.3.0`) discards vertical elevation and pitch foreshortened along Camera 0's optical axis ($w_z^2 \ge H_z^2 > 0$, **Theorem 16.1**), whereas naive multi-camera joint whitening (`v0.2.0`) amplifies differential room illumination shifts by $\ge K^2$ (**Theorem 16.2**) and scalar per-camera precision weights bias vertical depth toward zero (**Theorem 16.3**). `infer_complementary_stereo_subspace` forms the orthogonal 3D direct sum $U_{\text{world}} = U_0 \oplus U_{1 \setminus 0}$ on the linear and radial-quadratic complement of Camera 0 by unifying complementary Controllability-Gramian modes ($W_H$, capturing foreshortened vertical effector motion) with ego-holonomy-cleaned Wachter/Marchenko-Pastur Kalman Observability modes ($O_H$, capturing static pre-contact target elevation $B_{\text{tgt}} = 0$) while pruning pose-coupled specular glare; `LocalRetinaContrastNorm` cancels smooth `7x7` room lighting domes; and directional `[C, D]` precisions set $\tau_{0,z} = 0$ on Camera 1's exclusive stereo axes (**Theorem 16.3 & 16.4**). Across 5 seeds (`11, 23, 37, 53, 71`) on real physical `SO-101` 6-DoF dual-webcam hardware (`lerobot/svla_so101_pickplace`), `JEPAGramRegPolicy v0.4.0` eliminates `v0.3.0`'s clean-camera gap (`77.03% +/- 3.72%` Clean sub-`8.0 deg` precision vs `68.08%` `v0.3.0`, `75.75%` `v0.2.0`, and `46.47%` `DiffusionPolicy`), wins **`#1` in `< 8.0 deg` precision across all `5/5` seeds** on every shifted and blackout regime: Room Lighting/Glare/Clutter Shift (**`69.93% +/- 3.95%`**, `1.95x` `DiffusionPolicy` `35.81%`; room-shift nuisance `15.24% +/- 9.14%` vs `DiffusionPolicy` `14.97% +/- 3.04%` and `v0.3.0` `83.24%`), Overhead Webcam Blackout (**`56.48% +/- 3.52%`**, `#1` 5-seed mean MAE `12.50 deg`, strict lowest MAE on `4/5` seeds vs `39.13%` `v0.3.0` and `19.41%` `ACTPolicy`), Side Webcam Blackout (**`57.40% +/- 6.06%`**, `10.54 deg` vs `21.94%` `v0.3.0`), and Simultaneous Dual-Webcam Blackout (**`65.06% +/- 2.93%`**, `9.24 deg` vs `27.23%` `v0.3.0`), and achieves **`#1` lowest 5-seed mean blackout nuisance** (**`20.09% +/- 10.23%`**, strict lowest on `4/5` seeds vs `58.32%` `v0.3.0` and `94.02%-100.00%` baselines). On 5-seed closed-loop 3D `MuJoCo 4.2.0` 6-DoF complementary stereo spatial reach (`Top XY` + `Side YZ`, `< 4.0 cm` 3D docking), `v0.4.0` lifts Clean 3D docking **`4.86x` over `v0.3.0`** (`85.00% +/- 30.00%`, hitting `100.0%` on `4/5` seeds, vs `17.50%` `v0.3.0`), retains **`85.00% +/- 30.00%` on Full 3D `RoboWild`** (`#1` overall, `3.19x` `DiffusionPolicy` `26.67%` and `6.80x` `v0.2.0` `12.50%`), and wins **`#1` on `5/5` seeds** across Overhead Blackout (**`64.17% +/- 26.69%`**, `4.36 cm` `#1` error vs `14.17%` `DiffusionPolicy`, `5.00%` `v0.3.0`, and `0.00%` `v0.2.0`/`ACTPolicy`), Side Blackout (**`70.00% +/- 20.98%`** vs `1.67%-2.50%` across all 4 baselines), Dual Blackout (**`75.00% +/- 27.51%`** vs `1.67%-9.17%`), and lowest Top-Blackout nuisance (**`25.52% +/- 11.22%`** vs `53.75%` `v0.3.0` and `100.00%` baselines).

15. **Multi-task shared-actuator Gramian co-training and zero-shot `Sim-to-Wild` transfer (`v1.5.0` `MultiTaskSharedActuatorGramReg` + `infer_multitask_world_subspace`, `Theorem 17`, paired with `lerobot_policy_jepa_gramreg v0.5.0`):** Multi-task digital-twin world-action models that pair action-blind supply-demand matching (`SADL`, `arXiv:2611.21596`) with search-free flow action heads (`INTACT` / `INTACT-Zero`, `arXiv:2607.26056`) look smooth on matched clean white digital-twin tables (`0` error in **Theorem 17.3(a)**), yet retain simulated white-table colours, wall backdrops, and pose-coupled shaders whenever full-rank covariance is rewarded blindly across all visual channels, while single-task training loses fine wrist/gripper modes below the Marchenko-Pastur Wishart noise edge (**Theorem 17.1**) and naive cross-task pooling dilutes task-specific passive objects by $1 / M$. `MultiTaskSharedActuatorGramReg` centers per-task static fixture offsets to pool all $M \cdot N$ transitions for the shared robot Controllability Gramian $W_{\text{SNR}}^{\text{shared}}$, extracts undiluted per-task passive objects and 3D stereo target heights via a Tracy-Widom $\sqrt{\log M}$-guarded Wachter union $U_{\text{world}} = U_{\text{ctrl}}^{\text{shared}} \oplus \operatorname{orth}(\bigcup_m U_{\text{obj}}^{(m)})$, routes continuous uncut multi-task execution via multiplicative task-intent gating (`policy.set_task_index(m)`, **Theorem 17.2**), and quenches simulated table/wall/glare nullspaces (**Theorem 17.3 & 17.4**). Across 5 seeds (`11, 23, 37, 53, 71`) on **strict zero-shot `MuJoCo 4.2.0 Sim -> Real Physical SO-101` dual-webcam hardware transfer (`0` real training frames, `0` real stem frames, `0` real action stats)** evaluated on `lerobot/svla_so101_pickplace` (with an unseen brown Amazon box in the real side webcam), `JEPAGramRegPolicy v0.5.0` beats co-trained `SADL-JEPA` across every real-hardware regime (`27.67%` vs `17.48%` Clean on `5/5` seeds, `25.23%` vs `23.98%` Room Shift, `25.10%` vs `17.29%` Overhead Blackout on `5/5` seeds) and ranks **`#1` overall across all 5 policies** on Side Webcam Blackout (**`27.38% +/- 6.63%`** vs `24.22%` `Diffusion`, `21.79%` `v0.4 1-Task`, `20.39%` `SADL`, `16.97%` `ACT`), Simultaneous Dual-Webcam Blackout (**`27.48% +/- 1.91%`** vs `26.88%` `v0.4`, `26.01%` `Diffusion`, `19.01%` `ACT`, `18.25%` `SADL`), Real Room-Shift Nuisance (**`60.39%`** vs `63.76%-100.0%`), and Real Blackout Nuisance (**`52.48% +/- 24.58%`**, strict lowest on `4/5` seeds vs `79.23%` `v0.4` and `100.00%` `ACT`/`Diffusion`/`SADL`). On **5-seed 3-camera (`Head + Left Wrist + Right Wrist`) uncut 45-step 3-task continuous `Sim-to-Wild` manipulation** trained strictly on a Clean White Digital-Twin Table (`2,400` transitions), action-blind `SADL-JEPA` collapses `-35.83 pp` on White-to-Dark-Wood Table Swap (`90.83% -> 55.00%`), `-40.83 pp` on Full `Sim-to-Wild` (`90.83% -> 50.00%`, uncut 3-task chain dropping `10x` from `75.00% -> 7.50%`), and `-74.16 pp` under `Head`-Camera Blackout (`16.67%`), whereas unified `1x` `JEPAGramRegPolicy v0.5.0` auto-discovers exact `(3head+7wrist)+7mt_obj=17` rank on `5/5` seeds, retains `63.33% -> 62.50%` (`-0.83 pp`) to win **`#1` overall on White-to-Dark-Wood Table Swap** (`62.50%` vs `55.00%` `SADL`, `50.83%` `v0.4 3x`, `0.00%` `ACT`/`Diffusion`; `#1` `4.10 cm` error), wins **`#1` overall on Full `Sim-to-Wild`** (**`59.17% +/- 6.67%`** vs `55.83%` `v0.4 3x`, `50.00%` `SADL`, `0.00%` `ACT`/`Diffusion`; tied `#1` `4.20 cm` error), and lifts `Head`-Camera Blackout **`1.90x` over `SADL-JEPA`** (**`31.67% +/- 6.77%`** vs `16.67%`, winning/tying `5/5` seeds vs `SADL`, matching `3x` separate `v0.4` models `33.33%` with one `1x` checkpoint).

16. **Live-target clean-latent subspace flow, zero-privilege `ORAG + PRAG` dual-residual action grounding, and zero-gradient tropical Voronoi edge surgery (`v1.6.0` `GramianSubspaceFlowPredictor(live_target_gradients=True)` + `unlabeled_flow_matching_loss` + `DualResidualActionGrounder` + `HierarchicalGramianPlanner.sever_edge_on_surprise`, `Theorem 18`, paired with `lerobot_policy_jepa_gramreg v0.6.0`):** Standard conditional flow world models freeze or detach future latent targets (`sg(z_{t+1})`) and discard unlabelled video frames, while ambient `SIGReg` clean-latent flow (`JASPER`, Karnatak et al. 2026, `https://sentience.run/jasper.pdf`) preserves table/glare clutter across all $D$ dimensions and static reachability planners stall whenever an obstacle or doorway slams shut after training. In `v1.6.0`, `GramianSubspaceFlowPredictor(live_target_gradients=True)` applies `(1 - \tau)^2`-equivalent clean-endpoint flow matching with late-bridge weight $0.25 + 2\tau^2$ inside online-inferred $U_{\text{ctrl}}$ while stopping gradients strictly inside the noised bridge input $x_\tau = (1 - \tau)\epsilon + \tau\,\operatorname{sg}(\Delta_{\text{norm}})$ (**Theorem 18.1**) and co-trains on action-free video clips via a dedicated `cond = -1.0` conditioning channel (`unlabeled_flow_matching_loss(..., update_rms=False)`, avoiding `a = 0` hold-still aliasing and `delta_rms` drift); `DualResidualActionGrounder` pairs observed-residual (`ORAG`) and predicted-residual (`PRAG`, `Res-JEPA`, Cai et al. 2026, `arXiv:2612.30832`) inverse-dynamics grounding inside $U_{\text{world}}$ without target-frame privilege or reward/value critics (**Theorem 18.2**); and `HierarchicalGramianPlanner.sever_edge_on_surprise` projects transition surprise onto $U_{\text{plan}}$ ($U_{\text{world}}$ or $U_{\text{ctc}}$), severs newly blocked Voronoi edges (`Sphere-WM`, Muskus 2026, `doi:10.5281/zenodo.25522652`), and recomputes GPU tropical min-plus shortest paths in $O(\lceil\log_2 V\rceil)$ squarings with **`0` gradient updates** (**Theorem 18.3**). Across 5 seeds (`11, 23, 37, 53, 71`) on semi-supervised curved-camera manipulation (`8.2%` [`128`] Southern-half action labels + `91.8%` [`1,440`] full-table unlabelled video, online `ProcrustesSubspaceAnchor` with `update_subspace=True`, where all three non-ambient `+Video` methods pair `unlabeled_flow_matching_loss` with unlabelled-video nullspace quenching and `U_world` covariance whitening), unlabelled video co-training lifts Clean Digital-Twin reach from `78.89% +/- 18.14%` (`v1.5` Detached Labels-Only), `87.22% +/- 7.16%` (`SIGReg + Live Flow`), and `20.56% +/- 6.94%` (`Ambient Stop-Grad`) to **`97.78% +/- 2.08%` (`v1.5 + Video` Detached)**, **`97.78% +/- 4.44%` (`v1.6` Live + Video)**, and **`98.89% +/- 1.36%` (`v1.6` Live + Video + `PRAG`, `#1` Clean SR, `13.3x` tighter SD than `v1.5` Labels-Only)**; relative to `v1.5 + Video` Detached (`Sim-to-Wild` `38.33%`, Action $R^2 = 0.911$), `live_target_gradients=True` (`v1.6` Live + Video) lifts zero-shot `Sim-to-Wild` reach by `+9.45 pp` to **`47.78% +/- 18.87%`** (`10.7x` `SIGReg + Live Flow`'s `4.45% +/- 3.77%`) and Action $R^2$ to `0.962 +/- 0.010`, while adding `PRAG` (including `0.12` MPC action-consistency scoring) lifts `2D`-subspace Predicted-Residual Action $R^2$ on **`5/5` seeds** over `Live-Only` and `v1.5 + Video` to **`0.975 +/- 0.007`** (matching 16D `SIGReg + Live Flow`'s `#1` `0.976 +/- 0.010` while cutting table nuisance **`1.80x` below `SIGReg`** [`54.15%` vs `97.40%`] and lifting `Sim-to-Wild` SR **`8.37x`** [`37.22%` vs `4.45%`]; `v1.5` Labels-Only retains the highest zero-shot `Sim-to-Wild` mean `55.55% +/- 26.24%` and lowest table nuisance `41.55% +/- 14.68%` because `0` clean-table unlabelled videos adapt nonlinear `SiLU` hidden biases). On post-training Slammed-Doorway adaptation (`0` demonstrations, `10x`-variance mid-episode room-lighting flashes, full-buffer `window_size=2800` `infer_controllable_subspace`, symmetric zero-oracle `max(8 * q80_err, 0.35 * median_step_sq)` calibration), `GramReg v1.6` Tropical Edge Surgery reaches **`98.33% +/- 3.33%`** (`100.0%` on `4/5` seeds, **`0` gradient steps**, **`8.23 +/- 0.33 ms`** per collision) with **`6.25% +/- 6.55%`** flash false-positive rate (`0.0%` on `2/5` seeds, **`5.20x` lower than `Ambient 16D Edge Surgery`'s `32.50% +/- 5.80%` across `5/5` seeds**) vs **`0.00%` `Static H-JEPA v1.2`**, **`0.00%` `Greedy Subspace MPC`**, **`0.00%` `Online 10-Step Adam Finetuning`** (`69.5` grad steps/ep, `11.47 ms`, `6.25%` flash trigger rate), and **`6.67% +/- 4.25%` `Ambient 16D Edge Surgery`**. Additionally, in [`WayneJin0918/LatentLab` PR #3](https://github.com/WayneJin0918/LatentLab/pull/3), `controllability_kalman_gramreg_loss` (`gramreg_kalman`) ranks **`#1` of 8 pure-SSL Anti-Collapse Zoo methods at `100.0% +/- 0.0%` Animated-Distractor & Clean CEM success** (ahead of `HA-CALI` `90.3% +/- 13.8%` [which leads `idm_r2` `94.1%` vs `90.1%` and `erank` `4.96` vs `3.39`], `DISReg` `55.6%`, `Unregularized` `34.7%`, `EMA I-JEPA` `34.7%`, `SIGReg` `22.2%`, `SADL` `20.8%`, and `VICReg` `0.0%`), and `GramReg-WAM (+PRAG-Steer MPC)` ranks **`#1` of 12 models on the 10-task x 3-seed (`42, 123, 2026`) 3D MuJoCo `LatentBench-Robo v2.0` suite in Clean SR (`47.9%` vs `45.2%` `LeWAM + Noise-Steer` and `43.9%` `Flow-Diffusion`), OOD SR (`39.6%` vs `37.9%`), and Simple-tier SR (`67.8%` vs `67.2%` `DINO-WM`)** (`30/30` healthy `CollapseGuard`, while `Flow-Diffusion` [`36.7%`, `2.92 ms`, `60.9` speed-weighted `overall`] and `LeWAM + Noise-Steer` [`34.4%`, `6.32 ms`, `61.0` `overall`] lead Hard-tier SR and speed-weighted `overall` vs `31.7%`, `27.84 ms/step`, and `59.0` `overall`).

17. **1-step Markovian `PRAG`-Reflow distillation, contact-guarded selective nullspace quenching, and zero-privilege `OGBench` / `LIBERO-Core 3D` / `LatentBench-Robo v2.0` validation (`v1.7.0` `PRAGReflowActionDistiller` + `selective_contact_nullspace_mask`, `Theorem 19`, paired with `lerobot_policy_jepa_gramreg v0.7.0`):** Multi-branch Heun ODE steering (`K x N` steps) resolves symmetric obstacle splits `(+a*, -a*)` at `4x-6x` step latency cost (`27.84 ms` in `v1.6.0` `LatentLab`), naive 1-step L2 distillation collapses symmetric modes to `0`, heavy autoregressive `prev_chunk` conditioning (`gamma > 0`) causes causal confusion on `SE(3)` perturbations and latch phase switches (**Theorem 19.1**), and naive linear-residual nullspace pruning falsely quenches bilinear contact/latch dynamics $\Delta z_c \propto s_{\text{ctrl}} \otimes a_t$ whose marginal linear `(s, a)` correlation vanishes across symmetric contact configurations (**Theorem 19.2**). In `v1.7.0`, `selective_contact_nullspace_mask` tests candidate `U_world^perp` axes against `[a_std, center(s_ctrl_std (x) a_std)]` (`N >= 384`) to rescue bilinear contact modes above a Wachter canonical threshold while quenching independent dynamic PiP/TV distractors, and `PRAGReflowActionDistiller` (`enable_prag_reflow_distill=True` in `JEPAGramRegPolicy v0.7.0`) couples branch `0` to persisted deterministic anchor `+e_0`, scores multi-branch flow teachers via `U_world`-projected `PRAG` forward-inverse cycle consistency (`0` sensitivity to ambient `ker W_H` shifts), and switches automatically to `100%` `PRAG`-selected teacher targets on bifurcated states (`cos_sim < -0.20`) for `O(1)` 1-step evaluation (**Theorem 19.3**):
   - **`LatentBench-Robo v2.0` Hard-Tier & Speed Closure ([`WayneJin0918/LatentLab` PR #3](https://github.com/WayneJin0918/LatentLab/pull/3), 10 3D MuJoCo tasks x 3 seeds `42, 123, 2026`):** `GramReg-WAM (1-Step Reflow)` lifts 10-task Clean SR to **`52.7%` (`#1` of 12 models)**, lifts Hard-tier SR from `31.7%` to **`50.0%` (`#1` of 12**, `+13.3 pp` ahead of `Flow-Diffusion` `36.7%` and `+15.6 pp` ahead of `LeWAM + Noise-Steer` `34.4%`, hitting `75.0%` on `panda_pickplace_clutter`, `66.7%` on `panda_se3_perturb`, `50.0%` on `panda_stack_2stage`, `100.0%` on `panda_bifurcate_antonym`, and `72.2%` on `panda_wipe_hazard`), cuts step latency **`3.98x`** from `27.84 ms` to **`7.00 ms`**, and achieves **`65.0` speed-weighted `overall` (`#1` of 12**, with `GramReg-WAM (+PRAG-Steer)` `#2` at `63.9` and **`#1` OOD SR at `46.2%`**, while preserving `#1` `100.0% +/- 0.0%` on the pure-SSL Anti-Collapse Zoo).
   - **Official `OGBench` (`ogbench==1.2.2`, Park et al., ICLR 2025, [`arXiv:2410.20092`](https://arxiv.org/abs/2410.20092), 5 seeds `11, 23, 37, 53, 71`, zero `SAM 3` / RGB-D / target-frame privilege):** On `visual-cube-single-v0` (`2,200` transitions, `135` eval episodes/method), zero-privilege `gramreg_v17_zero_priv` (`inferred_world_rank = 22.6`) wins **`#1` among all 4 zero-privilege methods in Clean RGB SR (`62.22% +/- 15.07%`, matching the 3D-privileged oracle `res_jepa_privileged_oracle` `62.22% +/- 15.07%`** vs `51.11%` `LeWM-SIGReg`, `35.56%` `Res-JEPA 0-Priv`, and `33.33%` `Delta-JEPA ORAG`), **`#1` zero-privilege Animated PiP Distractor SR (`57.78% +/- 19.12%`** vs `44.44%` `LeWM-SIGReg`, `42.22%` `Res-JEPA 0-Priv`, `37.78%` `Delta-JEPA ORAG`; privileged 3D oracle `62.22%`), **`#1` zero-privilege 3D Cube Linear-Probe $R^2$ (`94.50% +/- 2.04%`** vs `86.01%` `Delta-JEPA`, `84.89%` `LeWM-SIGReg`, `83.89%` `Res-JEPA 0-Priv`; privileged oracle `97.63%`), and **`#1` fastest step latency on `5/5` seeds (`2.80 ms` median** vs `4.13-5.10 ms` 6-step ODE baselines), while under additive dark-pixel `Sim-to-Wild` RGB offsets (`t_c * x_c + [+16, -10, -18]`), `LeWM-SIGReg` leads (`33.33% +/- 7.03%` vs `20.00%` `Res-JEPA 0-Priv`, `15.56%` `Res-JEPA +3D Priv`, `13.33%` `Delta-JEPA`, and `8.89% +/- 8.31%` `GramReg v1.7`) because `9x9` local log-chromaticity cancels multiplicative diagonal white-balance `[t_R, t_G, t_B]` identically rather than additive offsets on dark background pixels. On 6-subtask `visual-scene-v0` (`3,000` transitions, lock/unlock/drawer/window/cube), `gramreg_v17_zero_priv` (`inferred_world_rank = 30.4`) achieves **`#1` overall 7D Multi-Object Scene Linear-Probe $R^2$ (`95.67% +/- 0.74%`, beating even the privileged 3D oracle `95.10% +/- 2.01%`**, `92.59%` `Res-JEPA 0-Priv`, `91.89%` `Delta-JEPA`, and `89.75%` `LeWM-SIGReg`) and **`#1` fastest step latency on `5/5` seeds (`2.86 ms` median vs `3.94-5.88 ms`)**, reaching up to `44.44%` PiP Distractor SR on Seed 53 (`11.11% +/- 17.21%` mean, `6.67%` Clean, `0.00%` `Sim-to-Wild`), whereas 4-branch 6-step ODE controllers lead sequential 6-subtask closed-loop execution (`LeWM-SIGReg` `24.44%` Clean, `Delta-JEPA` `15.56%` Wild `#1` / `28.89%` PiP `#1`, `Res-JEPA +3D Priv` `22.22%` Clean / `24.44%` PiP) because single-anchor 1-step Reflow accumulates phase-boundary drift across 6 sequential sub-task transitions.
   - **`LIBERO`-Core 3D `robosuite==1.4.1` (Liu et al., NeurIPS 2023, [`arXiv:2306.03310`](https://arxiv.org/abs/2306.03310), `1,800` dual-camera `84x84` transitions/task, 5 seeds `11, 23, 37, 53, 71`):** Under **`40%` Live Dual-Camera Blackout**, `JEPAGramRegPolicy v0.7.0` (`gramreg_v17_lerobot_v07` in the standalone dual-camera `_LiberoController` harness with shared `70%` `prev_chunk` dropout across `OGBench` and `LIBERO`, unsupervised median static-background subtraction shared across non-DINO stems, and MLP chunk heads on `DINO-WM` / `Sphere-WM`) wins **`#1` across all 3 tasks (`45.00%` 3-task blackout mean vs `11.67%` `Sphere-WM`, `1.67%` `SIGReg+Flow`, and `0.00%` `DINO-WM`)**: **`30.00% +/- 18.71%` vs `0.00% / 0.00% / 0.00%`** on `4-Object PickPlace` (`Milk, Bread, Cereal, Can`), **`55.00% +/- 29.15%`** (`5/5` seeds `#1`/tied vs `35.00%` `Sphere-WM`, `5.00%` `SIGReg+Flow`, `0.00%` `DINO-WM`) on `Causal Latch Door`, and **`50.00% +/- 15.81%` (`5/5` seeds outright) vs `0.00% / 0.00% / 0.00%`** on `2-Stage Cube Stack`. On Clean Dual-Camera and 3-Regime Mean, `v0.7.0` wins **`#1` Clean (`55.00% +/- 18.71%` vs `40.00%` `DINO-WM`, `15.00%` `Sphere-WM`, `10.00%` `SIGReg+Flow`) and `#1` 3-regime average (`35.00%` vs `15.00%` `DINO-WM`)** on `2-Stage Cube Stack`, wins **`#1` from-scratch Clean (`20.00%` vs `15.00%` `SIGReg+Flow` and `0.00%` global-pooled `Sphere-WM` across `5/5` seeds, behind ImageNet-142M-pretrained `DINO-WM` `30.00%`) and `#1` 3-regime average (`16.67%` vs `10.00%` `DINO-WM`)** on `4-Object PickPlace`, and places `#2` in 3-regime average on `Causal Latch Door` (`43.33%` vs `48.33%` `DINO-WM`, which leads Clean `80.00%` and `LIBERO-Plus` `65.00%` vs `60.00%` / `15.00%` `v0.7.0` while collapsing to `0.00%` under blackout; under `LIBERO-Plus` camera extrinsics + MuJoCo `light_diffuse` + multiplicative RGB tint shift, `PickPlace` is `0.00%` across all 4 methods and `Stack` is `5.00%` on `Sphere-WM`/`DINO-WM`/`SIGReg+Flow` vs `0.00%` `v0.7.0`), running at **`3.85 ms` 3-task mean of per-task medians** (`[3.53, 3.59, 4.42] ms`, median `3.59 ms`; `1.41x` faster than 8-step `SIGReg+Flow` `5.43 ms` and `2.46x` faster than `DINO-WM` `9.47 ms`, while global-pooled MLP `Sphere-WM` runs in `1.78 ms` at `0.00%` 4-object `PickPlace` and `0.00%` `Stack` blackout).

18. **Unified Voronoi-subgoal-routed 1-step `PRAG`-Reflow, task-queried multi-camera `DINOv2` precision-gated belief filtering, and affine-invariant retina contrast (`v1.8.0` `HierarchicalPRAGReflowPlanner` + `infer_active_macro_mechanism_subspace` + `DINOv2ControlAdapter.encode_multicam_with_gates` + `PretrainedViTGramRegAdapter(..., task_cond_dim=2)` + `LocalRetinaContrastNorm(affine_invariant=True)`, `Theorem 20`, paired with `lerobot_policy_jepa_gramreg v0.8.0`):** `v1.7.0` exposed two residual closed-loop limits: (a) on 6-chore `OGBench visual-scene-v0` (especially non-monotone Task 2 where start and goal share locked buttons `[0, 0] -> [0, 0]`) and additive dark-pixel `Sim-to-Wild` glare (`t_c * x_c + [+16, -10, -18]`), direct terminal-goal 1-step Reflow scored `6.67%` Clean / `0.00%` Wild (and `8.89%` Wild on `visual-cube-single-v0`, **Theorem 20.1 & 20.3**); and (b) on `LIBERO-Plus` camera-extrinsics (`+-2.5 mm` 3D `cam_pos`), MuJoCo `light_diffuse`, and RGB tint shifts, static Clean pixel-template subtraction dropped `v0.7.0` 3-task mean SR to `5.00%`, whereas mean-pooled `DINO-WM` aliased multi-object `4-Object PickPlace` (`0.00%` `LIBERO-Plus`) and `2-Stage Stack` (`2.50%` `LIBERO-Plus`) and collapsed to `0.00%` under `40%` Dual-Camera Blackout (**Theorem 20.2**). `v1.8.0` / `v0.8.0` unifies all three modules in one zero-privilege architecture:
   - **Official `OGBench` (`ogbench==1.2.2`, 5 seeds `11, 23, 37, 53, 71`, `135` closed-loop 3D episodes/method/env, `0` errors):** `LocalRetinaContrastNorm(affine_invariant=True)` cancels simultaneous multiplicative tint and additive dark-pixel glare offsets via fused multi-scale Weber center-surround Z-scores (leaving dead blackout frames at exact `0.0`), while `infer_active_macro_mechanism_subspace` isolates the `4D` shared cross-episode active mechanism axes (buttons, drawer, window) inside `U_world \ U_proprio` so `HierarchicalGramianPlanner(..., detour_stretch_snap=1.65, subgoal_blend=0.35)` routes 1-step `PRAGReflowActionDistiller` waypoints with smooth orthogonal mechanism gating (`gamma_orth = 1 / (1 + (d_mech / (1.15 * cell_r))^2)`). On `visual-cube-single-v0`, `gramreg_v18_subgoal_reflow` (`inferred_world_rank = 30.4`) wins **`#1` overall across all 6 methods (including the 3D-privileged oracle)** in Clean SR (**`57.78% +/- 10.89%`**, tied with `v1.7` vs `55.56%` `LeWM` and `55.56%` 3D-privileged oracle), **`#1` `Sim-to-Wild` SR across all `5/5` seeds (`62.22% +/- 8.89%`, `5.60x` `v1.7`'s `11.11%` and `2.33x` `#2` `LeWM`'s `26.67%`)**, **`#1` Animated PiP Distractor SR (`62.22% +/- 20.61%`, hitting `100.0%` on Seed 53 vs `60.00%` 3D-privileged oracle and `53.33%` `LeWM`)**, and **`#1` zero-privilege 3D Cube Linear-Probe $R^2$ (`95.73% +/- 0.64%`)** at **`3.24 ms`** median latency. On 6-chore `visual-scene-v0` (`3,600` transitions, `max_st = 345`, `max_eval_steps = 320` shared identically across all 6 methods), `gramreg_v18_subgoal_reflow` (`inferred_world_rank = 31.6`) wins **`#1` among all 5 zero-privilege methods in Clean SR (`22.22% +/- 9.94%`, nonzero on `5/5` seeds, `2.50x` `v1.7`'s `8.89%`**, ahead of `20.00%` `LeWM`, `15.56%` `Res-JEPA 0-Priv`, and `13.33%` `Delta-JEPA`; upper-bound 3D-privileged oracle `28.89%`), wins **`#1` overall across all 6 methods in `Sim-to-Wild` SR (`17.78% +/- 5.44%`, nonzero on `5/5` seeds, beating even the 3D-privileged oracle `11.11%`**, `8.89%` `LeWM`, `2.22%` `Delta-JEPA`, and `0.00%` `Res-JEPA 0-Priv` & `v1.7`), and wins **`#1` zero-privilege 7D Multi-Object Scene $R^2$ (`95.81% +/- 1.19%` vs `96.11%` oracle)** at **`4.34 ms`** median latency (faster than all three 4-branch 6-step ODE baselines `4.41-4.42 ms`, while 6-step `LeWM` leads single-branch `PiP` `26.67%` vs `15.56%` `v1.8`).
   - **`LIBERO`-Core 3D `robosuite==1.4.1` (`1,800` dual-camera `84x84` transitions/task, `8` eps/seed/regime = `120` eps/method/task = `1,800` total closed-loop 3D episodes across 5 seeds `11, 23, 37, 53, 71`, `0` errors):** Plugging task-queried `PretrainedViTGramRegAdapter(..., task_cond_dim=2)` `SpatialSoftmaxPool2d` spotlights on frozen 142M-image `DINOv2-S/14` tokens (shared fairly via a JIT-frozen `float32`/TF32 backbone with `DINO-WM`) plus template-free `42x42` `LocalRetinaContrastNorm(affine_invariant=True)` sub-pixel keypoints directly into directional `KalmanWorldBeliefFilter` + 1-step `PRAGReflowActionDistiller` (`gramreg_v18_dinov2_lerobot_v08`) lifts **`LIBERO-Plus` Camera-Angle + Lighting 3-task mean SR to `43.33%` (`#1` overall, exceeding the `>40%` target: `3.47x` `v0.7.0`'s `12.50%` and `+18.33 pp` ahead of `25.00%` `DINO-WM` and `25.00%` `SIGReg+Flow`)**, winning **`#1` `LIBERO-Plus` on `4-Object PickPlace` (`20.00% +/- 6.12%`, nonzero on `5/5` seeds vs `10.00%` `SIGReg+Flow` and `0.00%` `DINO-WM`, `0.00%` `v0.7.0`, `0.00%` `Sphere-WM`)**, **`#1` `LIBERO-Plus` on `2-Stage Cube Stack` (`50.00% +/- 20.92%`, nonzero on `5/5` seeds, `20.0x` `DINO-WM`'s `2.50%` and `20.0x` `v0.7.0`'s `2.50%`)**, and **`60.00% +/- 12.25%` `LIBERO-Plus` on `Causal Latch Door`** (`+25.00 pp` over `v0.7.0` `35.00%`; `DINO-WM` leads single-object `Door` `LIBERO-Plus` at `72.50%`), while retaining **`41.67%` 3-task mean under `40%` Live Dual-Camera Blackout vs `0.00%` `DINO-WM`** (`25.00%` `#1` on `4-Object PickPlace`, `47.50%` on `Door`, `52.50%` on `Stack`; conv-only `v0.7.0` leads pure blackout mean at `50.00%` and Clean `Stack` at `82.50%` while dropping to `12.50%` on `LIBERO-Plus`), achieving the **`#1` overall 9-cell (`3 Tasks x 3 Regimes`) grand average (`42.22%` vs `38.61%` `v0.7.0`, `24.44%` `DINO-WM`, `18.61%` `SIGReg+Flow`, `13.89%` `Sphere-WM`)** at `15.96 ms` dual-camera step latency (`62.7 Hz`, `[16.06, 16.19, 15.62] ms` vs `5.68 ms` mean-pooled `DINO-WM`).

19. **Complete 3-column benchmark sweep via second-order spatial orientation moments, zero-privilege causal spatial flicker masking, cross-attention chunk decoding, and live-passthrough stereo belief (`v1.9.0` `SpatialSoftmaxPool2d(include_second_moments=True)` + `fit_unsupervised_causal_spatial_mask` + `TrimmedIQRChannelNorm` + `compute_mechanism_guided_subgoal` + `PRAGReflowActionDistiller.predict_bifurcation_gated` / `predict_two_step_midpoint`, `Theorem 21`, paired with `lerobot_policy_jepa_gramreg v0.9.0` `vision_backbone="spotlight_resnet"`, `chunk_head_type="cross_attention"`, `belief_live_passthrough_gate=0.85`, `selective_bilinear_nullspace_quench=True`, `calibrate_auxiliary_surrogate_heads`):** `v1.8.0` / `v0.8.0` left three specific non-`#1` sub-columns across the entire benchmark suite: (1) `OGBench` 6-chore `visual-scene-v0` Animated Corner-TV (`15.56%` vs `26.67%` 6-step `LeWM`), (2) single-object `LIBERO Causal Door` (`57.50%` Clean / `60.00%` `LIBERO-Plus` vs `72.50%` `SPHERE-JEPA` / `72.50%` `DINO-WM`), and (3) Clean Real Physical `SO-101` Studio Recordings (`77.03%` `v0.4.0` vs `88.07%` `ACTPolicy`). `v1.9.0` and `v0.9.0` close all three columns simultaneously across all 5 seeds (`11, 23, 37, 53, 71`) with zero regressions:
   - **Column 1 Closed: Official `OGBench` (`ogbench==1.2.2`, 5 seeds `11..71`, `135` eps/method/env, `0` errors):** `fit_unsupervised_causal_spatial_mask` estimates a degrees-of-freedom-adjusted kinematic $R^2$ spatial mask strictly from the observed noisy training stream (`0` paired clean reference frames, `0` coordinate priors) to stop Winner-Take-All `SpatialSoftmax` TV hijacking (`2.0%-3.3%` PiP drift), paired with `TrimmedIQRChannelNorm` (`[Q25, Q75]` solid-interior white-balance), `LocalRetinaContrastNorm(affine_invariant=True)`, `EMA(0.985)`, and 5-step 4-branch stochastic `PRAG` flow (`gramreg_v19_iqr_stoch_prag`). On 6-chore `visual-scene-v0`, `v1.9.0` wins **`#1` overall across all 7 methods (including the 3D-privileged oracle)** in Animated Corner-TV SR (**`42.22% +/- 12.96%`**, `>= 33.33%` on `5/5` seeds vs `26.67%` `LeWM`, `24.44%` 3D-privileged oracle, and `15.56%` `v1.8.0`), **`#1` overall in Clean RGB SR (`42.22% +/- 14.74%`, beating even the 3D-privileged oracle `28.89%` by `+13.33 pp` and `2.11x` `LeWM` `20.00%`)**, and **`#1` overall in `Sim-to-Wild` glare SR (`46.67% +/- 19.12%`, `4.20x` 3D oracle `11.11%` and `5.25x` `LeWM` `8.89%`)** (`93.76%` 7D $R^2$, `8.67 ms` median latency). On `visual-cube-single-v0`, `v1.9.0` sets new `#1` overall highs across every regime: **`68.89% +/- 8.31%` Clean** (vs `57.78%` `v1.8.0`, `55.56%` 3D oracle & `LeWM`), **`66.67% +/- 12.17%` `Sim-to-Wild`** (vs `62.22%` `v1.8.0`, `26.67%` `LeWM`), and **`71.11% +/- 13.33%` Animated Corner-TV** (vs `62.22%` `v1.8.0`, `60.00%` 3D oracle, `53.33%` `LeWM`; `95.28%` 3D $R^2$, `9.99 ms`).
   - **Column 2 Closed: `LIBERO`-Core 3D (`robosuite==1.4.1`, 5 seeds `11..71`, `120` eps/method/task, `0` errors):** Centered second-order orientation moments `(VarX, VarY, CovXY)` (**Theorem 21.2**) resolve rotary handle latch angles that first-order centroids alias to `(0, 0)`, sub-pixel `+-0.42 px` (`+-2.5 mm`) physical camera jitter stays inside `15 mm` grasp tolerances, and zero-privilege pre-step-0 conditional action k-NN dispersion (`disp > 0.055`, zero task-name branching) routes precision/rotary tasks (`Door` `0.0306`, `Stack` `0.0443`) to `_CrossAttentionActionChunkHead` and multi-slot bimodal tasks (`PickPlace` `0.0698`) to 1-step `PRAGReflowActionDistiller` (`gramreg_v19_dinov2_lerobot_v09`). On `Causal Latch Door`, `v1.9.0` wins **`#1` overall across all 3 regimes**: **`82.50% +/- 10.00%` Clean** (vs `72.50%` `SPHERE-JEPA`, `70.00%` `DINO-WM`, `57.50%` `v1.8.0`), **`80.00% +/- 15.00%` `LIBERO-Plus`** (vs `72.50%` `DINO-WM`, `60.00%` `v1.8.0`), and **`77.50% +/- 12.25%` `40%` Blackout** (vs `0.00%` `DINO-WM`, `60.00%` `v1.7.0`), while advancing `4-Object PickPlace` to **`30.00%` `#1` Clean / `20.00%` `#1` `LIBERO-Plus` / `40.00%` `#1` Blackout** and `2-Stage Stack` to **`52.50%` Clean (`+12.50 pp` over `v1.8.0`) / `50.00%` `#1` `LIBERO-Plus` / `52.50%` Blackout**, lifting the 3-task suite averages to **`#1` in every regime: `55.00%` Clean (vs `48.33%` `DINO-WM`), `50.00%` `LIBERO-Plus` (`2.00x` `DINO-WM` `25.00%`), `56.67%` `40%` Blackout (vs `0.00%` `DINO-WM`), and `53.89%` 9-cell grand average** (`21.60 ms` 3-task mean of per-task medians).
   - **Column 3 Closed: Real Physical `SO-101` 6-DoF Dual-Webcam Hardware (`lerobot/svla_so101_pickplace`, `11,939` frames, `40` train / `10` held-out test eps/seed across 5 seeds `11..71`, `28,880` evaluated chunks, `0` errors, `0.0` `safetensors` reload diff):** `_SpotlightResNetTokenBackbone` (`64->32->16->8->4` `LocalRetinaContrastNorm` + `CoordConv` + `GroupNorm` pyramid) + `_CrossAttentionActionChunkHead` (45-step LR warmup at `7.5e-4` + `EMA 0.985` + post-EMA `lock_world_subspace`) + `belief_live_passthrough_gate=0.85` (**Theorem 21.3**) + closed-form `float64` anisotropic SPD ridge `calibrate_auxiliary_surrogate_heads` (`0.00e+00` live-camera drift) lifts Clean Real Studio `< 8.0 deg` precision to **`98.30% +/- 0.71%` (`2.73 deg` MAE, winning `5/5` seeds: `[97.16%, 98.07%, 98.56%, 99.34%, 98.38%]`)** vs `87.11% +/- 2.45%` (`4.54 deg` MAE; `88.07%` `v0.4` cached `ACT`) official `ACTPolicy`, `77.03%` `v0.4.0`, and `46.47%` `DiffusionPolicy`, while sweeping **`#1` on `5/5` seeds across every shifted, blackout, and nuisance column**: **`97.65% +/- 0.77%` (`3.09 deg`) Room Lighting/Glare/Clutter Shift** (vs `24.92%` `ACT`), **`92.87% +/- 1.86%` (`3.75 deg`) Overhead Blackout** (vs `15.93%` `ACT`), **`73.43% +/- 3.61%` (`6.81 deg`) Side Blackout** (vs `9.91%` `ACT`), **`95.28% +/- 2.14%` (`3.47 deg`) Intermittent Dual Blackout** (vs `16.29%` `ACT`), **`3.04%` Room-Shift Nuisance** (vs `14.97%` `Diffusion`, `66.50%` `ACT`), and **`4.01%` Blackout Nuisance** (vs `20.09%` `v0.4.0`, `100.00%` `ACT`): **`91.51%` 5-regime grand average vs `30.83%` `ACTPolicy`** at `23.72 ms` median interleaved latency (`42.2 Hz` vs `13.50 ms` `ACTPolicy`).

<p align="center">
  <img src="docs/assets/card25_v19_complete_column_sweep.png" alt="v1.9.0 and LeRobot v0.9.0 5-seed RTX 3090 Complete 3-Column Benchmark Sweep (Lean Theorem 21): #1 OGBench 6-chore visual-scene-v0 Clean (42.22%), Sim-to-Wild (46.67%), and Animated Corner-TV (42.22% vs 26.67% LeWM & 24.44% 3D Oracle); #1 LIBERO Causal Door Clean (82.50%), LIBERO-Plus (80.00%), and 40% Blackout (77.50%); #1 LIBERO-Core 3D 3-task suite means (55.00% Clean, 50.00% LIBERO-Plus, 56.67% Blackout); and #1 Real Physical SO-101 6-DoF Dual-Webcam Clean Studio (98.30% vs 87.11% ACTPolicy) and 5-regime grand average (91.51% vs 30.83% ACTPolicy)" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card25b_v19_real_so101_complete_sweep.png" alt="LeRobot v0.9.0 5-seed RTX 3090 Real Physical SO-101 6-DoF Dual-Webcam Complete Sweep on lerobot/svla_so101_pickplace: 98.30% Clean Studio (2.73 deg MAE), 97.65% Room Shift, 92.87% Overhead Blackout, 73.43% Side Blackout, 95.28% Intermittent Dual Blackout, 3.04% Room-Shift Nuisance, and 4.01% Blackout Nuisance" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card24_v18_unified_ogbench_and_libero.png" alt="v1.8.0 and LeRobot v0.8.0 5-seed RTX 3090 Unified Voronoi-Subgoal 1-Step PRAG-Reflow OGBench and Task-Queried DINOv2-Belief LIBERO-Core 3D benchmark (Lean Theorem 20): #1 OGBench cube-single Clean (57.78%), Sim-to-Wild (62.22%), PiP (62.22%), and zero-privilege 3D R2 (95.73%) at 3.24 ms; #1 zero-privilege OGBench 6-chore visual-scene-v0 Clean (22.22%, 2.50x v1.7), #1 overall Sim-to-Wild (17.78%), and #1 zero-privilege 7D R2 (95.81%) at 4.34 ms; and #1 LIBERO-Plus 3-task mean (43.33% vs 25.00% DINO-WM and 12.50% v0.7.0), 41.67% vs 0.00% DINO-WM under 40% Camera Blackout, and #1 9-cell grand average (42.22%)" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card23_v17_ogbench_and_libero.png" alt="v1.7.0 and LeRobot v0.7.0 5-seed RTX 3090 Official OGBench (visual-cube-single-v0 and visual-scene-v0) and LIBERO-Core 3D robosuite (4-Object PickPlace, Causal Latch Door, and 2-Stage Cube Stack) benchmark (Lean Theorem 19): #1 zero-privilege Clean (62.22%), PiP Distractor (57.78%), 3D state R2 (94.50% / 95.67%), and step latency (2.80 ms / 2.86 ms) on OGBench, and #1 40% Dual-Camera Blackout across all 3 LIBERO-Core 3D tasks (30.00%, 55.00%, 50.00% vs 0.00% DINO-WM) plus #1 Clean 2-Stage Stack (55.00%) at 3.85 ms dual-camera latency" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card22_v16_live_flow_prag_and_surgery.png" alt="v1.6.0 5-seed RTX 3090 Live-Target Subspace Flow, Zero-Privilege PRAG, and Zero-Gradient Tropical Voronoi Edge Surgery benchmark (Lean Theorem 18): 97.78% / 98.89% semi-supervised Clean reach (0.975 PRAG Action R2, 1.80x lower table nuisance than SIGReg Live Flow) and 98.33% post-training Slammed-Doorway rerouting in 8.23 ms with 0 gradient steps and 6.25% 10x-flash trigger rate (5.20x below Ambient 32.50%) vs 0.0% Static H-JEPA and 0.0% 10-step online Adam" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card20_v15_sim2real_so101.png" alt="v1.5.0 5-seed RTX 3090 strict zero-shot MuJoCo 4.2.0 Sim to Real physical SO-101 hardware benchmark (0 real training frames): JEPAGramReg v0.5.0 beats co-trained SADL-JEPA across every regime and leads #1 overall across Side Blackout (27.4%), Dual Blackout (27.5%), Real Room-Shift Nuisance (60.4%), and Real Blackout Nuisance (52.5%)" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card21_v15_multitask_3cam_sim2wild.png" alt="v1.5.0 5-seed RTX 3090 3-camera Head and Dual Wrist uncut 3-task continuous Sim-to-Wild benchmark: action-blind SADL-JEPA drops from 90.8% Clean White Table to 55.0% Table Swap, 50.0% Full Sim-to-Wild, and 16.7% Head Blackout, whereas unified 1x JEPAGramReg v0.5.0 leads #1 on Table Swap (62.5%) and Full Sim-to-Wild (59.2%) and reaches 31.7% under Head Blackout" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card18_v14_real_so101_stereo.png" alt="v1.4.0 5-seed RTX 3090 real physical LeRobot SO-101 6-DoF complementary 3D stereo benchmark on lerobot/svla_so101_pickplace: JEPAGramReg v0.4.0 reaches 77.0% Clean and wins #1 in <8 deg precision on 5/5 seeds across Room Shift (69.9%), Overhead Blackout (56.5%), Side Blackout (57.4%), and Dual Blackout (65.1%), with #1 mean Blackout Nuisance (20.1%)" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card19_v14_mujoco_3d_stereo.png" alt="v1.4.0 5-seed RTX 3090 3D MuJoCo 4.2.0 6-DoF complementary stereo spatial reach benchmark: JEPAGramReg v0.4.0 lifts Clean 3D docking 4.86x over v0.3.0 (85.0%, 100.0% on 4/5 seeds) and wins #1 across Full 3D RoboWild (85.0%), Overhead Blackout (64.2%, 4.36 cm), Side Blackout (70.0%), and Dual Blackout (75.0%)" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card17_v13_real_so101_hardware.png" alt="v1.3.0 5-seed RTX 3090 real physical LeRobot SO-101 6-DoF dual-webcam hardware benchmark on lerobot/svla_so101_pickplace: JEPAGramReg v0.3.0 wins #1 on 5/5 seeds under overhead webcam blackout (40.1% vs 19.0% ACT, 9.0% Diffusion, 5.8% v0.2), #1 under dual-webcam blackout (24.5%), and #1 lowest blackout nuisance (52.6%)" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card16_v13_mujoco_dualcam_occlusion.png" alt="v1.3.0 5-seed RTX 3090 3D MuJoCo 4.2.0 6-DoF dual-camera occlusion benchmark: JEPAGramReg v0.3.0 cuts overhead-blackout latent nuisance 36.9x (2.7% vs 100.0%) and ranks #1 on Full 3D RoboWild (18.3%) and Overhead Camera Blackout (23.3%)" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card15_v12_hjepa_detour_benchmarks.png" alt="v1.2.0 5-seed RTX 3090 H-GramReg benchmarks: (A) 16D O(16) Dead-End U-Pocket escape reaching 75.3% vs 0.0%-0.9% baselines under 25x 0.998 slow drift, (B) 64x64 visual rigid-barrier puck-detour under Full RoboWild, (C) 99.8% macro subspace physical purity vs 26.2% Ambient SFA and 14.1% SIGReg, and (D) lowest terminal puck error" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card14_v11_contact_transitive_9way.png" alt="v1.1.0 5-seed 9-method RTX 3090 Contact-Transitive Controllability (CTC-JEPA) benchmarks: (A) 16D->8D O(16) 100% reward-free random play reaching 83.0% vs 0.0%-0.6% across 8 baselines with exact 2+4=6 world rank and 2 pruned holonomic shadows, (B) 0.994 passive-object R2 and 0.988 flipped-lamp arm R2, and (C) pretrained DINOv2-S/14 random-play closed-loop PushT ranking #1 in IoU (24.6%), resting T-block R2 (0.865), and lowest nuisance (42.4%)" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card13_v10_kalman_minimal_realization.png" alt="v1.0.0 5-seed RTX 3090 Kalman Minimal-Realization and Closed-Loop DINOv2 LeRobot benchmarks: (A) 16D O(16) 2-stage pre-contact Pick-and-Insert reaching 76.0% vs 0.4% pure W_H and 11.8% SIGReg+IDM with exact 2+4=6 task rank, (B) live 22-step closed-loop DINOv2 PushT rollouts, and (C) 8.9x to 76.5x lower paired-frame background nuisance variance" width="900" />
</p>

<p align="center">
  <img src="docs/assets/card12_v09_lerobot_benchmarks.png" alt="v0.9.0 5-seed RTX 3090 Hugging Face LeRobot benchmarks on real recorded human episodes: (A) lerobot/pusht_image Shifted-BG Latent-MPC Top-1 action retrieval, (B) 14-DoF bimanual ALOHA peg insertion Latent-MPC Top-1 retrieval, and (C) 12.2x to 49.2x lower true paired-frame background nuisance variance share" width="900" />
</p>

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

### 2. Driving around U-shaped cul-de-sacs, and knowing whether your camera or your tires slipped (`DriftTrigger`)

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

- **The 10,000-wallpaper trap:** A December 2026 mathematical impossibility paper (`arXiv:2612.26987`) proved that if a room's wallpaper stays put `99.5%` of the time while a robot arm resets `1%` of the time, standard JEPA objectives (`LeJEPA`, `LeWorldModel`, and `SADL`) score a *lower* prediction error by memorizing the wallpaper and throwing away the robot arm completely! Even if you add an action-prediction head while keeping `SIGReg` (`A²-JEPA`), `SIGReg` still insists on filling `14` out of `16` memory slots with wallpaper, so as soon as you ask the robot to reach a goal photographed in front of *different* wallpaper, those `14` wallpaper slots overwhelm the controller. `SupplyCoupledBalancedGramReg` sees that the motors cannot move the wallpaper ($W_H = 0$) and empties those `14` wallpaper slots down to `<5%` variance.
- **Fixing unlucky training seeds (`5/5` at `100%`):** In `v0.3.0`, three random training seeds hit `97%-100%` on `180-degree` swing-up, while two unlucky seeds collapsed early (`27%` and `8%`) because the deep visual backbone went flat before the final projection layer noticed. `v0.4.0` monitors the backbone directly with a BatchNorm-free volume meter (`bn_free_logdet_capacity`), bringing **every single seed (`5/5`) to `100.0%`**.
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

Suppose a robot approaches a fork in the road or needs to park a T-shaped block into *either* a Left green dock or a Right green dock while a red hazard divider sits directly in the center. Standard deterministic JEPA predictors minimize average squared distance (`L2` loss). When Left (`-1`) and Right (`+1`) are equally valid, the single guess that minimizes squared distance to both is **`0` right in the middle**, so a deterministic JEPA world model averages *"turn left"* and *"turn right"* into *"drive straight into the divider"* (`88.0%` crash rate in our 16D corridor, `15.5%` dead-zone overlap on Dual-Dock `PushT`).

Why not simply run a standard generative diffusion model over the entire embedding vector? Because in a cluttered video scene, `85%-90%` of the embedding dimensions in standard world models carry unpredictable background television static, so full-latent diffusion wastes its capacity hallucinating background noise (`19.1%` IoU). `GramianSubspaceFlowPredictor` locks onto **only** the `2` to `5` motor-controllable coordinates ($U_{\text{ctrl}}$), prevents coordinate sign-flips during training with an orthogonal Procrustes compass (`ProcrustesSubspaceAnchor`), and runs a lightweight `12`-step flow ODE inside $U_{\text{ctrl}}$ (`0.00000` noise added to the background axes), committing cleanly to either the Left dock or the Right dock (`45.1%` mean IoU across 5 seeds, up to `54.3%`).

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

### 8. Counting the robot's controllable degrees of freedom without a cheat sheet (`infer_controllable_subspace`, `v0.8.0`)

Earlier subspace tools asked the engineer to specify in advance how many controllable coordinates exist (`subspace_dim = 2` for a wheeled rover, `5` for a pushed block, or `14` for a two-armed manipulator). On real hardware, the number of controllable visual modes changes depending on how many objects sit in reach.

`v0.8.0` removes that human hint (`subspace_dim = None`). By comparing how strongly each embedding direction responds to motor commands against random-matrix noise (`Marchenko-Pastur` Wishart edge, **Theorem 11**), `infer_controllable_subspace` counts the controllable degrees of freedom automatically from raw transitions: discovering `2` on the `16D` Noisy-TV arena (`92.2%` 5-seed goal reach), `4` on `lerobot/pusht_image` (`2D` pusher + `T-block`), and `15` on bimanual 14-DoF `ALOHA` (`14` arm joints + peg/socket). It also stores exploration memory in raw camera-embedding coordinates (`visited_ambient_ring`) so rotating the internal compass never corrupts where the robot remembers visiting. You can test both live in your browser on the [Hugging Face Space](https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg).

### 9. Plugging directly into real recorded Hugging Face `LeRobot` camera datasets (`LeRobotGramRegWorldModel`, `v0.9.0`)

Real robot datasets on Hugging Face `LeRobot` bring three practical headaches that synthetic benchmarks hide: thousands of episodes are stitched end-to-end inside Parquet files (so naive frame slicing pairs the end of episode `12` with the reset jump of episode `13`), different robots record actions in incompatible units (`[12..510]` pixels in `PushT` versus `[-1.5, 1.5]` joint radians in `ALOHA`), and a 14-joint two-armed robot combines huge `50`-pixel shoulder swings with `1.5`-pixel fingertip pinches during precision peg-in-socket insertion.

`LeRobotGramRegWorldModel` handles all three out of the box: `extract_lerobot_transition_batch` drops cross-episode reset jumps automatically, `LeRobotActionNormalizer` learns and saves native robot units inside the checkpoint, and `min_var_per_ctrl_dim` gives every controllable joint (including delicate wrist and gripper pinches) a full unit-scale signal budget while collapsing `94%` background video clutter down to **`2.0%` nuisance variance** on `lerobot/pusht_image` (`12.2x` cleaner than `Spotlight + SIGReg` and `49.2x` cleaner than `LeWorldModel`).

<p align="center">
  <img src="docs/assets/card12_lerobot_aloha_pusht_spotlight.gif" alt="Real recorded Hugging Face LeRobot human-teleoperated datasets under moving video background clutter with DINOv2 GramReg Spotlight overlays: lerobot/pusht_image (left) and 14-DoF bimanual ALOHA peg-in-socket insertion (right)" width="620" />
</p>

### 10. Seeing the peg on the table before your fingers touch it (`KalmanMinimalGramReg`, `v1.0.0`)

Suppose your robot arm sits six inches above a table holding a resting red peg and a resting blue socket while a television flashes behind the table. Before your fingers actually touch the peg, wiggling your elbow moves your *hand*, not the peg (`B_peg = 0`). A purely motor-driven filter (`W_H` alone) notices that wiggling the motors does not move the peg yet, so it treats the resting peg just like the background television and erases it (`0.4%` pick-and-insert success).

Rudolf Kalman showed in 1960 that a physical system's true minimal state combines what you can **control** (`W_H`: your arm joints) with what is causally **observable** in how a skilled operator steers toward the task (`O_H`: the peg and socket that guide the hand's trajectory and trigger future contact forces). `KalmanMinimalGramReg` (**Theorem 12**) tests the non-motor directions against random-matrix correlation noise (`Wachter / Marchenko-Pastur` edge): the peg and socket light up strongly (`rank = 2 + 4 = 6`, `76.0%` shifted-background pick-and-insert success), while the television stays independent of both your motors and your task (`1.2%` background nuisance) and gets quenched cleanly.

<p align="center">
  <img src="docs/assets/card13_v10_closedloop_pusht.gif" alt="Live 22-step closed-loop DINOv2-S/14 pymunk PushT rollouts in native LeRobot pixel units toward unseen shifted-room goal images: LeWM AvgPool+SIGReg (left) vs v1.0.0 LeRobotGramRegWorldModel with Kalman W+O (right)" width="620" />
</p>

### 11. Learning what on the table is real just by playful bumping, without falling for your own shadow (`ContactTransitiveGramReg`, `v1.1.0`)

`KalmanMinimalGramReg` (`v1.0.1`) assumed a skilled human or policy was already steering purposefully toward the peg on the table. What if a robot is dropped into a brand-new room with **no teacher and no goal**, simply waving its arm around in random playful exploration (`a_t ~ Uniform`) while bumping into wooden blocks on only `5%` to `15%` of steps?

Under undirected random play, **every existing 2026 JEPA regularizer fails on at least one of two traps**:
1. **Passive blocks look stationary `90%` of the time:** Pure inverse-dynamics and controllable-factorization world models (`SMWM` `arXiv:2606.20104`, `CF-JEPA` `arXiv:2610.00727`, and our own `v1.0.1` when `O_H = 0`) conclude that `90%`-resting blocks are uncontrollable background furniture and erase them. Meanwhile, slow-feature and variance-floor objectives (`LeWM`, `SADL`, `Slow SVReg` `arXiv:2611.35007`, `LpWM` `arXiv:2608.22764`) prefer `25x`-brighter room wallpaper because wallpaper is even slower and easier to predict than a block that occasionally gets knocked sideways.
2. **The overhead-lamp shadow trap:** When your arm moves under an overhead lamp (or carries a wrist-mounted camera), your own curved cast shadow on the table moves on **`100%` of motor commands**. Every 1-step inverse-dynamics model thinks your shadow *is* your arm. As soon as someone switches on a lamp on the opposite wall in the test room, the shadow flips to the other side of your hand and the robot drives backwards!

`ContactTransitiveGramReg` (`CTC-JEPA`, **Theorem 13**) solves both traps directly from physics:
- **Shadow immunity ($H$-step Hankel unmixing):** A cast shadow is a memoryless distortion of where your arm already is (`sh_t = psi(s_arm)`). Once you know your arm's true position, the shadow carries zero independent physical momentum of its own, so `infer_contact_transitive_subspace` strips the nonlinear shadow out of $U_{\text{ctrl}}$.
- **Contact-transitive object discovery (Fisher-Wachter contact bursts + causal impulse CCA):** Unlike wallpaper or a flashing Noisy-TV, a real physical block sits quietly during free-space motion and then jumps *specifically in response to the arm's motor impulse* during rare `~5%-17%` collisions. Comparing innovation variance during high-surprise contact events against trimmed free-space motion (`Fisher-Wachter` ratio $F_{\text{CTC}} > \tau_F$) plus canonical motor-impulse correlation rescues every physical block on the table while quenching slow wallpaper, fast Noisy-TVs, bursty TV scene cuts, and your own cast shadow.

<p align="center">
  <img src="docs/assets/card14_v11_random_play_pusht.gif" alt="Live closed-loop off-axis DINOv2-S/14 PushT rollouts after 100% reward-free random play under unseen shifted video and flipped overhead lamp: SMWM Pure 1-Step IDM (left) vs v1.1.0 CTC-JEPA (right)" width="620" />
</p>

### 12. Routing around dead-end U-traps without letting slow clouds hijack the map (`HierarchicalGramianPlanner`, `v1.2.0`)

Even with a clean physical latent space, a greedy local controller still gets stuck inside a U-shaped cul-de-sac or behind a wide barrier wall because backing out of the pocket temporarily moves *farther* from the destination in straight-line distance. Hierarchical JEPA planners (`H-JEPA`) try to escape local traps by picking slow-changing high-level subgoals. However, in the real world, drifting clouds, room sunlight, and persistent background furniture change even more slowly than the robot ($R^2 = 0.998$), tricking an ambient slow-feature hierarchy into mapping the weather instead of the floor plan (`26.2%` physical purity, `0.0%` escape).

`HierarchicalGramianPlanner` (**Theorem 14**) builds its subgoal map strictly inside `U_world` (where uncontrollable slow drift has exact zero score, preserving `99.8%` physical purity). It groups observed physical transitions into Voronoi neighborhoods, checks that edge midpoints lie inside visited free space so no shortcut tunnels through solid walls, and runs fast GPU shortest-path routing (`O(log V)` matrix squarings) to hand the low-level controller one reachable corner waypoint at a time (`75.3%` U-pocket escape across 5 seeds with zero expert demonstrations, vs `0.0%` greedy and `0.0%` ambient slow-feature `H-JEPA`).

### 13. Keeping track of the block when a camera goes blind or your own forearm blocks the view (`KalmanWorldBeliefFilter`, `v1.3.0`)

Watch a person reach behind a coffee mug or watch a basketball roll briefly behind a pillar: even when one eye is blocked (or both eyes lose sight of the ball for half a second), you do not forget that the object exists or jerk your hand toward random noise. Standard two-camera robot policies glue the overhead camera vector and the side camera vector end-to-end (`[cam_top, cam_side]`). If the overhead USB webcam drops out or gets blocked by the robot's shoulder, half of that glued vector suddenly turns into zeros, dragging the predicted motor command tens of degrees off course (`77.4%` down to `5.8%` precision on real `SO-101` hardware). Worse still, forcing equal variance across `[cam_top, cam_side]` magnifies tiny `2%` 3D lighting differences between the two cameras by more than `20x`, so moving the room lamp to the opposite wall scrambles the representation.

`KalmanWorldBeliefFilter` (**Theorem 15**) gives the robot physical object permanence inside `U_world`:
- **Zero-trust dead-camera gating:** `compute_spatial_softmax_precision` checks interior pixel contrast and keypoint focus before trusting any camera. If the overhead camera blacks out, glares out, or drops `NaN` packets, its precision weight drops to exact `0.00` so zero garbage enters the belief state.
- **Canonical world alignment + physics coasting:** Camera 0 defines the clean `U_world` coordinate frame, auxiliary cameras strip out curved reflections and align their clean keypoints onto `U_world`, and `KalmanWorldBeliefFilter` blends live visible cameras with the 1-step forward prediction from the previous moment (`w_{t|t-1} = P_world(F(w_{t-1}, a_{t-1}))`). When one camera fails, the surviving camera plus the physics prediction take over (`2.7%` vs `100.0%` blackout shift in 3D `MuJoCo`, and `40.1%` vs `5.8%-19.0%` precision across `5/5` seeds on real physical `SO-101` dual-webcam footage). When *both* cameras drop out briefly at the same time, the robot coasts smoothly on its `U_world` physics memory until vision returns.

<p align="center">
  <img src="docs/assets/card17_so101_real_hardware_spotlight_occlusion.gif" alt="Real physical LeRobot SO-101 6-DoF dual-webcam hardware (lerobot/svla_so101_pickplace) under overhead webcam blackout: SpatialSoftmax spotlight keypoints and precision gate drop tau_up to 0.00 and track 6-DoF joint targets from the side webcam and U_world belief prior" width="640" />
</p>

<p align="center">
  <img src="docs/assets/card16_mujoco_dualcam_occlusion_comparison.gif" alt="3D MuJoCo 4.2.0 6-DoF dual-camera manipulation under Full RoboWild and overhead camera blackout: Official DiffusionPolicy vs JEPAGramReg v0.2 Concat vs JEPAGramReg v0.3 Belief" width="640" />
</p>

### 14. True 3D stereo depth perception without falling for two-camera glare (`infer_complementary_stereo_subspace`, `v1.4.0`)

In `v1.3.0`, Camera 0 (`overhead`) defined the physical world coordinates, and Camera 1 (`side`) acted strictly as a backup translator predicting what Camera 0 would see. That design survived overhead camera blackouts, yet left one physical blind spot: an overhead camera looking straight down at a desk sees left-right `(X)` and front-back `(Y)` clearly, while squashing vertical height `(Z)` along its line of sight (`17.5%` 3D hovering accuracy when targets sit at four different heights). If instead you glue `[cam_top, cam_side]` together and whiten every feature to unit variance (`v0.2.0`), tiny `2%` shading differences between the two camera angles get blown up over `20x` whenever a room lamp moves (`12.5%` 3D `RoboWild`, `0.0%` overhead blackout).

`jepa-gramreg v1.4.0` (**Theorem 16**) gives multi-camera robots true 3D stereo depth without glare fragility:
- **Local retina contrast adaptation (`LocalRetinaContrastNorm`):** Normalizes smooth `7x7` local brightness and color domes on each camera retina before reading keypoints, while leaving dead or blacked-out camera frames at exact `0.00`.
- **Complementary 3D stereo subspace ($U_{\text{world}} = U_0 \oplus U_{1 \setminus 0}$):** `infer_complementary_stereo_subspace` keeps Camera 0's horizontal coordinates $U_0$, subtracts everything Camera 0 already sees (including curved reflections) from Camera 1, and extracts **only the genuinely new 3D vertical axes** $U_{1 \setminus 0}$ where either the robot's motors move vertically ($W_H$, end-effector height) or a resting 3D target guides future vertical actions ($O_H$, pre-contact target height).
- **Directional per-axis camera trust (`anisotropic_precision=True`):** Instead of giving each camera one blunt scalar score across every coordinate, `KalmanWorldBeliefFilter` assigns a directional `[C, D]` precision table so the overhead camera carries `0.0` weight on vertical height (preventing it from pulling height guesses toward zero) while both cameras fuse on shared horizontal axes and coast smoothly across single-camera or simultaneous dual-camera blackouts.

<p align="center">
  <img src="docs/assets/card18_so101_v04_stereo_occlusion.gif" alt="Real physical LeRobot SO-101 6-DoF dual-webcam hardware (lerobot/svla_so101_pickplace) with v0.4.0 Complementary 3D Stereo under overhead webcam blackout: live side stereo Z and anisotropic precision fusion maintain sharp 6-DoF joint tracking" width="640" />
</p>

<p align="center">
  <img src="docs/assets/card19_mujoco_v04_3d_stereo_blackout.gif" alt="3D MuJoCo 4.2.0 6-DoF complementary stereo spatial reach under Full 3D RoboWild and overhead camera blackout: Official DiffusionPolicy vs v0.3.0 Cam0-Only Belief vs v0.4.0 3D Stereo Belief" width="680" />
</p>

### 15. Training one multi-skill robot brain in a clean simulator and dropping it onto a real cluttered desk (`MultiTaskSharedActuatorGramReg`, `v1.5.0`)

Recent robot demos train one visual world model across several tabletop tasks on a clean white lab tablecloth (`Sim-to-Real` digital twins or `SADL` / `INTACT`-style supply-demand models). That raises two practical questions every hardware builder runs into the moment they move the robot out of the clean studio:

1. **Why do digital-twin models break when the white tablecloth becomes a dark wood desk (`Sim-to-Wild`)?** Action-blind variance regularizers (`SIGReg`, `VCReg`, `SADL`) reward keeping every visual channel full-rank without testing whether the robot's motors or task goals actually interact with that channel. On a clean white training table, the action head quietly leans on the bright table brightness and fixed wall shade as convenient constant offsets (`0` training error). When you place the robot on a dark wood desk or put an Amazon shipping box behind it, those unquenched background channels jump and push motor commands off target (`SADL` drops `-35.8 pp` on a simple white-to-dark-wood table swap and `-40.8 pp` under full lighting/glare shift).
2. **How do you share robot arm physics across 3 different skills without blurring the 3 task objects together?** If you train 3 separate single-task models (`v0.4 3x`), you pay `3x` memory and each few-shot task slice only sees `1/3` of the robot's motor transitions. If you dump all 3 tasks into one pooled observability test without task labels, an object used only in Task 1 looks idle `2/3` of the time, diluting its correlation by $(1/3)^2 = 1/9$ below the noise floor.

`jepa-gramreg v1.5.0` (**Theorem 17**) solves both:
- **Shared-actuator motor pooling + undiluted per-task object union:** `infer_multitask_world_subspace` subtracts each task's static workspace offset to pool `100%` of transitions for the shared robot arm ($W_{\text{SNR}}^{\text{shared}}$), tests object and 3D stereo target observability *inside* each task slice with a $\sqrt{\log M}$ multiple-testing guard, and quenches simulated table colors, posters, and glare in the shared nullspace.
- **Instant mid-episode task switching (`policy.set_task_index(m)`):** A lightweight multiplicative task-intent gate routes the active task object (`Task 0 -> Task 1 -> Task 2`) inside one unified checkpoint without resetting 3-camera `U_world` object permanence when the overhead `Head` camera blacks out.

<p align="center">
  <img src="docs/assets/lerobot_v15_sim2real_so101.gif" alt="Zero-shot MuJoCo 4.2.0 digital twin to real physical LeRobot SO-101 dual-webcam hardware (0 real training frames, v0.5.0 multi-task co-trained) surviving real overhead USB webcam blackout alongside an unseen brown Amazon box" width="680" />
</p>

<p align="center">
  <img src="docs/assets/lerobot_v15_multitask_3cam_sim2wild.gif" alt="Uncut 45-step 3-task continuous take across 3 cameras (Head + Left Wrist + Right Wrist) under Sim-to-Wild dark table and flipped room lighting: Official DiffusionPolicy vs action-blind SADL-JEPA vs unified JEPAGramReg v0.5.0" width="720" />
</p>

## Formal vs. empirical scope

To keep machine-checked algebra separate from non-convex deep-learning experiments, the table below lists what the Lean 4.36.0 kernel proves (`21` theorems, `0 sorry`, `0 native_decide`, `0` custom axioms, `-DwarningAsError=true`; full index in [`lean/declarations.tsv`](lean/declarations.tsv)) versus what PyTorch benchmarks measure.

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
| **Theorem 11 (`v0.8`):** Across any SNR-studentized spectrum where controllable modes exceed the Marchenko-Pastur Wishart upper edge and null modes lie at or below it ($\lambda_{\text{ctrl}} > \tau_{\text{MP}} \ge \lambda_{\text{null}}$), threshold classification recovers exact controllable rank with zero false positives and zero false negatives; moreover, storing visitation memory in raw ambient coordinates and re-projecting on basis updates preserves exact isometric distances under orthogonal basis rotations ($U^\top U = I$), whereas stale subspace coordinates incur cross-term drift. | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`) | Discrete SNR spectral separation across $\tau_{\text{MP}}$ and $2\times 2$ integer orthogonal basis rotation identity. | [`lean/AutoRankStatement.lean`](lean/AutoRankStatement.lean), [`lean/AutoRankProof.lean`](lean/AutoRankProof.lean) |
| **Theorem 12 (`v1.0`):** Prior to gripper contact, any passive task manipuland with zero immediate motor derivative ($w_{\text{obj}} \le \tau_w$) and positive causal policy/contact observability ($o_{\text{obj}} > \tau_o$) is discarded by pure controllability masking (incurring strictly positive pre-contact grasping regret $c_{\text{obj}}^2 v_{\text{obj}} > 0$), whereas Kalman minimal-realization duality ($(w > \tau_w) \lor (o > \tau_o)$) retains actuated joints, rescues pre-contact task objects ($0$ grasping regret), rejects true $\ker W_H \cap \ker O_H$ clutter, and strictly lowers shifted-background planning noise vs. isotropic `SIGReg`. | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`) | Discrete Kalman controllability-observability predicate duality and $k_{\text{null}}$-channel planning-noise inequality. | [`lean/KalmanStatement.lean`](lean/KalmanStatement.lean), [`lean/KalmanProof.lean`](lean/KalmanProof.lean) |
| **Theorem 13 (`v1.1`):** Under undirected reward-free random play ($o_{\text{obj}} \le \tau_o$), passive physical objects ($w_{\text{obj}} \le \tau_w$, Fisher contact-to-free innovation ratio $f_{\text{obj}} > \tau_f$, causal impulse alignment $p_{\text{obj}} > \tau_p$) are discarded by both pure 1-step IDM/controllability (`SMWM`, `CF-JEPA`) and pre-contact Kalman (`v1.0.1`), while memoryless action-correlated holonomic ego-shadows ($w_{\text{sh}} > \tau_w$, independent Hankel memory $h_{\text{sh}} \le \tau_h$) inject positive flipped-lighting regret $c_{\text{sh}}^2 \delta_{\text{light}} > 0$ into naive IDM; Contact-Transitive Controllability (`CTC-JEPA`) retains actuated joints ($h_{\text{ego}} > \tau_h$), prunes holonomic shadows, rescues sparse-contact passive objects, rejects bursty Noisy-TVs ($p_{\text{tv}} \le \tau_p$) and slow wallpaper ($f_{\text{wall}} \le \tau_f$), and strictly generalizes `v1.0` Theorem 12. | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`) | Discrete contact-transitive & holonomic-memory predicate calculus, 4-failure separation, and planning-noise dominance over `SIGReg` and naive IDM. | [`lean/ContactTransitiveStatement.lean`](lean/ContactTransitiveStatement.lean), [`lean/ContactTransitiveProof.lean`](lean/ContactTransitiveProof.lean) |
| **Theorem 14 (`v1.2`):** Whenever uncontrollable background drift in $\ker W_H$ exceeds the slow-feature macro threshold while physical world modes lie above $\tau_{\text{slow}}$ at lower persistence ($p_{\text{bg}} > p_{\text{world}} > \tau_{\text{slow}}$), ambient slow-feature `H-JEPA` selects the background mode whereas $U_{\text{world}}$-projected macro selection assigns `0` to $\ker W_H$ and uniquely selects the physical mode (`MacroThresholdSelects`); across any barrier cut separating `InPocket` from `GoalSide` where no observed transition crosses the cut (`NoTransitionCrossesBarrier`), no Voronoi-witnessed edge tunnels across the barrier (`VoronoiEdgeWitnessed`); at a dead-end wall where the detour action increases 1-step Euclidean goal distance, greedy Euclidean control stalls at positive distance while two-hop geodesic cost-to-go strictly descends to `0`; and $U_{\text{ctc}}$ goal projection eliminates mismatched goal ego-pose regret $c_{\text{ego}}^2 (\Delta_{\text{ego}})^2 > 0$. | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`) | Discrete slow-threshold predicate selection, 2-region Voronoi barrier-cut non-tunneling, 2-hop geodesic cost-to-go descent, and $U_{\text{ctc}}$ goal-ego masking (does not prove continuous Voronoi convergence under arbitrary encoder noise). | [`lean/HierarchicalStatement.lean`](lean/HierarchicalStatement.lean), [`lean/HierarchicalProof.lean`](lean/HierarchicalProof.lean) |
| **Theorem 15 (`v1.3`):** Under discrete multi-camera partial observability with dynamics prior precision $\tau_{\text{dyn}} > 0$ and auxiliary camera precision $\tau_2 > 0$: (1) when camera 1 suffers corruption $y_1 = w + \xi_1$ with $|\xi_1| \ge M > 0$ while camera 2 is unoccluded ($y_2 = w$), unweighted two-camera sum residual $((y_1 + y_2) - 2w)^2 \ge M^2 > 0$; (2) setting $\tau_1 = 0$ on an occluded camera makes `PrecisionBeliefNumerator` identically invariant to arbitrary $\xi_1$; (3) with $\tau_1 = 0$, unoccluded auxiliary camera $y_2 = w$, and nonzero dynamics error $w_{\text{prior}} = w + \varepsilon_{\text{dyn}}$ ($\varepsilon_{\text{dyn}} \neq 0$), total precision strictly dominates both $\tau_{\text{dyn}}$ and $\tau_2$ ($\tau_{\text{dyn}} < \tau_{\text{tot}}, \tau_2 < \tau_{\text{tot}}$) and cross-multiplied squared posterior error is strictly smaller than open-loop prior error $(\tau_{\text{tot}} \varepsilon_{\text{dyn}})^2$; (4) under simultaneous dual-camera blackout ($\tau_1 = \tau_2 = 0$) with $\varepsilon_{\text{dyn}}^2 < \xi_1^2$, `BeliefScaledResidual` reduces identically to $\tau_{\text{dyn}} \varepsilon_{\text{dyn}}$ with strictly smaller scaled squared error than $(\tau_{\text{dyn}} \xi_1)^2$ (object permanence); and (5) when background clutter changes ($b_t \neq b_{\text{prev}}$), exact `U_world`-projected velocity error is $0$ whereas ambient velocity error incurs $(b_t - b_{\text{prev}})^2 > 0$. | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`/`Nat`) | Exact integer cross-multiplied posterior algebra with noiseless auxiliary view $y_2 = w$ in (1)/(3), hypothesis $\varepsilon_{\text{dyn}}^2 < \xi_1^2$ in (4), and scalar background channel in (5) (does not prove nonlinear CNN calibration). | [`lean/OcclusionBeliefStatement.lean`](lean/OcclusionBeliefStatement.lean), [`lean/OcclusionBeliefProof.lean`](lean/OcclusionBeliefProof.lean) |
| **Theorem 16 (`v1.4`):** Across shared horizontal coordinate $w_s$, Camera-0 exclusive coordinate $w_x$, and Camera-0 foreshortened vertical coordinate $w_z$ ($|w_z| \ge H_z > 0$): (1) Camera-0 slaving (`Camera0SlavedStereoSqError ws wx wz`) incurs squared 3D depth error $\ge H_z^2 > 0$; (2) along shared $w_s$ with training shading discrepancy $\varepsilon > 0$, differential test glare $|L_{\text{shift}}| \ge K \varepsilon$ ($K > 0$) amplifies squared `CrossViewAntisymMode` energy by $\ge K^2$, whereas `ControlledStereoInnovationSq b_z u > UncontrolledStaticLightingInnovationSq L_shift` ($(L_{\text{shift}} - L_{\text{shift}})^2 = 0$) whenever $b_z \neq 0, u \neq 0$; (3) on foreshortened $y_{0,z} = 0$, isotropic scalar precision $\tau_{0,s} > 0$ induces positive squared `IsotropicAxisScaledResidual > 0` at $w_z \neq 0$, whereas directional anisotropic precision ($\tau_{0,z} = 0, \tau_{1,x} = 0$) achieves `AnisotropicStereo3DSqResidual = 0` across $(w_s, w_x, w_z)$; and (4) under Camera-0 blackout ($g_0 = 0$) with arbitrary corruptions $(\xi_{0,s}, \xi_{0,x}, \xi_{0,z})$, `AnisotropicAxisNumerator` is identically invariant across all 3 subspaces $(w_s, w_z, w_x)$, active Camera 1 ($g_1 > 0, \tau_{1,z} > 0$) contracts $w_z$ error strictly below $(\tau_{\text{tot},z} \varepsilon_z)^2$ ($\varepsilon_z \neq 0$), causal prior $\tau_{\text{dyn}} > 0$ achieves strictly smaller scaled squared error on exclusive $w_x$ than $(\tau_{\text{dyn}} w_x)^2$ whenever $\varepsilon_x^2 < w_x^2$, and dual blackout ($g_0 = g_1 = 0$) yields exact 3D permanence residual $(\tau_{\text{dyn}}\varepsilon_s)^2 + (\tau_{\text{dyn}}\varepsilon_x)^2 + (\tau_{\text{dyn}}\varepsilon_z)^2$. | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`/`Nat`) | Exact integer cross-multiplied 3-axis stereo posterior algebra with noiseless clean observations on active unoccluded axes, static lighting offset in (2b), and $\varepsilon_x^2 < w_x^2$ in (4c) (does not prove non-convex CNN keypoint convergence). | [`lean/StereoBeliefStatement.lean`](lean/StereoBeliefStatement.lean), [`lean/StereoBeliefProof.lean`](lean/StereoBeliefProof.lean) |
| **Theorem 17 (`v1.5`):** Across $M \ge 2$ co-trained tasks sharing robot actuator gain ($b_{\text{fine}} \neq 0, u \neq 0$): (1) when single-task scaled signal `SingleTaskFineJointScaledSignal` satisfies $N (b_{\text{fine}} u)^2 \le C_{\text{wishart}} < M \cdot N (b_{\text{fine}} u)^2$ ($C_{\text{wishart}} \ge 0$), single-task thresholding fails `WishartCaptured` whereas $M$-task `MultiTaskSharedActuatorScaledSignal` strictly satisfies `WishartCaptured`, while zero-gain nullspace modes ($b_{\text{null}} = 0$) have zero pooled signal and fail `WishartCaptured` for all $M$; (2) for any two distinct task goals $g_1 \neq g_2$, every task-unconditioned integer action $\hat{a}$ incurs universal multi-task interference $0 < (g_1 - g_2)^2 \le 2 \cdot \text{TaskBlindTwoTaskSqErr}(\hat{a}, g_1, g_2)$ via the exact integer parallelogram identity, whereas `TaskIntentRoutedAction` achieves exact `0` error at $c_{\text{task}} \in \{0, 1\}$; (3) `DigitalTwinFittedReadout` ($c_{\text{bg}} \neq 0$) has exact `0` error when $s_{\text{real}} = s_{\text{sim}}$ (Clean Digital-Twin Illusion) yet incurs squared `Sim-to-Wild` error $\ge (c_{\text{bg}} \Delta_{\min})^2 > 0$ whenever $|s_{\text{real}} - s_{\text{sim}}| \ge \Delta_{\min} > 0$, whereas projecting coordinates through `WorldSubspaceCoordProject` (`SimToWildWorldProjectedReadout`, zeroing $g_{\text{ctrl}} = 0 \land g_{\text{obs}} = 0$) yields exact `0` discrepancy for all $s_{\text{real}}$ even with $c_{\text{bg}} \neq 0$; and (4) zero-innovation wrist backdrop sweeps ($0 \le \tau_{\text{holo}}$) fail `HolonomyInnovationKeep` and incur `0` error under `HolonomyFilteredWristReadout` (vs $(k_{\text{wrist}}(\alpha_{\text{real}} - \alpha_{\text{sim}})w_{\text{arm}})^2 > 0$ on `UnprunedWristSweepReadout`), while under total `Head`-camera blackout ($g_{\text{head}} = 0$, noiseless wrist views $y_{\text{lw}} = y_{\text{rw}} = w_{\text{ax}}$, and symmetric $g_{\text{lw}}\tau_{\text{lw}} + g_{\text{rw}}\tau_{\text{rw}} > 0$), `ThreeCamBeliefNumerator` is invariant to arbitrary $\xi_{\text{head}}$ and `ThreeCamScaledResidual` contracts strictly below open-loop drift $\varepsilon_{\text{dyn}} \neq 0$. | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`/`Nat`) | Discrete integer scalar algebraic model: scaled signal-to-threshold inequality, parallelogram multi-task error identity, coordinate-wise `WorldSubspaceCoordProject` / `HolonomyFilteredCoord` gating, and noiseless-wrist 3-camera cross-multiplied posterior algebra (does not prove continuous real-matrix Wishart eigenvalue bounds or non-convex AdamW convergence). | [`lean/MultiTaskSim2WildStatement.lean`](lean/MultiTaskSim2WildStatement.lean), [`lean/MultiTaskSim2WildProof.lean`](lean/MultiTaskSim2WildProof.lean) |
| **Theorem 18 (`v1.6`):** Across discrete conditional bridge `DiscreteFlowBridge T tau eps s1` ($x_\tau = (T - \tau)\varepsilon + \tau s_1$): (1a) denominator-cleared `(T - tau)`-weighted velocity residual `ScaledCleanWeightedVelResid` satisfies $(\text{ScaledCleanWeightedVelResid})^2 = (T(\hat{s}_1 - s_1))^2$ for all $T, \tau, \varepsilon$ (exact bridge-noise cancellation), and under non-zero background jump $\Delta_{\text{bg}} \neq 0$, `SubspaceLiveFlowEndpointErrSq s1 s1 = 0` whereas `0 < AmbientLiveFlowEndpointErrSq s1 s1 delta_bg`; (1b) unanchored live-target loss admits arbitrary constant collapse $c_{\text{col}}$ (`UnanchoredLiveTargetLoss c_col c_col = 0 < (s1_hat - s1)^2` for $\hat{s}_1 \neq s_1$), whereas `GramAnchoredLiveTargetLoss` coupled to 2-sample batch dispersion `TwoPointVarSq s_a s_b` ($(s_a - s_b)^2$) penalizes every constant collapse $s_a = s_b = c_{\text{col}}$ by $\text{var}_{\min} > 0$ while achieving exact `0` when $\text{var}_{\min} \le (s_a - s_b)^2$ and $\hat{s}_1 = s_1$; (2a) for any unrestricted integer gains satisfying $K_{\text{idm}} B_{\text{gain}} = \text{scale} \neq 0$, any bias, distinct actions $a_1 \neq a_2$, and any action-insensitive predicted residual $\Delta s_{\text{uncond}}$, $0 < (\text{scale}(a_1 - a_2))^2 \le 2 \cdot \text{ActionBlindPragTwoActionErr}$; (2b) projecting 2-axis residuals through `SubspaceProj2D true false` makes `DualOragPragProjectedErr` strictly invariant to arbitrary $\ker W_H$ background shifts $(\Delta s_{\text{obs,bg}}, \Delta s_{\text{pred,bg}})$ with exact `0` error at calibrated bias $K_{\text{idm}}\,\text{drift}_0$; and (3) under pure background flash ($w_{\text{innov}} = 0, \tau_{\text{surg}} < \text{bg\_shift}^2$), $U_{\text{world}}$ `ProjectedSurpriseSq true false` equals `0` (`SurpriseSeversEdge = false`, preserving doorway route $c_{\text{door}} < c_{\text{alt1}} + c_{\text{alt2}}$) whereas Ambient `ProjectedSurpriseSq true true` triggers a false-positive edge sever (`SurpriseSeversEdge = true`), while under slammed-door collision ($\tau_{\text{surg}} < w_{\text{block}}^2$), $U_{\text{world}}$ triggers `SurpriseSeversEdge = true` for all $\text{bg\_shift}$ and switches `TwoRouteTropicalShortestCost` from $c_{\text{door}}$ to $c_{\text{alt1}} + c_{\text{alt2}}$. | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`) | Discrete 2-axis / 2-route integer algebraic model: exact `(T - tau)` bridge cancellation, 2-sample dispersion floor, denominator-cleared parallelogram `PRAG` bound, coordinate-wise `SubspaceProj2D` mask, and 2-route min-plus comparison (PyTorch additionally applies late-bridge weight $0.25 + 2\tau^2$ and $O(\lceil\log_2 V\rceil)$ matrix squarings; Lean does not prove finite-sample CNN subspace leakage). | [`lean/LiveFlowPragSurgeryStatement.lean`](lean/LiveFlowPragSurgeryStatement.lean), [`lean/LiveFlowPragSurgeryProof.lean`](lean/LiveFlowPragSurgeryProof.lean) |
| **Theorem 19 (`v1.7`):** (1) Denominator-cleared autoregressive action-history policy `AutoregHistoryPolicyPred` ($0 < \gamma \le \text{scale}$) achieves `0` error on steady-state trajectories ($a_{\text{prev}} = K_{\text{pol}} w_{\text{steady}}$), yet incurs strictly positive regret $(\gamma(a_{\text{prev}} - K_{\text{pol}} w_{\text{switch}}))^2 > 0$ on every `SE(3)` perturbation or latch phase switch ($K_{\text{pol}} w_{\text{switch}} \neq a_{\text{prev}}$), whereas `MarkovWorldPolicyPred` achieves exact `0` error across arbitrary $z_{\text{bg}}$; (2) across the 8-point Hadamard design `Batch8` over $(s_{\text{arm}}, a_{\text{act}}, \text{tv}) \in \{+1, -1\}^3$, a bilinear contact/latch mode `BilinearContactMode8` ($\Delta q = \kappa s_{\text{arm}} a_{\text{act}}, \kappa \neq 0$) has exact `0` global linear $(s_{\text{arm}}, a_{\text{act}})$ correlation (`GlobalLinearScoreSq8 = 0`) and is falsely quenched by `NaiveLinearQuench8 = true`, whereas `ContactGuardedScoreSq8` yields $64\kappa^2 > \tau_{\text{joint}}$ (`SelectiveContactQuench8 = false`) while quenching `IndependentDistractorMode8` (`ContactGuardedScoreSq8 = 0`, `SelectiveContactQuench8 = true`); and (3) across symmetric antipodal flow branches $(+a_{\text{mag}}, -a_{\text{mag}})$ ($a_{\text{mag}} \neq 0$) where `PRAG` cycle cost selects $+a_{\text{mag}}$ ($0 < c_{\text{mismatch}}$), unsteered mean regression incurs `UnsteeredMidpointErrSq` $= a_{\text{mag}}^2 > 0$, whereas 1-step $U_{\text{world}}$-projected `OneStepPragReflowPred` achieves exact `0` error across all $z_{\text{bg}}$ (vs `AmbientOneStepReflowErrSq` $> 0$ for $K_{\text{bg}} \neq 0, z_{\text{bg}} \neq 0$) in $1 < K_{\text{ode}} N_{\text{cand}}$ evaluations. | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`) | Discrete integer & 8-point Hadamard algebraic model: convex autoregressive blend regret, exact Hadamard orthogonality of $s \cdot a$ vs $(s, a, \text{tv})$, and 2-branch `PRAG` tie-broken distillation (Lean does not prove continuous real-matrix Wachter thresholds or non-convex MLP distillation error). | [`lean/ReflowCausalQuenchStatement.lean`](lean/ReflowCausalQuenchStatement.lean), [`lean/ReflowCausalQuenchProof.lean`](lean/ReflowCausalQuenchProof.lean) |
| **Theorem 20 (`v1.8`):** (1) Under non-monotone causal-latch dynamics `StepLatchDrawer` (mechanism $q$ moves only when $b \neq 0$, with start $(0, 0)$ and relocked goal $(0, q_{\text{target}}), q_{\text{target}} \neq 0$), no single-step transition bypasses the lock (`DirectLockBypassPossible = false`) and direct terminal-goal 1-step rollout `RolloutDirectTerminal3` sees $b_{\text{goal}} - b_0 = 0$, commands `0` unlock action, and remains trapped at $(0, 0)$ with positive error $q_{\text{target}}^2 > 0$, whereas 3-stage Voronoi-subgoal-routed 1-step rollout `RolloutVoronoiReflow3` (`SelectVoronoiSubgoal20` + `WaypointOneStepReflowAct` with $b_{\text{open}} \neq 0$: $(0, 0) \to (b_{\text{open}}, 0) \to (b_{\text{open}}, q_{\text{target}}) \to (0, q_{\text{target}})$ inside $U_{\text{world}}$) reaches $(0, q_{\text{target}})$ with exact `0` error across arbitrary $\ker W_H$ clutter in $1 < K_{\text{ode}} N_{\text{cand}}$ evaluations/step; (2) across swapped two-object token slots $[t_{\text{bread}}, t_{\text{can}}]$ vs $[t_{\text{can}}, t_{\text{bread}}]$ ($L_{\text{slot}} \neq 0$), global patch-sum/mean pooling (`GlobalPatchSumPool2`) outputs identical sums so every single-output readout $a_{\text{global}}$ incurs universal permutation aliasing regret $2 L_{\text{slot}}^2 \le \text{TwoSceneObjectRegretSq}(a_{\text{global}}, a_{\text{global}}, L_{\text{slot}})$ and unweighted two-camera blackout `UnweightedDualCamErrSq` ($w_{\text{av}} \neq 0, z_{\text{dead,av}} \neq w_{\text{true}}$) incurs $(w_{\text{av}}(z_{\text{dead,av}} - w_{\text{true}}))^2 > 0$, whereas `SpotlightKeypointCoord2` separates swapped slots with `0` regret and `PrecisionGatedBeliefResidSq` ($w_{\text{prior}} = w_{\text{true}}, z_{\text{wr}} = w_{\text{true}}, \tau_{\text{prior}} > 0, \tau_{\text{wr}} > 0$) achieves exact `0` residual under both single-camera ($g_{\text{av}} = 0, g_{\text{wr}} = 1$) and dual-camera ($g_{\text{av}} = 0, g_{\text{wr}} = 0$) blackouts; and (3) under channel-wise affine shift `AffinePixelShift` ($x' = a_{\text{gain}} x + b_{\text{off}}, a_{\text{gain}} > 0, b_{\text{off}} \neq 0$), static Clean template subtraction `StaticTemplateBgErrSq` at $a_{\text{gain}} = 1$ incurs $b_{\text{off}}^2 > 0$, whereas `LocalCenterSurround2` cancels $b_{\text{off}}$ identically ($a_{\text{gain}} \cdot \text{LocalCenterSurround2}(x_{\text{fg}}, x_{\text{bg}})$), outputs exact `0` on shifted uniform backgrounds and dead blackout frames $(x_{\text{dead}}, x_{\text{dead}})$, and preserves non-zero edge contrast whenever $x_{\text{fg}} \neq x_{\text{bg}}$. | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`) | Discrete integer causal-latch transition model, denominator-cleared parallelogram multi-object permutation bound, cross-multiplied precision-gated belief residual at calibrated prior, and 2-pixel affine center-surround offset cancellation (Lean does not prove continuous ViT attention calibration or non-convex distillation convergence). | [`lean/HierarchicalReflowDinoBeliefStatement.lean`](lean/HierarchicalReflowDinoBeliefStatement.lean), [`lean/HierarchicalReflowDinoBeliefProof.lean`](lean/HierarchicalReflowDinoBeliefProof.lean) |
| **Theorem 21 (`v1.9`):** (1) Under distractor-induced latency $T_{\text{cut}} \le t_{\text{lag}}$, open-loop timed router `OpenLoopTimedSubgoal21` snaps prematurely to $s_{\text{goal}} = (0, q_{\text{target}})$ ($q_{\text{target}} \neq 0$) and traps `StepLatchDrawer` at $(0, 0)$ with `LatchDrawerErrSq` $= q_{\text{target}}^2 > 0$, odd-step unverified anchor alternation incurs `OddStepAlternatingErrSq21` $> 0$ ($a_{\text{alt}} \neq a^*$), and single-step linear chord `OneStepLinearChordDoor21` on rotary-latched door `StepRotaryLatchDoor21` ($\theta_{\text{open}} \neq 0, d_{\text{target}} \neq 0$) incurs `DoorOpenErrSq21` $= d_{\text{target}}^2 > 0$, whereas `ClosedLoopMechSubgoal21` + `RolloutVoronoiReflow3`, `BifurcationGatedConsensusAct21` (`BifurcationGatedUnimodalErrSq21` $= 0$), and `TwoStepMidpointDoor21` achieve exact `0` error across arbitrary $z_{\text{tv}}$; (2) across $0^\circ, 90^\circ, +45^\circ, -45^\circ$ symmetric 2-patch handles ($L_h \neq 0$), first-order `Centroid2Sum21` collapses identically to $(0, 0)$ (forcing `OppositeTorqueRegretSq21` $\ge 2 u_{\text{rot}}^2 > 0$ for $u_{\text{rot}} \neq 0$), whereas centered second-order moments `CenteredMoments4x21` uniquely separate all 6 pairs among $\{0^\circ, 90^\circ, +45^\circ, -45^\circ\}$; and (3) for $a_{\text{reach}} \neq a_{\text{grasp}}$, `StepInvariantChunkErrSq21` $> 0$ and step-invariant pooled attention `CrossAttnTwoStepChunk21 w_p0 w_p1 w_p0 w_p1` incurs error $> 0$ while per-step query cross-attention `CrossAttnTwoStepChunk21 1 0 0 1` achieves `CrossAttnChunkErrSq21` $= 0$, and for fast 30 Hz trajectories ($z_{\text{lag}} \neq w_{\text{true}}, \tau_{\text{prior}} > 0, \tau_{\text{side}} > 0$), `AlwaysBlendedLiveLagResidSq21` $> 0$ whereas `LivePassthroughStereoBeliefResidSq21` ($g_{\text{thresh}} = 1$) achieves exact `0` clean-frame lag at $(g_{\text{up}}, g_{\text{side}}) = (1, 1)$ AND exact `0` residual with strictly positive posterior denominator precision under $(0, 1)$ and $(0, 0)$ blackouts. | **Lean 4.36.0 kernel** (`0 sorry`, `0` custom axioms, core `Int`) | Discrete integer models of timed vs mechanism-projected subgoal selection, 2-step rotary latch `StepRotaryLatchDoor21`, 2-patch denominator-cleared `CenteredMoments4x21` (all 6 pairwise inequalities), 2-step query-weighted chunk decoding, and `g_thresh = 1` live-passthrough belief (Lean does not formalize continuous CNN/ViT optimization, `TrimmedIQRChannelNorm`, or finite-sample Adjusted-$R^2$ `fit_unsupervised_causal_spatial_mask` thresholds). | [`lean/OrientationMomentsConsensusReflowAndCrossAttnStatement.lean`](lean/OrientationMomentsConsensusReflowAndCrossAttnStatement.lean), [`lean/OrientationMomentsConsensusReflowAndCrossAttnProof.lean`](lean/OrientationMomentsConsensusReflowAndCrossAttnProof.lean) |
| **Complete 3-column benchmark sweep (`v1.9.0` + `lerobot_policy_jepa_gramreg v0.9.0`) across 5 seeds:** Closes all 3 prior non-`#1` sub-columns with `0` regressions: (1) on official `ogbench==1.2.2` (`135` eps/method/env, `0` errors), wins `#1` overall across all 7 methods (including 3D-privileged oracle) on 6-chore `visual-scene-v0` Animated Corner-TV (**`42.22% +/- 12.96%`** vs `26.67%` `LeWM` & `24.44%` oracle), Clean (**`42.22%`** vs `28.89%` oracle & `20.00%` `LeWM`), and `Sim-to-Wild` (**`46.67%`** vs `11.11%` oracle & `8.89%` `LeWM`) at `8.67 ms`, plus `#1` overall on `visual-cube-single-v0` Clean (**`68.89%`**), `Sim-to-Wild` (**`66.67%`**), and Corner-TV (**`71.11%`**) at `9.99 ms`; (2) on `LIBERO`-Core 3D `robosuite==1.4.1` (`120` eps/method/task, `0` errors), wins `#1` overall on `Causal Latch Door` Clean (**`82.50%`** vs `72.50%` `SPHERE-JEPA` & `70.00%` `DINO-WM`), `LIBERO-Plus` (**`80.00%`** vs `72.50%` `DINO-WM`), and `40%` Blackout (**`77.50%`** vs `0.00%` `DINO-WM`), lifting 3-task means to **`55.00%` `#1` Clean, `50.00%` `#1` `LIBERO-Plus`, `56.67%` `#1` Blackout (`53.89%` `#1` 9-cell mean)** at `21.60 ms`; and (3) on real physical `SO-101` 6-DoF dual-webcam `lerobot/svla_so101_pickplace` (`28,880` chunks, `0` errors, `0.0` `safetensors` reload diff), wins `#1` on `5/5` seeds across Clean Studio (**`98.30% +/- 0.71%`**, `2.73d` MAE vs `87.11%` / `4.54d` live `ACTPolicy` and `88.07%` `v0.4` cached `ACT`), Room Shift (**`97.65%`**), Overhead Blackout (**`92.87%`**), Side Blackout (**`73.43%`**), Dual Blackout (**`95.28%`**), Room-Shift Nuisance (**`3.04%`**), and Blackout Nuisance (**`4.01%`**; **`91.51%` vs `30.83%` `ACT` 5-regime mean**) at `23.72 ms` (`42.2 Hz` vs `13.50 ms` `ACT`). | **Empirical PyTorch + Official OGBench 1.2.2 + LIBERO robosuite 1.4.1 + Real Physical SO-101 AV1 Video** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`, `0` errors) | Zero-privilege `fit_unsupervised_causal_spatial_mask` (observed noisy stream only, `0` clean reference pairs) + `TrimmedIQRChannelNorm` + 5-step 4-branch stochastic `PRAG` flow on `OGBench`; `include_second_moments=True` + zero-privilege `disp > 0.055` routing on `LIBERO`; `_SpotlightResNetTokenBackbone` + 45-step warmup `_CrossAttentionActionChunkHead` + post-EMA `lock_world_subspace` + closed-form `float64` `calibrate_auxiliary_surrogate_heads` on `SO-101`. | [`src/jepa_gramreg/belief.py`](src/jepa_gramreg/belief.py), [`src/jepa_gramreg/integrations.py`](src/jepa_gramreg/integrations.py), [`benchmarks/v19_complete_column_sweep_benchmarks.py`](benchmarks/v19_complete_column_sweep_benchmarks.py), [`results/v19_complete_column_sweep_results.json`](results/v19_complete_column_sweep_results.json), [`results/v19_real_so101_complete_sweep_results.json`](results/v19_real_so101_complete_sweep_results.json) |
| **Unified Voronoi-subgoal 1-step `PRAG`-Reflow, task-queried `DINOv2` belief & affine-invariant retina contrast (`v1.8.0` + `lerobot_policy_jepa_gramreg v0.8.0`) across 5 seeds:** On official `ogbench==1.2.2` (`135` eps/method/env, `0` errors), wins `#1` Clean (`57.78%`), `#1` `Sim-to-Wild` (`62.22%` across `5/5` seeds vs `26.67%` `LeWM` and `11.11%` `v1.7`), `#1` Animated PiP (`62.22%`), and `#1` zero-privilege 3D $R^2$ (`95.73%`) at `3.24 ms` on `visual-cube-single-v0`, and wins `#1` zero-privilege Clean (`22.22%`, nonzero on `5/5` seeds, `2.50x` `v1.7`'s `8.89%` vs `20.00%` `LeWM`, `15.56%` `Res-JEPA 0-Priv`; 3D-privileged oracle `28.89%`), `#1` overall `Sim-to-Wild` (`17.78%`, beating `11.11%` oracle and `8.89%` `LeWM`), and `#1` zero-privilege 7D $R^2$ (`95.81%`) at `4.34 ms` on 6-chore `visual-scene-v0` (`LeWM` leads single-branch `PiP` `26.67%` vs `15.56%`); on `LIBERO`-Core 3D `robosuite==1.4.1` (`120` eps/method/task = `1,800` episodes, `0` errors), lifts 3-task `LIBERO-Plus` mean SR to **`43.33%` (`#1` overall, `>40%` target** vs `25.00%` `DINO-WM` and `12.50%` `v0.7.0`, winning `#1` on `4-Obj PickPlace` `20.00%` vs `0.00%` `DINO-WM` and `#1` on `2-Stage Stack` `50.00%` vs `2.50%` `DINO-WM`), retains **`41.67%` under `40%` Camera Blackout** (vs `0.00%` `DINO-WM`), and wins **`#1` 9-cell grand average (`42.22%` vs `38.61%` `v0.7.0` & `24.44%` `DINO-WM`)** at `15.96 ms` (`62.7 Hz`). | **Empirical PyTorch + Official OGBench 1.2.2 + LIBERO robosuite 1.4.1 + DINOv2-S/14** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`, `3,420` closed-loop 3D episodes, `0` errors) | `LocalRetinaContrastNorm(affine_invariant=True)`, `infer_active_macro_mechanism_subspace` 4D Voronoi routing + smooth orthogonal mechanism gate + decaying `subgoal_blend`, and JIT-frozen `float32`/TF32 `DINOv2` shared across `DINO-WM` & `v0.8.0` with `PretrainedViTGramRegAdapter(..., task_cond_dim=2)`. | [`src/jepa_gramreg/hierarchical.py`](src/jepa_gramreg/hierarchical.py), [`src/jepa_gramreg/belief.py`](src/jepa_gramreg/belief.py), [`src/jepa_gramreg/integrations.py`](src/jepa_gramreg/integrations.py), [`benchmarks/v18_unified_ogbench_and_libero_benchmarks.py`](benchmarks/v18_unified_ogbench_and_libero_benchmarks.py), [`results/v18_unified_ogbench_and_libero_results.json`](results/v18_unified_ogbench_and_libero_results.json) |
| **1-step Markovian `PRAG`-Reflow, contact-guarded selective quenching & zero-privilege `OGBench` / `LIBERO-Core 3D` / `LatentBench-Robo v2.0` (`v1.7.0` + `lerobot_policy_jepa_gramreg v0.7.0`) across 5 seeds:** Closes `LatentBench-Robo v2.0` (`10` 3D MuJoCo tasks x `3` seeds) Hard-tier SR (`31.7% -> 50.0%` `#1` of 12 vs `36.7%` `Flow-Diffusion`) and latency (`27.84 ms -> 7.00 ms`, `52.7%` Clean SR `#1`, `65.0` overall `#1`); wins `#1` zero-privilege Clean (`62.22%`, matching 3D-privileged oracle), PiP Distractor (`57.78%`), 3D/7D linear-probe $R^2$ (`94.50%` / `95.67%`, beating `95.10%` oracle on `visual-scene-v0`), and step latency (`2.80 ms` / `2.86 ms`) on official `ogbench==1.2.2` (while `LeWM` leads additive dark-pixel `Sim-to-Wild` `33.33%` vs `8.89%` and 6-step ODE controllers lead 6-subtask `scene-v0` closed-loop SR); and wins `#1` across all 3 `LIBERO`-Core 3D `robosuite==1.4.1` dual-camera tasks under `40%` Camera Blackout (`30.00%`, `55.00%`, `50.00%`; `45.00%` mean vs `0.00%` `DINO-WM`) plus `#1` Clean 2-Stage Stack (`55.00%`) at `3.85 ms` (`[3.53, 3.59, 4.42] ms`). | **Empirical PyTorch + Official OGBench 1.2.2 + LIBERO robosuite 1.4.1 + MuJoCo** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`, `2,070` closed-loop 3D episodes, `0` errors) | Zero `SAM 3` / RGB-D / target-frame privilege, `N >= 384` `selective_contact_nullspace_mask`, `70%` (`OGBench`/`LIBERO`) to `72%-75%` (`LatentLab`) `prev_chunk` dropout, `9x9` local log-chromaticity (`OGBench`), and standalone dual-camera `_LiberoController` (`LIBERO`). | [`src/jepa_gramreg/subspace_flow.py`](src/jepa_gramreg/subspace_flow.py), [`benchmarks/v17_ogbench_and_libero_benchmarks.py`](benchmarks/v17_ogbench_and_libero_benchmarks.py), [`results/v17_ogbench_and_libero_results.json`](results/v17_ogbench_and_libero_results.json) |
| **Live-target subspace flow, zero-privilege `ORAG + PRAG` & zero-gradient Voronoi edge surgery (`v1.6.0` + `lerobot_policy_jepa_gramreg v0.6.0`) across 5 seeds:** Reaches **`98.89% +/- 1.36%`** Clean Digital-Twin SR (`0.975 +/- 0.007` Predicted-Residual Action $R^2$, `1.80x` lower table nuisance than `SIGReg + Live Flow`, `47.78%` `Sim-to-Wild` SR on `Live + Video` vs `4.45%` `SIGReg`) on `8.2%` labels + `91.8%` unlabelled video, and **`98.33% +/- 3.33%`** post-training Slammed-Doorway rerouting in `8.23 ms` with `0` gradient steps and `6.25%` `10x`-flash trigger rate (`5.20x` below Ambient `32.50%`) vs `0.00%` static `v1.2` and `0.00%` 10-step online Adam. | **Empirical PyTorch + LeRobot** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`) | `(1 - tau)^2`-equivalent clean-endpoint live flow (`0.25 + 2*tau^2` late-bridge weight, `cond = -1.0` video channel), `U_world`-projected `DualResidualActionGrounder`, and symmetric zero-oracle `max(8*q80_err, 0.35*median_step_sq)` surprise threshold. | [`src/jepa_gramreg/subspace_flow.py`](src/jepa_gramreg/subspace_flow.py), [`src/jepa_gramreg/hierarchical.py`](src/jepa_gramreg/hierarchical.py), [`results/v16_live_flow_prag_and_surgery_results.json`](results/v16_live_flow_prag_and_surgery_results.json) |
| **Multi-task shared-actuator co-training & zero-shot `Sim-to-Wild` transfer (`v1.5.0` + `lerobot_policy_jepa_gramreg v0.5.0`) across 5 seeds:** On **strict zero-shot `MuJoCo 4.2.0 Sim -> Real Physical SO-101` hardware (`0` real training frames)** evaluated across `lerobot/svla_so101_pickplace`, `v0.5.0` stabilizes multi-task world rank `(6up+2side)+1..3mt_obj` (vs `(6up+2side)+0..8obj` on 10-ep `v0.4 1-Task`), beats co-trained `SADL-JEPA` across all 5 regimes (`27.67%` vs `17.48%` Clean on `5/5` seeds, `25.23%` vs `23.98%` Shift, `25.10%` vs `17.29%` Overhead Blackout on `5/5` seeds), and ranks **`#1` overall across all 5 policies** on Side Webcam Blackout (**`27.38% +/- 6.63%`**, `#1` on `3/5` seeds), Simultaneous Dual-Webcam Blackout (**`27.48% +/- 1.91%`**, `#1` on `3/5` seeds), 5-seed mean Real Room-Shift Nuisance (**`60.39% +/- 20.50%`**, `#1` on `2/5` seeds `[11, 23]`, tying `SADL-JEPA` `63.76% +/- 11.06%` on `2/5` seeds `[37, 71]` with `v0.4` `72.81%` winning `1/5` seed `[53]`, vs `99.37%` `ACT` and `100.00%` `Diffusion`), and Real Blackout Nuisance (**`52.48% +/- 24.58%`**, strict lowest on `4/5` seeds vs `79.23%` `v0.4` and `100.00%` `ACT`/`Diffusion`/`SADL`; on paired simulated `MuJoCo` walnut-table swap `sim_table_swap_latent_nuisance_pct`, `Diffusion` scores `88.20% +/- 22.63%` vs `v0.5` `89.93% +/- 14.39%` [`100.0%` on `3/5` seeds with `primary_clean_keypoint_filter=False`], `ACT` `96.63%`, `v0.4` `99.78%`, `SADL` `100.00%`; specialist `v0.4 1-Task` leads Clean `31.16%`, Shift `29.29%`, and UpBO mean `26.87%` via a `40.32%` Seed-37 spike while `v0.5` beats `v0.4` on `3/5` UpBO seeds at `2.83x` lower SD, and `ACT`/`Diffusion` lead degree MAE `24.25d`-`27.89d`). On **3-camera (`Head + Dual Wrist`) uncut 45-step 3-task continuous `Sim-to-Wild` manipulation**, `SADL-JEPA` leads Clean White Table (`90.83%` / `75.00%` chain) before dropping `-35.83 pp` on White-to-Dark-Wood Table Swap (`55.00%`), `-40.83 pp` on Full `Sim-to-Wild` (`50.00%` / `7.50%` chain), and `-74.16 pp` on `Head` Blackout (`16.67%`), whereas unified `1x` `v0.5.0` discovers exact `(3head+7wrist)+7mt_obj=17` on `5/5` seeds, wins **`#1` overall on White-to-Dark-Wood Table Swap (`62.50% +/- 8.33%`, `4.10 cm` `#1` error)** and **`#1` overall in per-task Full `Sim-to-Wild` docking (`59.17% +/- 6.67%`, tied `#1` `4.20 cm` error; `v0.4 3x` leads Full-Wild 3-chain `17.50%` vs `10.00%` `v0.5 1x` and `7.50%` `SADL 1x`)**, and reaches **`31.67% +/- 6.77%`** under `Head` Blackout (`1.90x` `SADL`, winning/tying `5/5` seeds vs `SADL`, nearly matching `3x` separate `v0.4` models `33.33%` with `1x` model). | **Empirical PyTorch + LeRobot + Zero-Shot MuJoCo 4.2 -> Real SO-101 AV1 Video** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`) | Per-task fixture-centered shared-actuator $W_{\text{SNR}}^{\text{shared}}$, $\sqrt{\log M}$-guarded per-task object & 3D stereo $O_H^{(m)}$ rescue, multiplicative `task_z_gate` routing (shared with `SADL-JEPA`), `0` real frames/stats in Suite A (`140` sim eps sampled `50%` Task 0 / `50%` aux vs `10` Task-0 eps on `v0.4 1-Task`), and `belief_camera_dropout_prob=0.30` + `3`-frame windows + split projector LR on `v0.4`/`v0.5` vs `2`-frame uniform-LR `0%`-dropout `SADL-JEPA` and `1`-frame `ResNet18` `0%`-dropout `ACT`/`Diffusion`. | [`src/jepa_gramreg/multitask.py`](src/jepa_gramreg/multitask.py), [`results/v15_sim2real_so101_results.json`](results/v15_sim2real_so101_results.json), [`results/v15_multitask_3cam_sim2wild_results.json`](results/v15_multitask_3cam_sim2wild_results.json) |
| **Complementary 3D stereo observability & anisotropic multi-view belief (`v1.4.0` + `lerobot_policy_jepa_gramreg v0.4.0`) across 5 seeds:** On real physical `SO-101` 6-DoF dual-webcam recordings (`lerobot/svla_so101_pickplace`), reaches **`77.03% +/- 3.72%`** Clean sub-`8.0 deg` precision (`+8.95 pp` over `v0.3.0` `68.08%`, vs `88.07%` `ACTPolicy`, `75.75%` `v0.2.0`, `46.47%` `DiffusionPolicy`), wins **`#1` in `< 8 deg` precision on `5/5` seeds** across Room Shift (**`69.93% +/- 3.95%`** vs `35.81%` `Diffusion`; room-shift nuisance `15.24% +/- 9.14%` vs `Diffusion` `14.97% +/- 3.04%` and `v0.3.0` `83.24%`), Overhead Blackout (**`56.48% +/- 3.52%`**, `#1` mean MAE `12.50d`, `4/5` seeds vs `39.13%` `v0.3.0`), Side Blackout (**`57.40% +/- 6.06%`** vs `21.94%` `v0.3.0`), and Dual Blackout (**`65.06% +/- 2.93%`** vs `27.23%` `v0.3.0`), and achieves **`#1` lowest mean Blackout Nuisance** (**`20.09% +/- 10.23%`**, `4/5` seeds vs `58.32%-100.0%`); on closed-loop 3D `MuJoCo 4.2.0` 6-DoF complementary stereo spatial reach, lifts Clean 3D docking **`4.86x` over `v0.3.0`** (`85.00% +/- 30.00%`, `100.0%` on `4/5` seeds with `25.0%` Seed-37 salience outlier, vs `17.50%` `v0.3.0`) and wins **`#1` overall** on Full 3D `RoboWild` (**`85.00%`** vs `26.67%` `Diffusion`), Overhead Blackout (**`64.17%`**, `4.36 cm`, `5/5` seeds vs `14.17%` `Diffusion`, `5.00%` `v0.3.0`), Side Blackout (**`70.00%`**, `5/5` seeds vs `1.67%-2.50%`), Dual Blackout (**`75.00%`**, `5/5` seeds vs `1.67%-9.17%`), and Top-Blackout Nuisance (**`25.52%`**, `5/5` seeds vs `53.75%-100.0%`). | **Empirical PyTorch + LeRobot + Real SO-101 AV1 Video + MuJoCo 4.2** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`) | Complementary $W_H + O_H$ residual discovery on $(I - P_{\phi(h_0)}) h_1$, `LocalRetinaContrastNorm` `7x7` retina normalization (paired with unsupervised stem warm-start white-balance `[0.62, 1.38]`/`[0.65, 1.35]` + synthetic Gaussian glare dome / backdrop jitter on `v0.4.0`, and `belief_include_velocity=True`, `belief_camera_dropout_prob=0.30` on `SO-101` vs `False`/`0.35` on `v0.3.0`), directional `[C, D]` precisions, `latent_dim=20` (`SO-101`) / `15` (`MuJoCo`), and `primary_clean_keypoint_filter=True` on glossy 3D `MuJoCo`. | [`src/jepa_gramreg/belief.py`](src/jepa_gramreg/belief.py), [`results/v14_real_so101_stereo_results.json`](results/v14_real_so101_stereo_results.json), [`results/v14_mujoco_3d_stereo_results.json`](results/v14_mujoco_3d_stereo_results.json) |
| **Multi-camera occlusion belief filtering & real physical `SO-101` hardware validation (`v1.3.0` + `lerobot_policy_jepa_gramreg v0.3.0`) across 5 seeds:** **`40.10% +/- 6.52%`** (`#1` on `5/5` seeds: `[48.2%, 47.3%, 31.9%, 35.2%, 37.9%]`) vs `18.97%` (`ACTPolicy`), `9.02%` (`DiffusionPolicy`), and `5.81%` (`v0.2.0 Concat`) sub-`8.0 deg` joint precision under Overhead Webcam Hardware Blackout (`#1` Intermittent Dual-Webcam Blackout `24.47%`, `#1` lowest blackout nuisance `52.63% +/- 27.75%` vs `94.58%-100.0%` with Seed-53 `100.0%` cap outlier, auto-discovering `6` motor joints on `4/5` seeds) on real physical `lerobot/svla_so101_pickplace` (`50` episodes, `11,939` frames); and **`2.71% +/- 1.25%` vs `100.00%`** (`36.9x` lower) Overhead-Blackout latent nuisance with **`#1` Full 3D `RoboWild` (`18.33%`)** and **`#1` Overhead Camera Blackout (`23.33%`, up to `33.33%`; terminal block distance `8.35 cm` vs `6.62 cm` `v0.2.0` and `7.57 cm` `ACT`)** on 3D `MuJoCo 4.2.0` 6-DoF dual-camera manipulation. | **Empirical PyTorch + LeRobot + Real SO-101 AV1 Video + MuJoCo 4.2** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`) | Primary-camera `U_world` anchoring, frozen-stem 2D-keypoint group CTC unmixing (`fg_mask` backdrop suppression during unsupervised training-split salience warm-start, dedicated per-view stems in `v0.3.0` vs shared stem in `v0.2.0`), Camera-0 belief calibration stop-gradient, and `100%`-clamped post-projection vs encoder nuisance metric. | [`src/jepa_gramreg/belief.py`](src/jepa_gramreg/belief.py), [`results/v13_real_so101_hardware_results.json`](results/v13_real_so101_hardware_results.json), [`results/v13_mujoco_dualcam_occlusion_results.json`](results/v13_mujoco_dualcam_occlusion_results.json) |
| **Hierarchical Gramian subgoal planning (`v1.2.0` `HierarchicalGramianPlanner`) across 5 seeds:** **`75.31% ± 5.36%`** (`[78.1%, 79.7%, 73.4%, 65.6%, 79.7%]`) vs **`0.00%`** (`Greedy Subspace MPC`, `Subspace Flow`, `Ambient SFA H-JEPA`) and **`0.94% ± 0.76%`** (`LeWM-SIGReg + H-Planner`) on `16D` $O(16)$-mixed Dead-End U-Pocket escape under `25x` `0.998` slow AR(1) drift and flipped quadratic glare (**`99.82%` vs `26.18%` and `14.10%` macro physical state $R^2$ purity**, exact `2+0=2` zero-contact auto-rank on `5/5` seeds, `0` expert demos), and **`5.83% ± 11.67%`** (up to `29.17%` on Seed 11, `#1` lowest terminal puck error `0.66` vs `0.68-0.90`) on `64x64` visual rigid-barrier non-prehensile puck-detour under `Full RoboWild`. | **Empirical PyTorch + LeRobot** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`) | Density-core farthest-point Voronoi landmarks, sample-density midpoint barrier verification, IEEE `inf` min-plus Bellman squaring, and `1.38` Delaunay stretch lookahead. | [`src/jepa_gramreg/hierarchical.py`](src/jepa_gramreg/hierarchical.py), [`benchmarks/v12_hjepa_detour_benchmarks.py`](benchmarks/v12_hjepa_detour_benchmarks.py), [`results/v12_hjepa_detour_results.json`](results/v12_hjepa_detour_results.json) |
| **Contact-transitive 100% reward-free random-play discovery & holonomic ego-shadow immunity (`v1.1.0` 9-way benchmark) across 5 seeds:** **`83.0% ± 18.1%`** vs **`0.0%-0.6%` across all 8 baselines** (`LeWM`, `SADL`, `MotionJEPA`, `LpWM`, `Slow SVReg`, `SMWM`, `CF-JEPA`, `v1.0.1`) on `16D -> 8D` $O(16)$-mixed random-play 2-object reach under shifted `25x`-variance wallpaper and flipped room lighting (`Obj R² = 0.994` vs `0.000-0.113`, flipped-lamp `Arm R² = 0.988` vs `0.000-0.201`, **`0.5%` vs `99.0%-100.0%` nuisance**, exact `ctrl=2, ctc=4 -> 6` and `holonomic_pruned=2` on `5/5` seeds), and **`#1` of 9 methods** on pretrained Meta `DINOv2-S/14` random-play closed-loop `PushT` (`16.3%` contact) in Shapely IoU (**`24.6% ± 4.2%`**), resting T-block subspace $R^2$ (**`0.865`**, **`7.2x` `v1.0.1`**), and lowest shifted-room + flipped-lamp nuisance (**`42.4%`** vs `72.1%-99.4%`). | **Empirical PyTorch + DINOv2 + Pymunk** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`) | Degree-2 holonomic Hankel shadow unmixing, Fisher-Wachter contact-to-free innovation ratio + causal impulse test, exact duplicate-row transition deduplication, and precision-dual oblique normal-equation preconditioning. | [`src/jepa_gramreg/subspace_flow.py`](src/jepa_gramreg/subspace_flow.py), [`src/jepa_gramreg/gramreg.py`](src/jepa_gramreg/gramreg.py), [`benchmarks/v11_contact_transitive_9way_benchmarks.py`](benchmarks/v11_contact_transitive_9way_benchmarks.py), [`results/v11_contact_transitive_results.json`](results/v11_contact_transitive_results.json) |
| **Kalman minimal-realization & closed-loop `DINOv2` `LeRobot` execution (`v1.0.0` / `v1.0.1`) across 5 seeds:** **`76.0% ± 22.6%`** vs `0.4% ± 0.5%` (`v0.9` pure $W_H$), `11.8% ± 4.5%` (`SIGReg+IDM`), and `11.2% ± 6.0%` (`LeWM`) on `16D` $O(16)$-mixed 2-stage pre-contact Pick-and-Insert (`Peg+Socket R² = +0.972` vs `-0.006`, **`1.2%` vs `91.8%` nuisance**, exact `ctrl=2, obs=4 -> 6` ranks on `5/5` seeds), and **`41.2% ± 6.0%`** vs `31.3% ± 8.4%` (`Spotlight+SIGReg`) and `20.5% ± 1.8%` (`LeWM`) closed-loop `DINOv2-S/14` `PushT` Shapely IoU (`46.1% ± 2.0%` on 1-step pusher-only `v0.9` pure $W_H$, **`4.8%` vs `42.8%` and `99.4%` shifted-room nuisance**, resting block subspace $R^2$ lifted from `-0.030` to `+0.258`, up to `+0.687`). | **Empirical PyTorch + DINOv2 + Pymunk** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`) | Full SVD $U_{\text{ctrl}}^\perp$ complement, Wachter/MP canonical observability edge (stage-signed `obs_targets` in Bench A), continuous Lyapunov dead-zone whitening, and non-periodic shifted-room goal images. | [`src/jepa_gramreg/gramreg.py`](src/jepa_gramreg/gramreg.py), [`benchmarks/v10_kalman_and_closedloop_benchmarks.py`](benchmarks/v10_kalman_and_closedloop_benchmarks.py), [`results/v10_kalman_benchmark_results.json`](results/v10_kalman_benchmark_results.json) |
| **Hugging Face `LeRobot` real recorded manipulation (`v0.9.0`, `lerobot/pusht_image` + 14-DoF bimanual `ALOHA`) across 5 seeds:** `67.1%` vs `3.8%` (`17.7x` `LeWM`) Shifted-BG Latent-MPC Top-1 action retrieval (`MPC R² = 0.951 ± 0.005`, **`2.0%` vs `24.3%` `Spotlight+SIGReg` and `98.5%` `LeWM` background nuisance**) on `pusht_image`, and `22.8%` vs `6.1%` (`3.74x` `LeWM`, `MPC R² = +0.505` vs `-0.633` `LeWM` / `+0.345` `A²-JEPA`, `7.6%` vs `70.7%` nuisance) on 14-DoF bimanual `ALOHA`, with `subspace_dim=None` auto-discovering rank `4` (`PushT`) and mean `15.0` (`14-DoF ALOHA`). | **Empirical PyTorch + DINOv2 + LeRobot Parquet** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`) | Strict `episode_index` held-out split (`160/45` `PushT`, `10/4` `ALOHA`), unseen shifted goal backgrounds ($A_{\text{goal}} \neq A_{\text{curr}}$), 4-way ablated against `Spotlight + SIGReg + IDM`. | [`src/jepa_gramreg/lerobot.py`](src/jepa_gramreg/lerobot.py), [`benchmarks/v09_lerobot_benchmarks.py`](benchmarks/v09_lerobot_benchmarks.py), [`results/v09_lerobot_benchmark_results.json`](results/v09_lerobot_benchmark_results.json) |
| **Zero-hint automatic controllable rank discovery (`v0.8.0`, `subspace_dim=None`) across 5 seeds:** recovers exact rank `[2, 2, 2, 2, 2]` on the `16D` Noisy-TV plant, eliminates `seed 53`'s localized burst failure (`0.0%` to `97.2%`), lifts 5-seed outer-room reach to **`92.2%` vs `1.7%` matched Ambient**, and cuts Noisy-TV dwell **`6.3x`** (`11.5%` vs `72.1%`), with `25/25` (`100%`) synthetic rank recovery across $d \in \{1, 2, 3, 5\}$ and `1.24e-14` $O(16)$ rotational invariance. | **Empirical PyTorch** (RTX 3090 & CPU verification) | State-whitened OLS + precision pullback `QR(M @ U_SNR)` + Marchenko-Pastur edge & adjusted directional-$R^2$ filter. | [`src/jepa_gramreg/subspace_flow.py`](src/jepa_gramreg/subspace_flow.py), [`tests/test_v08_autorank_and_hardening.py`](tests/test_v08_autorank_and_hardening.py) |
| **`GramianCuriosityExplorer` (`v0.7`) autonomous online exploration on 16D Noisy-TV plant & `DINOv2-S/14` visual arena across 5 seeds:** `72.8%` vs `0.0%` (`Random` and `Ambient`) 16D outer-room reach (`33.2%` vs `70.4%` TV trap, `71.1%` vs `25.0%` coverage) and **`96.2% ± 5.0%`** vs `32.5%` `Ambient` / `57.5%` `Random` `DINOv2-S/14` shifted-BG outer-room visual reach (`21.1%` vs `47.2%` TV steps, `XY R² = 0.973`). | **Empirical PyTorch + DINOv2** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`) | $O(D)$-invariant $W_{\text{SNR}} = M W_H M$, studentized Shannon epistemic ensemble + kinetic-gated Mahalanobis/RBF novelty in $U_{\text{ctrl}}$. | [`benchmarks/v07_gramian_curiosity_benchmarks.py`](benchmarks/v07_gramian_curiosity_benchmarks.py), [`results/v07_gramian_curiosity_results.json`](results/v07_gramian_curiosity_results.json) |
| **`GramianSubspaceFlowPredictor` (`v0.6`) on 16D bifurcation corridor & `DINOv2-S/14` Dual-Dock `PushT` across 5 seeds:** `44.8%` vs `5.6%` (`8.0x`) safe corridor reach (`17.6%` vs `88.0%` crash, `0.00000` nullspace spread) and `45.1%` vs `15.5%` (`2.91x`) Shapely Dual-Dock `PushT` IoU (`0.266` vs `0.736` Chamfer). | **Empirical PyTorch + DINOv2 + Pymunk** (RTX 3090, 5 seeds: `11, 23, 37, 53, 71`) | `12`-step Heun Rectified Flow ODE inside Procrustes-anchored $U_{\text{ctrl}}$ (`d=2` corridor, `d=5` `PushT`). | [`benchmarks/v06_subspace_flow_benchmarks.py`](benchmarks/v06_subspace_flow_benchmarks.py), [`results/v06_subspace_flow_results.json`](results/v06_subspace_flow_results.json) |
| **Pretrained Meta `DINOv2-S/14` (`Apache-2.0`) on 3D MuJoCo `dm_control` & `pymunk` `PushT` across 5 seeds (`v0.5`):** `719.4 / 1000` return (`20.9%` nuisance vs `93.6%` `SIGReg` / `80.4%` `A²-JEPA`) on `cartpole-balance`, `25.0%` vs `5.0%` (`5.0x`) shifted-BG reach on `reacher-easy`, and `R² = 0.613` vs `-0.023` (`34.1%` vs `25.6%` IoU) on `PushT`. | **Empirical PyTorch + MuJoCo 4.2 + Pymunk** (RTX 3090, `140x140` RGB, `vit_small_patch14_dinov2.lvd142m`) | Identical downstream `Q = I` LQR (`cartpole`) and Latent MPC/CEM (`reacher`, `PushT`); `C04` symmetric split resolved in `v0.6.0`. | [`benchmarks/v05_dinov2_community_benchmarks.py`](benchmarks/v05_dinov2_community_benchmarks.py), [`results/v05_dinov2_benchmark_results.json`](results/v05_dinov2_benchmark_results.json) |
| **Nonlinear RGB ConvNet & `16×16` Patch-ViT control across 5 seeds (`11, 23, 37, 53, 71`):** `100.0%` upright RGB Pendulum, `82.3%` upright RGB CartPole, `90.8%` RGB U-Maze drift recovery (`5.0x` fewer graph calls), **`100.0%` (`5/5` seeds) RGB `180-deg` Swing-Up**, and **`100.0%` nominal / `99.4%` OOD lighting `16×16` ViT control (`R² = 0.996`)**. | **Empirical PyTorch** (RTX 3090, `64x64` RGB pairs with moving distractors) | Continuous Adam/AdamW optimization over nonlinear encoders; Lean does not verify non-convex SGD trajectories. | [`benchmarks/`](benchmarks/), [`results/`](results/) |
| **High-dimension ViT, DINOv2/DINOv3 prefix stripping, Procrustes subspace anchoring, $O(D)$-invariant SNR Gramian, Marchenko-Pastur auto-rank (`subspace_dim=None`), Kalman minimal-realization duality, Contact-Transitive Fisher-Wachter discovery & holonomic shadow Hankel unmixing (`v1.1.0`), precision-dual oblique normal-equation preconditioning, exact duplicate-row transition deduplication, ambient-frame visitation memory, Hugging Face `LeRobot` episode-boundary guards, DDP-safe `ctrl_basis`/`task_basis` separation, `v0.9` checkpoint compatibility, per-DoF high-dimensional GramReg scaling, subspace flow, Gramian curiosity, sub-patch value readout, BN-free supply, and security guards:** zero `NaN` backward gradients (`fp32`/`bf16`/MPS), batch-size-invariant log-det supply, affine-lighting invariance, `< 1e-9` `float64` $O(16)$ contact-transitive & canonical observability invariance, and `weights_only=True` static audit. | **Automated `pytest` suite** (`110/110` core unit tests + `46/46` LeRobot plugin tests = `156/156` passed, `0` skipped + `autograd.gradcheck`) | `float64` thin-SVD & Orthogonal Procrustes alignment, $O(D)$-invariant $(\Sigma_{\text{resid}} + \tau^2 I)^{-1/2}$ precision weighting, Lorentzian-damped `eigh`, Ledoit-Wolf shrinkage, `slogdet`, and step-45 DARE residual guard (`<= 1e-4`). | [`src/jepa_gramreg/`](src/jepa_gramreg/), [`tests/`](tests/) |

## Benchmark evidence (5 seeds: `11, 23, 37, 53, 71`)

### v1.5.0: Multi-Task Shared-Actuator Co-Training & Zero-Shot `Sim-to-Wild` Validation (`Theorem 17`)

Evaluates **Theorem 17** (`MultiTaskSharedActuatorGramReg`, `infer_multitask_world_subspace`, per-task 3D stereo observability rescue, and multiplicative task-intent routing `set_task_index(m)`) across 5 seeds (`11, 23, 37, 53, 71`; `ddof=0` across `n=5` seeds) against official `LeRobot` `ACTPolicy`, official `DiffusionPolicy`, action-blind `SADL-JEPA` (`arXiv:2611.21596` + `INTACT`-style flow head sharing identical visual stems, `latent_dim`, and `task_z_gate`), and single-task `JEPAGramRegPolicy v0.4.0`:

- **Suite 0A (Strict Zero-Shot `MuJoCo 4.2.0 Sim -> Real Physical SO-101` 6-DoF Dual-Webcam Hardware, `0` Real Train Frames):** All 5 policies train **100% in `MuJoCo 4.2.0` simulation (`0` real training frames, `0` real stem warm-start frames, `0` real action normalization stats)**; the 4 co-trained methods (`ACT`, `Diffusion`, `SADL-JEPA`, `v0.5.0`) train for `520` steps on identical `140` simulated 3-task episodes (`10` few-shot Task-0 Pick-and-Place + `65` Task-1 Elevation + `65` Task-2 Push-Align) with identical `50%` Task-0 / `50%` auxiliary sampling, while `v0.4.0 1-Task` trains for `520` steps on the `10` simulated Task-0 episodes. Evaluated zero-shot across `16` stratified physical `lerobot/svla_so101_pickplace` dual-webcam episodes per seed (`80` physical episode rollouts, unseen brown Amazon cardboard box in the real side view; verified checkpoint `ManuelBoissiere/lerobot-jepa-gramreg-so101-sim2real-v05` with `0.00e+00` reload & blackout/NaN self-test diff; non-blackout Real Room-Shift Nuisance: `v0.5.0` **`60.39% +/- 20.50%`** [`#1` on `2/5` seeds `11, 23`], `SADL-JEPA` `63.76% +/- 11.06%` [`#1` on `2/5` seeds `37, 71`], `v0.4.0` `72.81% +/- 17.83%` [`#1` on `1/5` seed `53`], `ACT` `99.37%`, `Diffusion` `100.00%`; paired simulated `MuJoCo` walnut-table swap `sim_table_swap_latent_nuisance_pct`: `Diffusion` **`88.20% +/- 22.63%`**, `v0.5.0` `89.93% +/- 14.39%` [`100.0%` on `3/5` seeds due to `primary_clean_keypoint_filter=False` on `SO-101`], `ACT` `96.63%`, `v0.4.0` `99.78%`, `SADL` `100.00%`; training disclosure across Suites 0A & 0B: `v0.4.0`/`v0.5.0` use `belief_camera_dropout_prob=0.30`, `3`-frame windows, and split projector/head LR vs `2`-frame uniform-LR `0%`-dropout `SADL-JEPA` on the shared dome/glare-warm-started `LocalRetinaContrastNorm` stems and `1`-frame `ResNet18` `0%`-dropout `ACT`/`Diffusion`):

| Zero-Shot `MuJoCo -> Real SO-101` Policy (`n=5` seeds, `0` real train frames) | Discovered rank | Clean real (`<18d` / MAE) | Real light + glare shift (`<18d` / MAE) | Real overhead blackout (`<18d` / MAE) | Real side blackout (`<18d` / MAE) | Real dual blackout (`<18d` / MAE) | Real blackout nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `LeRobot` `ACTPolicy` (`3-Task Sim`) | n/a | `28.47% +/- 7.99%` (**`24.25d`**) | `21.09% +/- 6.98%` (`28.05d`) | `22.35% +/- 6.07%` (**`27.89d`**) | `16.97% +/- 5.47%` (`28.55d`) | `19.01% +/- 4.14%` (`27.79d`) | `100.00% +/- 0.00%` |
| Official `LeRobot` `DiffusionPolicy` (`3-Task Sim`) | n/a | `27.58% +/- 3.31%` (`25.10d`) | `29.12% +/- 4.66%` (**`25.29d`**) | `25.63% +/- 1.95%` (`29.01d`) | `24.22% +/- 4.99%` (**`26.23d`**) | `26.01% +/- 4.19%` (**`26.78d`**) | `100.00% +/- 0.00%` |
| `SADL-JEPA + Flow` (`3-Task Sim`, `arXiv:2611.21596`) | n/a | `17.48% +/- 4.20%` (`31.46d`) | `23.98% +/- 1.98%` (`30.08d`) | `17.29% +/- 5.52%` (`30.32d`) | `20.39% +/- 7.32%` (`27.91d`) | `18.25% +/- 2.05%` (`30.88d`) | `100.00% +/- 0.00%` |
| `JEPAGramRegPolicy v0.4.0` (`1-Task Few-Shot Sim`) | `(6up+2side)+0..8obj` | **`31.16% +/- 6.14%`** (`26.03d`) | **`29.29% +/- 4.77%`** (`26.66d`) | **`26.87% +/- 7.68%`** (`28.64d`) | `21.79% +/- 5.62%` (`28.50d`) | `26.88% +/- 4.39%` (`27.67d`) | `79.23% +/- 18.05%` |
| **`JEPAGramRegPolicy v0.5.0` (`3-Task Sim2Wild`)** | **`(6up+2side)+1..3mt_obj`** | `27.67% +/- 3.04%` (`28.51d`) | `25.23% +/- 2.64%` (`29.94d`) | `25.10% +/- 2.71%` (`30.34d`) | **`27.38% +/- 6.63%`** (`27.24d`) | **`27.48% +/- 1.91%`** (`28.94d`) | **`52.48% +/- 24.58%`** |

- **Suite 0B (3-Camera `Head + Left Wrist + Right Wrist` Uncut 45-Step 3-Task Continuous `Sim-to-Wild` Manipulation):** Trained strictly on a Clean White Digital-Twin Table (`80` demos/task = `2,400` transitions; unsupervised 3-camera `LocalRetinaContrastNorm` stem warm-started under `[0.55, 1.35]` white-balance, `[0.35, 1.20]` exposure, and Gaussian dome jitter shared identically across `SADL-JEPA`, `v0.4.0 3x` [`3 x 320` steps, batch `96`], and `v0.5.0 1x` [`720` steps, batch `128`]), evaluated across `8` uncut 45-step (`15` steps/task) 3-task episodes per regime per seed (`120` 3D task trials per regime across 5 seeds, `< 4.0 cm` 3D docking):

| 3-Camera Uncut 3-Task Policy (`n=5` seeds) | Model count / Rank | Clean white digital twin (Task / 3-Chain) | White -> Dark wood table swap (Task / Chain) | Full `Sim-to-Wild` (Task / 3-Chain) | `Head` blackout + Wild (`<4cm` / Err) | Full Wild 3D error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `LeRobot` `ACTPolicy` (`Co-Trained`) | `1x` (n/a) | `0.00% +/- 0.00%` (`0.00%`) | `0.00% +/- 0.00%` (`0.00%`) | `0.00% +/- 0.00%` (`0.00%`) | `0.00% +/- 0.00%` (`12.84cm`) | `12.83 +/- 0.52cm` |
| Official `LeRobot` `DiffusionPolicy` (`Co-Trained`) | `1x` (n/a) | `10.83% +/- 6.77%` (`0.00%`) | `0.00% +/- 0.00%` (`0.00%`) | `0.00% +/- 0.00%` (`0.00%`) | `2.50% +/- 5.00%` (`16.17cm`) | `15.46 +/- 1.11cm` |
| `SADL-JEPA + Flow` (`Co-Trained`, `arXiv:2611.21596`) | `1x` (n/a) | **`90.83% +/- 6.12%`** (**`75.00%`**) | `55.00% +/- 11.90%` (**`17.50%`**) | `50.00% +/- 14.43%` (`7.50%`) | `16.67% +/- 6.97%` (`9.91cm`) | **`4.20 +/- 0.65cm`** |
| `JEPAGramRegPolicy v0.4.0` (`3 Separate 1-Task Models`) | `3x` (`10/8/8`) | `54.17% +/- 6.97%` (`12.50%`) | `50.83% +/- 11.30%` (`12.50%`) | `55.83% +/- 6.77%` (**`17.50%`**) | **`33.33% +/- 9.13%`** (**`7.32cm`**) | `4.54 +/- 0.87cm` |
| **`JEPAGramRegPolicy v0.5.0` (`Unified Co-Trained Sim2Wild`)** | **`1x` (`(3head+7wrist)+7mt=17`)** | `63.33% +/- 10.00%` (`17.50%`) | **`62.50% +/- 8.33%`** (**`17.50%`**) | **`59.17% +/- 6.67%`** (`10.00%`) | `31.67% +/- 6.77%` (`7.50cm`) | **`4.20 +/- 0.70cm`** |

---

### v1.4.0: Complementary 3D Stereo Observability & Real Physical `SO-101` / 3D `MuJoCo 4.2.0` Validation (`Theorem 16`)

Evaluates **Theorem 16** (`infer_complementary_stereo_subspace`, `LocalRetinaContrastNorm`, and `KalmanWorldBeliefFilter(anisotropic_precision=True)`) across 5 seeds (`11, 23, 37, 53, 71`; `ddof=0` across `n=5` seeds) on real physical `SO-101` 6-DoF dual-webcam recordings and closed-loop 3D `MuJoCo 4.2.0` 6-DoF complementary stereo spatial reach:

- **Suite 1A (Real Physical `LeRobot` `SO-101` 6-DoF Dual-Webcam Hardware `lerobot/svla_so101_pickplace`):** `50` real hardware episodes (`11,939` AV1 frames), split per seed into `40` episode-disjoint training episodes and `10` held-out test episodes (`chunk_size = 8`, `n_action_steps = 4`, constant 1D `observation.state` token, `latent_dim = 20` on `v0.4.0` so `primary_latent_dim = 14` matches `v0.3.0` + `6` complementary stereo slots; `v0.4.0` pairs `LocalRetinaContrastNorm` with unsupervised stem warm-start white-balance `[0.62, 1.38]`, radial vignette, Gaussian glare dome, and upper-backdrop jitter plus `belief_include_velocity=True` and `belief_camera_dropout_prob=0.30` vs `False`/`0.35` on `v0.3.0`; non-blackout `room_shift_latent_nuisance_pct`: `DiffusionPolicy` `14.97% +/- 3.04%`, `v0.4.0` `15.24% +/- 9.14%`, `v0.3.0` `83.24% +/- 13.70%`, `ACTPolicy`/`v0.2.0` `100.00%`):

| Real Physical `SO-101` Policy (`n=5` seeds: `11..71`) | Discovered rank | Clean dual-cam (`<8d` / MAE) | Room light + glare shift (`<8d` / MAE) | Overhead blackout (`<8d` / MAE) | Side blackout (`<8d` / MAE) | Dual blackout (`<8d` / MAE) | Blackout nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `LeRobot` `ACTPolicy` | n/a | **`88.07% +/- 3.33%`** (`4.41d`) | `25.14% +/- 7.66%` (`17.15d`) | `19.41% +/- 8.59%` (`16.08d`) | `11.15% +/- 4.64%` (`22.42d`) | `15.52% +/- 4.70%` (`20.48d`) | `100.00% +/- 0.00%` |
| Official `LeRobot` `DiffusionPolicy` | n/a | `46.47% +/- 4.41%` (`9.44d`) | `35.81% +/- 4.80%` (`10.91d`) | `13.78% +/- 6.39%` (`18.32d`) | `21.28% +/- 7.30%` (`16.66d`) | `24.15% +/- 3.82%` (`16.25d`) | `94.02% +/- 7.41%` |
| `JEPAGramRegPolicy v0.2.0` (`Concat`) | `6+8=14` | `75.75% +/- 3.55%` (`6.50d`) | `16.91% +/- 8.64%` (`25.70d`) | `15.55% +/- 2.52%` (`25.75d`) | `21.91% +/- 4.92%` (`24.82d`) | `15.21% +/- 7.39%` (`25.60d`) | `100.00% +/- 0.00%` |
| `JEPAGramRegPolicy v0.3.0` (`Cam0 Belief`) | `[6+6..6+8]` | `68.08% +/- 3.31%` (`8.17d`) | `29.79% +/- 3.16%` (`20.41d`) | `39.13% +/- 5.82%` (`18.95d`) | `21.94% +/- 2.93%` (`23.47d`) | `27.23% +/- 4.06%` (`21.78d`) | `58.32% +/- 30.14%` |
| **`JEPAGramRegPolicy v0.4.0` (`3D Stereo`)** | **`(6up+1..4side)+8ctc`** | `77.03% +/- 3.72%` (`6.40d`) | **`69.93% +/- 3.95%`** (`8.19d`) | **`56.48% +/- 3.52%`** (`12.50d`) | **`57.40% +/- 6.06%`** (`10.54d`) | **`65.06% +/- 2.93%`** (`9.24d`) | **`20.09% +/- 10.23%`** |

- **Suite 1B (Closed-Loop 3D `MuJoCo 4.2.0` 6-DoF Complementary Stereo Spatial Reach, `Top XY` + `Side YZ`):** `96` Clean Lab 16-step 3D demonstrations (`1,536` transitions shared identically across all 5 policies, targets stratified across 4 vertical height bands `[3.8, 7.5, 12.5, 16.8] cm` so no single camera can triangulate 3D pose alone), evaluated across `24` closed-loop 3D physics episodes per regime per seed (`< 4.0 cm` 3D spherical docking, `primary_clean_keypoint_filter=True` on `v0.4.0` extending keypoint holonomy glare pruning symmetrically to Camera 0 alongside Camera 1, with `LocalRetinaContrastNorm` warm-started under `[0.65, 1.35]` white-balance + synthetic Gaussian glare dome jitter vs `[0.80, 1.20]` on non-retina stems):

| 3D `MuJoCo 4.2.0` 6-DoF Stereo Policy (`n=5` seeds) | Discovered rank | Clean 3D stereo (`<4cm` / Err) | Full 3D `RoboWild` (`<4cm` / Err) | Overhead blackout (`<4cm` / Err) | Side blackout (`<4cm` / Err) | Dual blackout (`<4cm` / Err) | Top-blackout nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `LeRobot` `ACTPolicy` | n/a | `10.83% +/- 12.25%` (`10.47cm`) | `2.50% +/- 3.33%` (`12.05cm`) | `0.00% +/- 0.00%` (`15.43cm`) | `1.67% +/- 3.33%` (`15.38cm`) | `1.67% +/- 3.33%` (`15.43cm`) | `100.00% +/- 0.00%` |
| Official `LeRobot` `DiffusionPolicy` | n/a | `94.17% +/- 4.25%` (`1.49cm`) | `26.67% +/- 13.59%` (`7.84cm`) | `14.17% +/- 18.18%` (`10.45cm`) | `2.50% +/- 3.33%` (`10.94cm`) | `9.17% +/- 7.17%` (`9.51cm`) | `100.00% +/- 0.00%` |
| `JEPAGramRegPolicy v0.2.0` (`Concat`) | `3+3..4` | **`96.67% +/- 4.86%`** (`1.41cm`) | `12.50% +/- 5.89%` (`7.77cm`) | `0.00% +/- 0.00%` (`16.73cm`) | `1.67% +/- 3.33%` (`13.07cm`) | `5.83% +/- 4.25%` (`10.61cm`) | `100.00% +/- 0.00%` |
| `JEPAGramRegPolicy v0.3.0` (`Cam0 Belief`) | `[3+3..3+6]` | `17.50% +/- 8.50%` (`7.32cm`) | `2.50% +/- 5.00%` (`11.65cm`) | `5.00% +/- 4.86%` (`11.14cm`) | `2.50% +/- 3.33%` (`11.53cm`) | `3.33% +/- 3.12%` (`11.66cm`) | `53.75% +/- 12.66%` |
| **`JEPAGramRegPolicy v0.4.0` (`3D Stereo`)** | **`(3..4top+2side)+2..3ctc`** | `85.00% +/- 30.00%` (`2.45cm`) | **`85.00% +/- 30.00%`** (`2.48cm`) | **`64.17% +/- 26.69%`** (`4.36cm`) | **`70.00% +/- 20.98%`** (`3.45cm`) | **`75.00% +/- 27.51%`** (`3.10cm`) | **`25.52% +/- 11.22%`** |

*Transparent seed-distribution note (Suite 1B):* On 3D `MuJoCo 4.2.0`, `JEPAGramRegPolicy v0.4.0` hits **`100.00%` Clean 3D Stereo AND `100.00%` Full 3D `RoboWild` on `4/5` seeds (`[100.0%, 100.0%, 25.0%, 100.0%, 100.0%]`)**, while Seed 37's unsupervised 260-step salience stem settles on a lower `25.0%` baseline (accounting for the `85.00% +/- 30.00%` 5-seed mean vs `96.67%` `v0.2.0` and `94.17%` `DiffusionPolicy` on Clean, while even Seed 37 still beats every baseline on Overhead Blackout `16.67%` vs `0.00%-4.17%`, Side Blackout `29.17%` vs `0.00%-8.33%`, Dual Blackout `25.00%` vs `0.00%-12.50%`, and lowest nuisance `11.67%`).

---

### v1.3.0: Multi-Camera Occlusion Belief Filtering & Baseline Physical `SO-101` / 3D `MuJoCo` Evaluation (`Theorem 15`)

Evaluates primary-camera `U_world` occlusion belief filtering (`KalmanWorldBeliefFilter`, `stereo_complementary_dims=0`, scalar camera precisions) across 5 seeds (`11, 23, 37, 53, 71`): on `lerobot/svla_so101_pickplace`, `v0.3.0` wins `#1` on Overhead Webcam Blackout (`40.10% +/- 6.52%` vs `18.97%` `ACTPolicy`, `9.02%` `DiffusionPolicy`, and `5.81%` `v0.2.0 Concat`) and Intermittent Dual-Webcam Blackout (`24.47% +/- 6.33%`), while on planar-target 3D `MuJoCo 4.2.0` block-pushing (`< 3.6 cm`), `v0.3.0` cuts Overhead-Blackout latent nuisance `36.9x` (`2.71% +/- 1.25%` vs `100.00%` `v0.2.0`/`ACTPolicy` and `60.86%` `DiffusionPolicy`) and leads Full 3D `RoboWild` (`18.33%`) and Overhead Blackout (`23.33%`).

---

### v1.2.0: Hierarchical Gramian Subgoal Planning (`H-JEPA` in `U_world`, `Theorem 14`)

Evaluates **Theorem 14** and `HierarchicalGramianPlanner` across 5 seeds (`11, 23, 37, 53, 71`; `ddof=0` across `n=5` seeds) on two non-convex dead-end detour suites:
- **Benchmark 2A (`16D` $O(16)$-Mixed Dead-End U-Pocket under `25x` `0.998` Slow Drift & Flipped Quadratic Glare):** `2D` point robot trapped inside a South-opening U-wall (`|x| <= 0.44, y in [0.12, 0.25]` backplate with `y in [-0.24, 0.25]` side wings) while the goal sits North behind the backplate (`y ~ +0.52`), scrambled by `O(16)` with `2D` quadratic holonomic glare (sign-flipped at test time), `8D` `25x`-variance AR(1) slow drift ($\rho = 0.998$), and `4D` fast Noisy-TV noise. Trained on `N = 2,600` unlabeled random-play transitions (`0` demonstrations, matched `700`-step AdamW schedule).
- **Benchmark 2B (`64x64` Visual Camera Rigid-Barrier Puck-Detour under `Full RoboWild`):** Non-prehensile tabletop puck-pushing around a rigid center horizontal barrier (`|x| <= 0.30, |y| <= 0.095`) from `(0, -0.36)` to `(0, +0.36)` under all four simultaneous `RoboWild` shifts, trained strictly on local unobstructed straight-line short-hop pushes (`0.12 <= ||d - p|| <= 0.42`, zero barrier-detour demonstrations) plus `N = 4,096` unlabeled random-play frames:

| `v1.2.0` Hierarchical Detour Benchmark (5 seeds: `11, 23, 37, 53, 71`) | `Greedy Subspace MPC` / `ACTPolicy` | `Subspace Flow` / `DiffusionPolicy` | `Ambient SFA H-JEPA` / `LeWM-HJEPA` | `LeWM-SIGReg + H` / `v0.2 Direct` | **`v1.2.0 H-GramReg` (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **2A. `16D` U-Pocket Escape Success (`%`)** | `0.00 ± 0.00` | `0.00 ± 0.00` | `0.00 ± 0.00` | `0.94 ± 0.76` | **`75.31 ± 5.36`** (`[78.1, 79.7, 73.4, 65.6, 79.7]`) |
| **2A. Macro Subspace Physical State $R^2$ (`%`)** | `99.82%` | `99.82%` | `26.18%` (hijacked) | `14.10%` | **`99.82%`** (`auto_rk = 2+0=2` on `5/5` seeds) |
| **2A. Terminal Goal L2 Error (lower better)** | `0.43` | `0.43` | `1.02` | `0.93` | **`0.13`** (`3.3x` lower than greedy, `7.8x` lower than SFA) |
| **2B. Visual Barrier-Detour `RoboWild` Success (`%`)** | `0.00 ± 0.00` (`ACT`) | `0.00 ± 0.00` (`Diff`) | `0.00 ± 0.00` (`LeWM-H`) | `4.17 ± 8.33` (`v0.2 Direct`) | **`5.83 ± 11.67`** (up to `29.17%` Seed 11, `4/5` seeds `rk=2+2=4`) |
| **2B. Visual Barrier-Detour Puck Error (lower)** | `0.75` (`ACT`) | `0.90` (`Diff`) | `0.73` (`LeWM-H`) | `0.68` (`v0.2 Direct`) | **`0.66`** (`#1` lowest terminal error) |

*Transparent multi-hop non-prehensile visual manipulation note (Benchmark 2B):* While `HierarchicalGramianPlanner` solves actuated dead-end U-pocket detours reliably across all `5/5` seeds (`75.31% ± 5.36%` vs `0.0%-0.94%` in Benchmark 2A) and achieves `#1` docking success (`up to 29.17%` on Seed 11 vs `0.0%` `ACTPolicy`, `DiffusionPolicy`, and `LeWM-HJEPA`) and `#1` lowest terminal error (`0.66`) on Benchmark 2B, open-loop reactive action-chunk execution without closed-loop multi-step contact MPC still compounds 90-degree gripper re-flanking errors across 3 to 4 sequential pushing legs on seeds `23..71`. Pairing `HierarchicalGramianPlanner` subgoals with multi-step contact trajectory optimization over `GramianSubspaceFlowPredictor` is the natural next step for long-horizon non-prehensile manipulation.

---

### v1.1.0: 9-Way Contact-Transitive Random-Play & Holonomic Ego-Shadow Immunity (`Theorem 13`)

Evaluates **Theorem 13** across all 9 world-model regularizers (`5` seeds: `11, 23, 37, 53, 71`; standard deviations `ddof=0` across `n=5` seeds) against 7 representative 2026 JEPA baselines plus `v1.0.1`: `LeWM` (`SIGReg`, `arXiv:2603.19312`), `SADL` (`arXiv:2611.21596`), `MotionJEPA` (`DISReg`, `arXiv:2609.23881`), `LpWM` (`RDMReg`, `arXiv:2608.22764`), `Slow-Feature SVReg` (`arXiv:2611.35007`), `SMWM` (Pure IDM, `arXiv:2606.20104`), `CF-JEPA` (Controllability Factorization IDM + GRL, `arXiv:2610.00727`), `v1.0.1 KalmanMinimalGramReg` ($W_H + O_H$), and **`v1.1.0 ContactTransitiveGramReg` (`CTC-JEPA`, $W_H \setminus H_{\text{holo}} \oplus C_{\text{CTC}} \oplus O_H$)**.
- **Benchmark A (`16D -> 8D` $O(16)$-Mixed 100% Reward-Free Random Play + Flipped Overhead Lamp):** `2D` actuated arm + `4D` resting passive Blocks A & B (`~5%` sparse elastic collisions during undirected random walks, $O_H = 0$) + `2D` nonlinear cast shadow $\psi(s_{\text{arm}}) = 1.35 s_{\text{arm}} + 1.25(s_{\text{arm}}^2 - \mu)$ (whose linear slope flips sign when room lighting reverses at test time) + `4D` `25x`-variance (`14.4`) slow AR(1) wallpaper + `4D` `25x`-variance fast AR(1) Noisy-TV static, compressed through an `8D` representation bottleneck (`460` steps + `80` frozen-encoder probe steps, `batch_size = 1024`) and tested on `K = 64` few-shot 2-object sequential reach under `+2.6` shifted wallpaper and reversed overhead lighting.
- **Benchmark B (`Pretrained Meta DINOv2-S/14` `140x140` RGB Random-Play Closed-Loop `PushT` + Flipped Overhead Lamp):** `1,200` transitions/seed of 100% reward-free undirected random pusher motion (`16.3%` mean random T-block contact, `0` goal demonstrations during representation pretraining) rendered with moving video backgrounds (`0..49` train vs `50..99` held-out test scenes) and a dynamic overhead directional shadow (`(+20, +18)` px in training vs flipped `(-20, -18)` px at test time), followed by 32-step live closed-loop `pymunk` `PushT` execution (`12` episodes/seed):

| `v1.1.0` 9-Way Random-Play Benchmark (5 seeds: `11, 23, 37, 53, 71`) | `LeWM` (`SIGReg`) | `SADL` | `MotionJEPA` (`DisReg`) | `LpWM` (`RDMReg`) | `Slow SVReg` | `SMWM` (Pure IDM) | `CF-JEPA` | `v1.0.1` (`Kalman`) | **`v1.1.0 CTC-JEPA` (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. `16D -> 8D` Random Play: 2-Obj Reach (`%`)** | `0.0 ± 0.0` | `0.0 ± 0.0` | `0.0 ± 0.0` | `0.2 ± 0.4` | `0.0 ± 0.0` | `0.0 ± 0.0` | `0.0 ± 0.0` | `0.6 ± 0.8` | **`83.0 ± 18.1`** (`[96, 63, 100, 59, 97]`) |
| **A. Passive 4D Objects Subspace $R^2$** | `0.113` | `0.000` | `0.053` | `0.031` | `0.026` | `0.000` | `0.030` | `0.003` | **`0.994`** (`5/5` seeds `ctc_rank = 4`) |
| **A. Flipped-Lamp Actuated Arm $R^2$** | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.201` | `0.026` | `0.013` | **`0.988`** (`5/5` seeds `pruned = 2`) |
| **A. Nonlinear Shadow Leak $R^2$ (lower better)** | `0.534` | `0.720` | `0.239` | `0.031` | `0.563` | `0.742` | `0.450` | `0.132` | **`0.148`** (`4.9x` cleaner than `SMWM`) |
| **A. Shifted-Room + Lamp Nuisance (`%`, lower)** | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `99.0%` | **`0.5%`** (**`198x` cleaner than `v1.0.1`**) |
| **B. `DINOv2` Random-Play `PushT`: Goal IoU (`%`)** | `21.5 ± 2.7` | `18.1 ± 4.6` | `22.6 ± 3.0` | `19.3 ± 2.6` | `18.3 ± 2.4` | `17.9 ± 2.6` | `16.7 ± 4.0` | `20.5 ± 3.2` | **`24.6 ± 4.2`** (`#1` of 9, up to `30.1%`) |
| **B. Shifted-Room Resting T-Block Subspace $R^2$** | `0.075` | `0.244` | `0.041` | `0.059` | `0.344` | `0.447` | `0.091` | `0.120` | **`0.865`** (**`#1` of 9, `7.2x` `v1.0.1`**) |
| **B. Final T-Block Center Error (`px`, lower)** | `21.82 px` | `25.60 px` | `21.72 px` | `23.44 px` | `25.40 px` | `24.74 px` | `24.44 px` | `22.14 px` | **`23.38 px`** (off-axis random-play band) |
| **B. Shifted-Room + Lamp Nuisance (`%`, lower)** | `93.8%` | `99.4%` | `93.2%` | `93.9%` | `91.9%` | `72.1%` | `91.6%` | `77.0%` | **`42.4%`** (**`#1` lowest nuisance of 9**) |

*Transparent multi-step contact planning note (Benchmark B):* Under 100% reward-free random play (`16.3%` accidental contact), `CTC-JEPA` lifts shifted-room resting T-block subspace $R^2$ **`7.2x` over `v1.0.1`** (`0.865` vs `0.120`, and `11.5x` over `LeWM` `0.075`), cuts shifted-room + flipped-lamp nuisance to the lowest of all 9 methods (`42.4%` vs `72.1%-99.4%`), and achieves `#1` closed-loop Shapely T-goal polygon IoU (`24.6% ± 4.2%`). At the same time, final T-block center-of-mass distance across all 9 methods lies in a narrow `21.72-25.60 px` band (`23.38 px` on `CTC-JEPA`), because a memoryless quadratic stage-feature probe without multi-step contact trajectory optimization only partially corrects off-axis lateral push angles even when T-block orientation and polygon overlap (`IoU`) improve. Coupling `CTC-JEPA`'s discovered `world_basis` directly to multi-step contact-aware trajectory optimization (`GramianSubspaceFlowPredictor` + `horizon >= 5` CEM) is the natural next step.

---

### v1.0.0 / v1.0.1: Kalman minimal-realization duality (`Theorem 12`) and closed-loop `DINOv2-S/14` `LeRobot` execution

Evaluates **Theorem 12** across two 5-seed benchmarks (`11, 23, 37, 53, 71`; standard deviations `ddof=0` across `n=5` seeds): (A) a `16D` $O(16)$-mixed 2-stage pre-contact Pick-Peg-then-Insert-Socket plant (`2D` actuated arm + `4D` resting Peg A & Socket B with $B_{\text{peg}} = B_{\text{socket}} = 0$ prior to contact + `10D` high-variance background clutter, where stage-conditioned baselines receive `stage` in `obs_h` and `KalmanMinimalGramReg` receives stage-signed `obs_targets = a_t * (2 * stage - 1)` to separate 2D Peg from 2D Socket via linear CCA, followed by $K = 26$ few-shot skill adaptation tested under `+2.5` shifted background clutter), and (B) live 22-step closed-loop `pymunk` `PushT` physics rollouts (`12` episodes/seed) driving turnkey `LeRobotGramRegWorldModel.plan_action_cem` in `[156..356]` native `LeRobot` pixel units on real pretrained Meta `vit_small_patch14_dinov2.lvd142m` tokens (`0..49` training scenes vs strictly held-out `50..99` test scenes and shifted-illumination goal images):

| `v1.0.0` Kalman & Closed-Loop Benchmark (5 seeds: `11, 23, 37, 53, 71`) | Metric | `Action-Blind SIGReg` (`LeWM`) | `Isotropic SIGReg + IDM` (Ablation) | `v0.9.0 Pure Controllability` ($W_H$) | **`v1.0.0 KalmanMinimalGramReg` ($W_H + O_H$)** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A. `16D` $O(16)$ 2-Stage Pre-Contact Pick & Insert** (`2D` arm + `4D` resting Peg & Socket, $B_{\text{obj}} = 0$, $K = 26$ few-shot) | Shifted-BG 2-Stage Reach (`%`) | `11.2% ± 6.0%` | `11.8% ± 4.5%` | `0.4% ± 0.5%` (peg/socket erased) | **`76.0% ± 22.6%`** (**`6.4x` `SIGReg+IDM`**, up to `100.0%`) |
| | Per-Seed 2-Stage Reach (`11, 23, 37, 53, 71`) | `[23, 8, 8, 10, 7]` | `[18, 15, 9, 12, 5]` | `[1, 1, 0, 0, 0]` | **`[65, 100, 88, 90, 37]`** (`5/5` seeds win) |
| | Resting Peg + Socket 4D Subspace $R^2$ | `+1.000` (`16D` unquenched) | `+1.000` (`16D` unquenched) | `-0.006` (blind to targets) | **`+0.972`** (rescued in `6D` $U_{\text{task}}$) |
| | **Paired-Frame BG Nuisance (`%`, lower is better)** | `84.3%` | `91.8%` | `0.0%` | **`1.2%`** (**`76.5x` cleaner than `SIGReg+IDM`**) |
| | Auto-Inferred Subspace Ranks (`5` seeds) | n/a (`16D` iso) | n/a (`16D` iso) | `ctrl = [2, 2, 2, 2, 2]` | **`ctrl=[2,2,2,2,2], obs=[4,4,4,4,4] -> [6,6,6,6,6]`** |
| **B. Live Closed-Loop `DINOv2-S/14` Turnkey `LeRobot` `PushT`** (`22`-step `pymunk` CEM rollouts, shifted-room goal) | Closed-Loop Shapely T-Goal IoU (`%`) | `20.5% ± 1.8%` | `31.3% ± 8.4%` | `46.1% ± 2.0%` (1-step pusher CEM) | **`41.2% ± 6.0%`** (**`2.01x` `LeWM`, `+9.9 pp` over `Spotlight+SIGReg`**) |
| | Final T-Block Center Error (`px`, lower is better) | `21.61 px` | `16.30 px` | `10.53 px` | **`12.71 px`** (`3.6 px` sharper than `Spotlight+SIGReg`) |
| | Shifted-Room Resting T-Block Subspace $R^2$ | `-0.043` | `+0.665` (`42.8%` BG leak) | `-0.030` (pusher-only `rank=2`) | **`+0.258`** (up to **`+0.687`** at `task_rank=4`) |
| | **Paired-Frame Shifted-Room BG Nuisance (`%`)** | `99.4%` | `42.8%` | `5.0%` | **`4.8%`** (**`8.9x` cleaner than `Spotlight+SIGReg`**, lowest overall) |

*Mechanistic control-observability tradeoff:* Comparing `use_kalman_minimum_realization=False` (`v0.9.0` pure $W_H$) against `True` (`v1.0.0` Kalman $W_H + O_H$) exposes the exact covariance budget between motor actuation and passive-object perception. Whenever downstream skill execution must locate pre-contact resting manipulands ($B_{\text{obj}} = 0$, Benchmark A), pure $W_H$ collapses to `0.4%` (`R² = -0.006`), whereas `KalmanMinimalGramReg` recovers exact `2 + 4 = 6` task rank and reaches **`76.0%`** (`R² = +0.972`, `1.2%` nuisance). Conversely, when closed-loop execution relies solely on collinear 1-step goal-image CEM (`horizon=1` in Benchmark B, where matching the actuated `2D` pusher suffices), reserving 100% of the encoder covariance budget for $U_{\text{ctrl}}$ yields `+4.9 pp` higher 1-step pusher CEM IoU (`46.1%` vs `41.2%`) at the cost of zero resting-block pose retention inside the active subspace (`R² = -0.030` vs `+0.258`, up to `+0.687` on `v1.0.0`), while both `GramReg` modes beat `Spotlight + SIGReg + IDM` (`31.3%` IoU, `42.8%` nuisance) and `LeWM` (`20.5%` IoU, `99.4%` nuisance) across `5/5` seeds.

---

### v0.9.0: Real recorded Hugging Face `LeRobot` manipulation (`lerobot/pusht_image` & 14-DoF bimanual `ALOHA`)

Evaluates four world-model architectures trained for an identical `320` steps (`batch_size = 256`, `latent_dim = 24`, `lr = 3.5e-3`, frozen `vit_small_patch14_dinov2.lvd142m` tokens) on real recorded human-teleoperated `MIT`-licensed Hugging Face `LeRobot` Parquet datasets split strictly by `episode_index` (`160` train / `45` held-out test episodes on `lerobot/pusht_image`; `10` train / `4` held-out test episodes on 14-DoF bimanual `lerobot/aloha_sim_insertion_human_image`). Held-out goal frames are composited over unseen shifted dynamic video backgrounds ($A_{\text{goal}} \neq A_{\text{curr}} \neq A_{\text{train}}$), and pure world-model Latent-MPC scores `32` candidate human actions strictly by Euclidean forward-model distance $\|\hat{z}_{t+1}(z_t, a_{\text{cand}}) - z_{\text{goal}}\|_2^2$. Both `Spotlight + SIGReg + IDM` and `v0.9.0` share the exact same multi-stream `[DINOv2 Spotlight + Global Scene Context]` ViT encoder to isolate `SIGReg` against `SupplyCoupledBalancedGramReg` + Auto-Rank $U_{\text{ctrl}}$ (`subspace_dim=None`):

| Real Hugging Face `LeRobot` Dataset (5 seeds: `11, 23, 37, 53, 71`) | Metric | `DINOv2 AvgPool + SIGReg` (`LeWM`) | `DINOv2 AvgPool + A²-JEPA` (`SIGReg + IDM`) | `DINOv2 Spotlight + SIGReg + IDM` (Ablation) | **`v0.9.0 LeRobotGramRegWorldModel` (`subspace_dim=None`)** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A. `lerobot/pusht_image`** (`206` human eps, `2-DoF` pixel target, `94.3%` video clutter) | Shifted-BG Latent-MPC Top-1 (`%`) | `3.8%` | `5.3%` | `68.4%` | **`67.1%`** (`17.7x` `LeWM`, `12.7x` `A²-JEPA`, up to `76.4%`) |
| | Shifted-BG Latent-MPC Action $R^2$ | `-1.209 ± 0.037` | `-0.629 ± 0.113` | `+0.956 ± 0.011` | **`+0.951 ± 0.005`** (`2.2x` tighter seed std) |
| | Held-Out Proprioceptive State $R^2$ | `-0.012` | `0.311` | `0.971` | **`0.962`** |
| | **True Paired-Frame BG Nuisance (`%`, lower is better)** | `98.5%` | `84.5%` | `24.3%` (up to `50.2%`) | **`2.0%`** (**`12.2x` cleaner than `Spotlight+SIGReg`**, `49.2x` `LeWM`) |
| | Auto-Inferred Controllable Rank (`subspace_dim=None`) | n/a (`24D` iso) | n/a (`24D` iso) | n/a (`24D` iso) | **`[4, 2, 4, 4, 4]`** (`2D` pusher + `T-block` pose) |
| **B. `lerobot/aloha_sim_insertion_human_image`** (`14-DoF` bimanual ViperX 300s peg insertion, `66.4%` clutter) | 14-DoF Shifted-BG Latent-MPC Top-1 (`%`) | `6.1%` | `16.8%` | `25.4%` | **`22.8%`** (`3.74x` `LeWM`, `1.36x` `A²-JEPA`, up to `28.1%`) |
| | 14-DoF Shifted-BG Latent-MPC Action $R^2$ | `-0.633 ± 0.034` | `+0.345 ± 0.044` | `+0.576 ± 0.069` | **`+0.505 ± 0.074`** (`+1.138` over `LeWM`, `+0.160` over `A²-JEPA`) |
| | **True Paired-Frame BG Nuisance (`%`, lower is better)** | `70.7%` | `34.5%` | `9.4%` | **`7.6%`** (**`9.3x` cleaner than `LeWM`**, `4.5x` `A²-JEPA`, lowest overall) |
| | Auto-Inferred Controllable Rank (`subspace_dim=None`) | n/a (`24D` iso) | n/a (`24D` iso) | n/a (`24D` iso) | **`[17, 14, 13, 16, 15]`** (mean `15.0` for `14` joints + peg/socket) |

*Mechanistic ablation insight:* Decoupling spatial token pooling (`Spotlight + SIGReg + IDM`) from Gramian covariance shaping reveals two distinct physical regimes. First, spatial spotlight keypoint + sub-patch value pooling breaks `1×1 AvgPool`'s spatial dilution bottleneck across both datasets (`3.8%` to `67.1%-68.4%` on `PushT`; `6.1%` to `22.8%-25.4%` on `14-DoF ALOHA`). Second, when the ViT encoder also carries a global `[CLS] + AvgPool` scene stream to track tabletop fixtures, `SIGReg` inflates background scene leakage up to `50.2%` nuisance variance on `PushT` (`24.3%` 5-seed mean), whereas `SupplyCoupledBalancedGramReg` + Auto-Rank $U_{\text{ctrl}}$ quenches background nuisance **`12.2x` lower to `2.0%`** (`[1.6%, 1.8%, 1.9%, 2.9%, 1.9%]`). Conversely, on `10`-episode collinear human bimanual `ALOHA` trajectories, passive manipulands resting on the table (the red peg and blue socket prior to gripper contact) have zero immediate linear motor derivative ($B_z = 0$ pre-grasp), explaining why unquenched `Spotlight + SIGReg` retains a `+2.6 pp` Top-1 margin (`25.4%` vs `22.8%`) at the cost of higher background nuisance (`9.4%` vs `7.6%`).

---

### v0.7.0: Autonomous Noisy-TV-immune online exploration via `GramianCuriosityExplorer` (`Theorem 10`)

Evaluates online active data collection from scratch (starting from a `96`-transition local warm-up near the Quadrant-III Noisy-TV boundary) followed by identical downstream world-model training and zero-shot outer-room goal reaching across 5 seeds (`11, 23, 37, 53, 71`):

| Online Active Exploration Benchmark (5 seeds: `11, 23, 37, 53, 71`) | Metric | `Random Motor Babbling` | `Ambient Latent Curiosity` (`Noisy-TV Hijacked`) | **`v0.7.0 GramianCuriosityExplorer` ($U_{\text{ctrl}}$)** |
| :--- | :--- | :---: | :---: | :---: |
| **A. `16D` Multi-Quadrant Two-Regime Noisy-TV Plant** (`d_ctrl = 2`, `K_null = 14`, `360x` TV variance) | Zero-Shot Outer-Room Goal Reach (`%`) | `0.0% ± 0.0%` | `0.0% ± 0.0%` | **`72.8% ± 37.5%`** (`100.0%` on `2/5` seeds, `75%-100%` on `4/5`) |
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

### 7. Zero-hint automatic controllable rank discovery (`subspace_dim=None`, `v0.8.0`)

```python
from jepa_gramreg import GramianCuriosityExplorer, GramianSubspaceFlowPredictor, infer_controllable_subspace

# Automatically infer orthonormal U_ctrl [D, d_hat] and controllable rank d_hat via O(D)-invariant
# state-whitened OLS + precision pullback QR(M @ U_SNR) + Marchenko-Pastur Wishart noise edge:
u_ctrl, rank_diag = infer_controllable_subspace(z_t, a_t, z_next, horizon=5)
print("Auto-inferred controllable rank:", rank_diag.inferred_rank, "MP edge:", rank_diag.mp_threshold)

# Both GramianSubspaceFlowPredictor and GramianCuriosityExplorer accept subspace_dim=None directly:
auto_flow = GramianSubspaceFlowPredictor(latent_dim=24, action_dim=6, subspace_dim=None)
auto_explorer = GramianCuriosityExplorer(latent_dim=24, action_dim=6, subspace_dim=None)
```

### 8. Turnkey Hugging Face `LeRobot` camera world models (`v0.9.0` + `v1.0.0`)

```python
import torch
from jepa_gramreg import DINOv2ControlAdapter, LeRobotGramRegWorldModel, extract_lerobot_transition_batch

# 1. Build a DINOv2-S/14 control adapter + turnkey LeRobotGramRegWorldModel (Kalman W_H + O_H enabled by default,
#    auto-rank subspace_dim=None, persisted LeRobotActionNormalizer, and min_var_per_ctrl_dim=0.85 for 14-DoF arms):
dino = DINOv2ControlAdapter.from_pretrained(
    "vit_small_patch14_dinov2.lvd142m",
    upstream_license="Apache-2.0",
    accept_upstream_license=True,
    latent_dim=24,
    spatial_channels=12,
    attended_value_dim=8,
)
wm = LeRobotGramRegWorldModel(
    dino,
    latent_dim=24,
    action_dim=14,
    subspace_dim=None,
    step_stride=4,
    use_kalman_minimum_realization=True,
)
opt = torch.optim.AdamW(wm.parameters(), lr=3.0e-4)

# 2. Train directly on standard LeRobotDataset dictionary batches (automatically drops episode_index / next.done boundaries):
out = wm.forward_lerobot_batch(lerobot_batch)
out.loss.backward()
opt.step()

# 3. Sub-millisecond IDM (projected onto wm.ctrl_basis) or multi-step CEM planning (wm.task_basis):
action_fast = wm.predict_goal_action(curr_rgb_01, goal_rgb_01)
action_cem = wm.plan_action_cem(curr_rgb_01, goal_rgb_01, horizon=3, num_samples=128)
```

### 9. Kalman minimal-realization regularizer & pre-contact object subspace discovery (`v1.0.0`, `Theorem 12`)

```python
from jepa_gramreg import KalmanMinimalGramReg, infer_kalman_task_subspace

# 1. Discover actuated U_ctrl [D, d_ctrl] + pre-contact passive manipuland U_obs [D, d_obs] in U_ctrl^perp,
#    rejecting independent background clutter below the Wachter / Marchenko-Pastur canonical null edge:
u_task, u_ctrl, u_obs, k_diag = infer_kalman_task_subspace(z_t, a_t, z_next, horizon=4)
print(
    f"Kalman minimal realization: ctrl={k_diag.controllable_rank}, "
    f"obs={k_diag.observable_rank} -> minimal_task_rank={k_diag.minimal_task_rank}"
)

# 2. Drop-in regularizer preserving O(1) variance on both U_ctrl and U_obs while quenching ker W_H n ker O_H:
kalman_reg = KalmanMinimalGramReg(horizon=4, nullspace_weight=0.65, obs_mp_safety=1.30)
loss_k, reg_diag = kalman_reg(z_t, a_t, z_next, h_t=backbone_h_t, return_diagnostics=True)
```

### 10. Contact-transitive random-play regularizer & holonomic ego-shadow immunity (`v1.1.0`, `Theorem 13`)

```python
from jepa_gramreg import ContactTransitiveGramReg, infer_contact_transitive_subspace

# 1. From 100% reward-free random play (~5-17% undirected object collisions, zero goal policy),
#    prune memoryless curved cast shadows / wrist-camera background shifts from U_ctrl and rescue
#    passive tabletop objects above the Fisher-Wachter contact-to-free innovation edge:
u_world, u_ctrl, u_passive, ctc_diag = infer_contact_transitive_subspace(h_t, a_t, h_next, horizon=4)
print(
    f"CTC-JEPA world realization: ctrl={ctc_diag.controllable_rank}, "
    f"ctc={ctc_diag.contact_transitive_rank} -> world_rank={ctc_diag.world_rank} "
    f"(pruned {ctc_diag.holonomic_shadow_pruned_rank} holonomic shadow modes)"
)

# 2. Drop-in two-stage regularizer with precision-dual oblique normal-equation preconditioning and
#    non-persistent rolling FIFO transition window for small SGD minibatches:
ctc_reg = ContactTransitiveGramReg(horizon=4, nullspace_weight=0.90, window_size=512, force_cpu_eigh=True)
loss_ctc, ctc_reg_diag = ctc_reg(z_t, a_t, z_next, h_t=backbone_h_t, h_next=backbone_h_next, return_diagnostics=True)
```

### 11. Hierarchical Voronoi-witnessed subgoal planning inside `U_world` (`v1.2.0`, `Theorem 14`)

```python
from jepa_gramreg import HierarchicalGramianPlanner, infer_contact_transitive_subspace

# 1. Discover causal world subspace (automatically drops passive rank to 0 on contact-free tasks via min_contact_event_fraction=0.015):
u_world, u_ctrl, u_ctc, _ = infer_contact_transitive_subspace(
    z_play_t, a_play_t, z_play_next, horizon=4, min_contact_event_fraction=0.015
)

# 2. Build O(D)-invariant Voronoi transition-witnessed reachability graph (zero slow-distractor hijack, zero wall tunneling):
planner = HierarchicalGramianPlanner(max_nodes=160, lookahead_steps=3, goal_mode="auto")
h_diag = planner.build_transition_graph(z_play_t, z_play_next, u_world=u_world, u_ctrl=u_ctrl, u_ctc=u_ctc)

# 3. Query reachable lookahead subgoal waypoint [B, d_plan] and tropical geodesic cost-to-go [B] (inf if disconnected):
subgoal_coord, geodesic_cost = planner.select_subgoal(z_curr, z_goal)
```

### 12. Multi-camera occlusion belief filtering & object permanence in `U_world` (`v1.3.0`, `Theorem 15`)

```python
from jepa_gramreg import KalmanWorldBeliefFilter, compute_spatial_softmax_precision

# 1. Compute dead-frame / blackout / lens-occlusion camera gates [B, C] in [0, 1] (exact 0.0 on blacked-out or NaN views):
gate_top = compute_spatial_softmax_precision(attn_probs_top, raw_image=rgb_top)
gate_side = compute_spatial_softmax_precision(attn_probs_side, raw_image=rgb_side)

# 2. Fuse multi-camera latents [B, C, D] with causal 1-step U_world predictor prior (coasts cleanly across dual blackouts):
belief_filter = KalmanWorldBeliefFilter(latent_dim=14, num_cameras=2)
belief_filter.reset()
w_belief, w_velocity, cam_precisions = belief_filter.step(
    cam_latents, cam_gates, predictor_fn=world_predictor, world_basis=u_world
)
belief_filter.record_action(executed_action)
```

### 13. Complementary 3D stereo subspace discovery & directional anisotropic belief fusion (`v1.4.0`, `Theorem 16`)

```python
import torch
from jepa_gramreg import (
    KalmanWorldBeliefFilter,
    LocalRetinaContrastNorm,
    infer_complementary_stereo_subspace,
)

# 1. Cancel smooth 7x7 room illumination domes while keeping dead/blackout frames at exact 0.0:
retina = LocalRetinaContrastNorm(kernel_size=7)
rgb_top_norm = retina(rgb_top)
rgb_side_norm = retina(rgb_side)

# 2. Extract orthogonal 3D complementary stereo modes U_{1 \ 0} (W_H vertical control + O_H pre-contact target height):
u_comp, sig_comp, stereo_diag = infer_complementary_stereo_subspace(
    h_top_t, h_top_next, h_side_clean_t, h_side_clean_next, a_t, max_complementary_dim=4, horizon=4
)
print("Complementary 3D stereo rank:", stereo_diag.complementary_rank)

# 3. Directional [C, D] anisotropic camera precision (Camera 0 has 0.0 shrinkage weight on exclusive vertical Z slots):
obs_mask = torch.ones((2, 18))
obs_mask[0, 14:] = 0.0  # Overhead camera foreshortens vertical Z slots [14:18]
stereo_filter = KalmanWorldBeliefFilter(
    latent_dim=18, num_cameras=2, anisotropic_precision=True, camera_obs_mask=obs_mask
)
```

### 14. Multi-task shared-actuator co-training & `Sim-to-Wild` nullspace quenching (`v1.5.0`, `Theorem 17`)

```python
from jepa_gramreg import MultiTaskSharedActuatorGramReg, infer_multitask_world_subspace

# 1. Pool M co-trained tasks (subtracting per-task static offsets) to recover fine wrist/gripper modes
#    while forming the Tracy-Widom sqrt(log M)-guarded union of per-task passive objects:
u_world, u_ctrl, u_obj_union, mt_diag = infer_multitask_world_subspace(
    h_t, a_t, h_next, task_ids=task_ids, horizon=5
)
print(
    f"Multi-task world rank: shared_ctrl={mt_diag.controllable_rank}, "
    f"per_task_objs={mt_diag.per_task_object_ranks} -> union_obj={mt_diag.union_object_rank}, "
    f"world={mt_diag.world_rank} (quenched {mt_diag.quenched_null_rank} Sim-to-Wild table/glare null dims)"
)

# 2. Drop-in regularizer with rolling multi-task FIFO window for mixed-task minibatches:
mt_reg = MultiTaskSharedActuatorGramReg(horizon=5, nullspace_weight=0.90, window_size=1024)
loss_mt, mt_reg_diag = mt_reg(
    z_t, a_t, z_next, task_ids=task_ids, h_t=backbone_h_t, h_next=backbone_h_next, return_diagnostics=True
)
```

### 15. Live-target subspace flow, `ORAG + PRAG` grounding & zero-gradient Voronoi edge surgery (`v1.6.0`, `Theorem 18`)

```python
from jepa_gramreg import (
    DualResidualActionGrounder,
    GramianSubspaceFlowPredictor,
    HierarchicalGramianPlanner,
)

# 1. Live-target clean-latent flow inside Procrustes-anchored U_ctrl + unlabelled video co-training (cond=-1.0):
flow = GramianSubspaceFlowPredictor(latent_dim=16, action_dim=4, subspace_dim=None, live_target_gradients=True)
loss_lbl, _ = flow.flow_matching_loss(z_t, a_t, z_next)
loss_vid, _ = flow.unlabeled_flow_matching_loss(z_vid_t, z_vid_next, update_rms=False)

# 2. Zero-privilege Dual-Residual Action Grounding (ORAG + PRAG) inside U_world:
grounder = DualResidualActionGrounder(latent_dim=16, action_dim=4)
loss_prag, _ = grounder(z_t, z_next, z_pred_next, a_t, u_world=u_world, return_diagnostics=True)

# 3. Zero-gradient surprise-gated tropical Voronoi edge surgery upon collision (0 false triggers on ker W_H flashes):
planner = HierarchicalGramianPlanner(max_nodes=160, lookahead_steps=3)
planner.build_transition_graph(z_play_t, z_play_next, u_world=u_world, u_ctrl=u_ctrl, u_ctc=u_ctc)
severed, surg_diag = planner.sever_edge_on_surprise(
    z_curr, z_obs_next, z_pred_next, surprise_threshold=0.08, return_diagnostics=True
)
```

### 16. Contact-guarded selective nullspace quenching & 1-step `PRAG`-Reflow distillation (`v1.7.0`, `Theorem 19`)

```python
from jepa_gramreg import PRAGReflowActionDistiller, selective_contact_nullspace_mask

# 1. Rescue bilinear contact/latch modes (s_ctrl (x) a_t, zero marginal linear correlation) while quenching PiP/TV distractors:
quench_mask, q_diag = selective_contact_nullspace_mask(
    z_cand_t, z_cand_next, s_ctrl_t, a_t, return_diagnostics=True
)
print(
    f"Rescued {q_diag.num_linear_rescued} pre-contact + {q_diag.num_contact_rescued} bilinear contact modes; "
    f"quenched {q_diag.num_quenched} distractor modes"
)

# 2. Distill multi-branch flow teacher into an O(1) 1-step U_world PRAG-selected Reflow student (zero midpoint collapse):
distiller = PRAGReflowActionDistiller(cond_dim=u_world.shape[1], chunk_size=8, action_dim=7)
anchors = distiller.get_antipodal_anchors(teacher_branch_chunks.shape[1], device=z_curr.device, dtype=z_curr.dtype)
loss_reflow, rf_diag = distiller.distillation_loss(
    cond_world,
    z_curr,
    teacher_branch_chunks,  # [B, K_branches, chunk_size, action_dim] with branch 0 anchored to anchors[0] (+e_0)
    world_rollout_step_fn,
    world_idm_fn,
    target_chunk=expert_chunk,
    u_world=u_world,
    return_diagnostics=True,
)
fast_chunk = distiller.predict_one_step(cond_world)  # [B, 8, 7] in 1 forward pass
```

### 17. Unified Voronoi-subgoal 1-step `PRAG`-Reflow, task-queried multi-camera `DINOv2` belief & affine-invariant retina contrast (`v1.8.0`, `Theorem 20`)

```python
from jepa_gramreg import (
    DINOv2ControlAdapter,
    HierarchicalGramianPlanner,
    HierarchicalPRAGReflowPlanner,
    LocalRetinaContrastNorm,
    PRAGReflowActionDistiller,
    PretrainedViTGramRegAdapter,
    infer_active_macro_mechanism_subspace,
)

# 1. Affine-invariant retina contrast (cancels simultaneous tint a_c * x_c + additive dark-pixel glare b_c; 0.0 on blackouts):
retina = LocalRetinaContrastNorm(in_channels=3, kernel_size=7, affine_invariant=True, macro_kernel_size=15)
x_aff = retina(rgb_images)  # [B, 9, H, W]

# 2. Shared active-mechanism Voronoi subgoal routing into O(1) 1-step PRAG-Reflow (breaks non-monotone latch deadlocks):
u_mech = infer_active_macro_mechanism_subspace(z_t, z_macro_next, proprio_t, u_world=u_world, max_macro_dim=4)
planner = HierarchicalGramianPlanner(
    max_nodes=80, lookahead_steps=2, bidirectional_kinematic_edges=False,
    midpoint_density_guard=False, detour_stretch_snap=1.65, subgoal_blend=0.35, goal_mode="passive_object",
)
planner.build_transition_graph(z_t, z_macro_next, u_world=u_world, u_ctc=u_mech)
reflow = PRAGReflowActionDistiller(cond_dim=3 * z_t.shape[1] + proprio_emb.shape[1], chunk_size=4, action_dim=5)
hier_reflow = HierarchicalPRAGReflowPlanner(planner, reflow)
chunk_1step, z_subgoal_world, geo_cost = hier_reflow.predict_one_step(
    z_curr, z_goal, extra_context=proprio_emb, clamp_range=(-1.0, 1.0)
)

# 3. Single-pass multi-camera task-queried DINOv2 SpatialSoftmax spotlight + blackout precision gating:
import torch.nn as nn
cam_adapters = nn.ModuleList([PretrainedViTGramRegAdapter(token_dim=384, latent_dim=24, task_cond_dim=2) for _ in range(2)])
h_cams, z_cams, cam_gates = dino_adapter.encode_multicam_with_gates(
    [img_agentview, img_wrist], cam_adapters=cam_adapters, task_cond=task_onehot
)
```

### 18. Second-order spatial orientation moments, causal spatial flicker masking & trimmed-IQR white-balance (`v1.9.0`, `Theorem 21`)

```python
from jepa_gramreg import (
    SpatialSoftmaxPool2d,
    TrimmedIQRChannelNorm,
    compute_mechanism_guided_subgoal,
    fit_unsupervised_causal_spatial_mask,
)

# 1. Centered second-order spatial moments [exp_x, exp_y, peak, var_x, var_y, cov_xy] resolve 0/90/+45/-45 deg handles:
pool_2nd = SpatialSoftmaxPool2d(temperature=0.04, include_second_moments=True)
keypoints_6d = pool_2nd(conv_feature_map)  # [B, C * 6]

# 2. Zero-privilege causal spatial flicker mask + TrimmedIQRChannelNorm (cancels a_c*x_c+b_c glare & Noisy-TV argmax hijacks):
causal_mask = fit_unsupervised_causal_spatial_mask(rgb_t, rgb_next, proprio_t, actions_t)  # [1, 1, H, W]
iqr_norm = TrimmedIQRChannelNorm(in_channels=3, iqr_floor=0.04)
x_iqr = iqr_norm(rgb_t)

# 3. Closed-loop mechanism-progress subgoal routing (zero wall-clock timer cutoffs, invariant to ker(U_mech^T) TV clutter):
z_subgoal, mech_dist = compute_mechanism_guided_subgoal(planner, z_curr, z_goal, u_mech=u_mech)
```

## Reproducing unit tests, Lean 4 proofs, RTX 3090 benchmarks, Paper #2 PDF, and live Hugging Face Space

```bash
# 1. Run all 108 core Python unit tests (Orientation Moments + Causal Spatial Mask + Closed-Loop Reflow Theorem 21, Unified Voronoi-Reflow + Task-Queried DINOv2 Belief + Affine Retina Theorem 20, 1-Step PRAG-Reflow & Contact Quench Theorem 19, Live Flow + PRAG + Edge Surgery Theorem 18, Multi-Task Sim2Wild Theorem 17, Stereo Belief Theorem 16, Occlusion Belief Theorem 15, H-JEPA Theorem 14, CTC Theorem 13, Kalman Theorem 12, LeRobot DDP, Auto-Rank MP, Curiosity, SubspaceFlow, DINOv2/v3, bf16, Gradio)
pytest -q

# 2. Compile and audit all 21 Lean 4.36.0 theorems across 103 Lake jobs (0 sorry, 0 native_decide, 0 custom axioms, -DwarningAsError=true)
python scripts/verify_lean_zero_sorry.py

# 2a. Reproduce the 5-seed v1.9.0 Complete 3-Column Sweep across Official OGBench & LIBERO-Core 3D
python benchmarks/v19_complete_column_sweep_benchmarks.py

# 2b. Reproduce the 5-seed v1.8.0 Unified Voronoi-Reflow Official OGBench & Task-Queried DINOv2-Belief LIBERO-Core 3D benchmarks
python benchmarks/v18_unified_ogbench_and_libero_benchmarks.py

# 2b. Reproduce the 5-seed v1.7.0 Official OGBench (visual-cube-single-v0 & visual-scene-v0) and LIBERO-Core 3D robosuite benchmarks
python benchmarks/v17_ogbench_and_libero_benchmarks.py

# 2c. Reproduce the 5-seed v1.6.0 Live-Target Subspace Flow, Zero-Privilege PRAG & Zero-Gradient Voronoi Edge Surgery benchmarks
python benchmarks/v16_live_flow_prag_and_surgery_benchmarks.py

# 3. Reproduce the 5-seed v1.2.0 Hierarchical Gramian Subgoal Detour benchmarks (16D U-Pocket + 64x64 Barrier RoboWild)
python benchmarks/v12_hjepa_detour_benchmarks.py

# 4. Reproduce the 5-seed v1.1.0 9-Way Contact-Transitive Random-Play & DINOv2 Closed-Loop PushT benchmarks
python benchmarks/v11_contact_transitive_9way_benchmarks.py

# 5. Reproduce the 5-seed v1.0.1 Kalman Minimal-Realization & Closed-Loop DINOv2 LeRobot PushT benchmarks
python benchmarks/v10_kalman_and_closedloop_benchmarks.py

# 6. Compile the vector-searchable Paper #2 v1.9.0 academic preprint PDF and flat-root arXiv LaTeX .zip
python scripts/build_paper2_v1_pdf.py
python scripts/build_arxiv_latex_bundle.py

# 7. Reproduce the 5-seed v0.9.0 Hugging Face LeRobot camera benchmarks (lerobot/pusht_image + 14-DoF ALOHA) & spotlight GIF
python benchmarks/v09_lerobot_benchmarks.py

# 8. Reproduce the 5-seed v0.7.0 GramianCuriosityExplorer Noisy-TV online exploration benchmarks & DINOv2 arena GIF
python benchmarks/v07_gramian_curiosity_benchmarks.py

# 9. Reproduce the 5-seed v0.6.0 GramianSubspaceFlow multimodal bifurcation benchmarks & Dual-Dock PushT GIF
python benchmarks/v06_subspace_flow_benchmarks.py

# 10. Reproduce the 5-seed v0.5.0 real DINOv2-S/14 community benchmarks (MuJoCo dm_control + pymunk PushT) & rollout GIFs
python benchmarks/v05_dinov2_community_benchmarks.py

# 11. Launch locally or deploy the 4-tab Gradio explorer to Hugging Face Spaces
python app/gradio_space_app.py
python scripts/deploy_hf_space.py

# 12. Reproduce earlier Paper #2 Gate probes and 5-seed v0.2 / v0.3 / v0.4 RGB benchmarks + cards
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
- **Formal JEPA impossibility theorems (`jsmy-CTH/why-jepa-can-fail`):** Tianhao Chen (*Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical Impossibility Result for Predictive Representation Learning*, December 2026, `arXiv:2612.26987`, [GitHub](https://github.com/jsmy-CTH/why-jepa-can-fail)), motivating our Lean 4 Theorems 7-8 and strict `-DwarningAsError=true` / `declarations.tsv` verification hygiene.
- **SADL (`zju3dv/SADL`):** Junhan Sun, Yigui Feng, Mingzhe Liu, Haoyan Xu, Lei Ye, Ziqi Han, Hanru Bai, Yanzhao Zhang, Hao Zhao, and Guofeng Zhang (*SADL: On the Demand-Supply Geometry of Representation Collapse*, 2026, `arXiv:2611.21596`, [GitHub](https://github.com/zju3dv/SADL), MIT), inspiring our BatchNorm-free controllable supply-demand coupling.
- **A²-JEPA:** Jin Li, Yijun Shen, Mingxi Huang, Boyao Yang, Jingheng Ma, Zhiwei Yu, Sen Cui, and Changshui Zhang (*A²-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models*, December 2026, `arXiv:2612.28528`), motivating `conditional_action_variance_diagnostic` and Theorem 8's multi-dimensional `SIGReg + IDM` comparison.
- **Inverse dynamics, controllable factorization & non-isotropic JEPA geometry:** Petr Ivashkov, Randall Balestriero, and Bernhard Schölkopf (*Sensorimotor World Models: Perception for Action via Inverse Dynamics* / `SMWM`, 2026, `arXiv:2606.20104`, benchmarked head-to-head in `v1.1.0`); Morgan Byrd, Robert Wright, and Sehoon Ha (*CF-JEPA: Improving Robustness of JEPA World Models via Controllability Factorization*, 2026, `arXiv:2610.00727`, benchmarked head-to-head in `v1.1.0`); Leonardo F. Toso, Yann LeCun, James Anderson, and Othmane Bounou (*Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models*, 2026, `arXiv:2610.07540`); Richeek Das and Pratik Chaudhari (*LeJEPA Features Are Not Isotropic, and Should Not Be* / `PolarReg`, 2026, `arXiv:2611.31216`); H. Kang et al. (*AnisoWM*, 2026, `arXiv:2609.37441`); Vishal Das and Vivek Khetan (`arXiv:2612.18975`).
- **Content-Geometry Tradeoff (`Slow SVReg`), `LpWM` (`RDMReg`), `MotionJEPA` (`DISReg`), `Hamiltonian JEPA` & `E2EWAM`:** Mengye Ren, Ying Wang, Christopher Hoang, Yilun Kuang, and Yann LeCun (*The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps* / `Slow SVReg`, 2026, `arXiv:2611.35007`, motivating `GatedResidualPredictor` and benchmarked head-to-head in `v1.1.0`); Yi-Lun Kuang, Yash Dagade, Quentin Le Lidec, Lucas Maes, Randall Balestriero, and Yann LeCun (*LpWM: A Case for Sparse Representations in World Models*, 2026, `arXiv:2608.22764`, benchmarked head-to-head in `v1.1.0`); Markus Karmann, Shile Li, Christian Internò, Bruno Andreis, David Alexander Klindt, Randall Balestriero, Jindong Gu, Philip H.S. Torr, and collaborators (*MotionJEPA: Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space* / `DISReg`, ICLR 2027, `arXiv:2609.23881`, benchmarked head-to-head in `v1.1.0`); Tamim Zoabi, Ameen Ali, and Lior Wolf (*Hamiltonian JEPA: Action-Conditioned World Models with an Inherited Control State*, 2026, `arXiv:2609.33497`); Junming Zhao, Shi Sheng, Jiacheng You, Chenxi Li, Bowen Hu, Chengbo Yuan, Yingdong Hu, Weirui Ye, and Yang Gao (*E2EWAM*, 2026, `arXiv:2611.41351`, motivating `temporal_variance_fraction`).
- **Latent identifiability, task priors, and architectural/geometric extensions (`klindtlab/lejepa-identifiability`, `DSReg`, `SplitJEPA`, `Task Priors`, `PLDM`, `jepa-wms`):** David Klindt, Yann LeCun, and Randall Balestriero (*When Does LeJEPA Learn a World Model?*, NeurIPS 2026, `arXiv:2605.26379`, [GitHub](https://github.com/klindtlab/lejepa-identifiability), MIT); Yujia Zheng, David Klindt, Randall Balestriero, and Bernhard Schölkopf (*DSReg*, 2026, `arXiv:2610.09457`); Ruijin Hua, Zichuan Liu, Zhuokai Zhao, and Yujia Zheng (*SplitJEPA*, 2026, `arXiv:2610.12349`); Vlad Sobal, Yann LeCun, Nicolas Ballas, and collaborators (*PLDM: Planning with Latent Dynamics Models*, 2025, `arXiv:2502.14819`); Basile Terver, Tsung-Yen Yang, Jean Ponce, Adrien Bardes, and Yann LeCun (*What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?* / `jepa-wms`, 2025, `arXiv:2512.24497`); Niket Patel and Randall Balestriero (*Task Priors: Enhancing Model Evaluation by Considering the Entire Space of Downstream Tasks*, 2025, `arXiv:2507.09871`) and *The Birth of Self-Supervised Learning* (`OpenReview: NhYAjAAdQT`); plus contemporary 2026 JEPA structural extensions *Causal-JEPA* (Heejeong Nam, Quentin Le Lidec, Lucas Maes, Yann LeCun, and Randall Balestriero, `arXiv:2602.11389`), *PEIRA* (Michael Arbel, Basile Terver, and Jean Ponce, `arXiv:2605.17671`), *Sub-JEPA* (Kai Zhao et al., `arXiv:2605.09241`), *DeepJEPA* (Zijian Jin et al. and Marco Pavone, `arXiv:2610.00368`), *LiND-JEPA* (Hongxu Shen et al., `arXiv:2611.40543`), *Inertial-JEPA* (Tian-Chi Xu et al., `arXiv:2612.26477`), *CoWM* (Xin Wen et al., `arXiv:2612.28519`), and *DeWM* (Jia-Hua Ma et al., `arXiv:2612.28582`).
- **Spectral entropy effective rank:** Olivier Roy and Martin Vetterli (*The Effective Rank: A Measure of Effective Dimensionality*, EUSIPCO 2007).

### Pretrained ViT adaptation, world-action models, topological planning, and diagnostics
- **360°-JEPA (`DeepCybo-PhysAI/360-JEPA`) & PhyState:** Yao Zhang, Shijie Lian, Bin Yu, Haishan Liu, Changti Wu, Hang Phung, Zheng Hu, Ruoqi Yang, Tao Luo, Kai Hu, Yichao Du, Zhirui Zhang, Zhaoyang Zeng, Yu Wu, and Kai Chen (*360°-JEPA: Latent Prediction Is All You Need*, December 2026, `arXiv:2612.22573`, [GitHub](https://github.com/DeepCybo-PhysAI/360-JEPA), MIT, motivating `visible_masked_patch_loss` at `encoder_lr = 2e-6`); Yuqun Wu, Vikram Voleti, Derek Hoiem, Shenlong Wang, Mark Boss, and collaborators (*PhyState*, December 2026, `arXiv:2612.28870`).
- **LeWAM (`MinghaoFu/lewam`), INTACT & INTACT-Zero (`zju3dv/INTACT-JEPA`, `roboparty.github.io/INTACT-Zero`):** Minghao Fu, Tavis Siebert, Eryk Halicki, and Randall Balestriero (*LeWAM: End-to-End World and Action Modeling with JEPAs*, 2026, `arXiv:2610.12818`, [GitHub](https://github.com/MinghaoFu/lewam), MIT, validating `SpatialSoftmaxPool2d`); Junhan Sun, Hao Zhao, Guofeng Zhang, and collaborators (*INTACT*, 2026, `arXiv:2607.26056`, [GitHub](https://github.com/zju3dv/INTACT-JEPA), MIT; and *INTACT-Zero*, December 2026, `https://roboparty.github.io/INTACT-Zero/`, motivating Theorem 17's multi-task shared-actuator co-training and `Sim-to-Wild` table-color generalization benchmarks).
- **Hierarchical JEPA planning, Preplay, Round-Trip Check & Drift Diagnosis:** Wancong Zhang, Basile Terver, Michael G. Rabbat, Yann LeCun, and Randall Balestriero (*H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning*, 2026, `arXiv:2610.06805`), Yong Zhao et al. (*Zero-Shot Control from Latent World Models via Compiled Transition Memory* / `JEPA-CTS`, 2026, `arXiv:2612.09657`), Tal Oved and Lior Wolf (*Short Hops, Long Plans: Training-Free Long-Horizon Planning with JEPA World Models*, 2026, `arXiv:2612.11606`), Kai Lv, Heng Fan, and Xing-Ping Dong (*LeShell: Planning on the Gaussian Shell of LeWorldModel*, 2026, `arXiv:2612.27309`), and Zihan Jin, Shawn Li, Yuehan Qin, Defu Cao, and Yue Zhao (*Preplay*, 2026, `arXiv:2612.21260`) for hierarchical and graph-based latent planning; Huiyuan Tian, Chih-Yung Wen, and Shijian Li (*Round-Trip Check*, 2026, `arXiv:2611.27124`) and Belén Gotz and collaborators (*Detection Is Free, Diagnosis Is Not*, NeurIPS 2026 InterpScience Workshop, motivating `BlockSumRoundTripDriftTrigger` and `DriftDecision` encoder-vs-predictor decomposition).
- **Fast-JEPA, Drift-JEPA & community pedagogy:** Yao Zhang et al. (`arXiv:2611.25927`); Yuntian Gao (`arXiv:2606.26217`); Menghao Yin et al. (`arXiv:2612.22331`); `@paradite_` for the 0%-to-100% visual JEPA pipeline taxonomy.
- **Conditional Flow Matching, Action-Grounded World Models (`CALI`) & Orthogonal Procrustes Alignment (`v0.6.0`):** Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le (*Flow Matching for Generative Modeling*, ICLR 2023, [`arXiv:2210.02747`](https://arxiv.org/abs/2210.02747)); Xingchao Liu, Chengyue Gong, and Qiang Liu (*Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*, ICLR 2023, [`arXiv:2209.03003`](https://arxiv.org/abs/2209.03003)); Jing Li and Zi-Ying Song (*Invariance Is Not Enough: Action-Grounding for Distractor-Robust Planning with JEPA World Models* / `CALI`, 2026, `arXiv:2612.07779`); Peter H. Schönemann (*A Generalized Solution of the Orthogonal Procrustes Problem*, Psychometrika 1966).
- **Intrinsic Curiosity, Quasimetric / Entropy Exploration (`IE-JEPA`, `QCG`, `ExpJEPA`) & Coherent MPC (`v0.7.0`):** Deepak Pathak, Pulkit Agrawal, Alexei A. Efros, and Trevor Darrell (*Curiosity-driven Exploration by Self-supervised Prediction* / `ICM`, ICML 2017, [`arXiv:1705.05363`](https://arxiv.org/abs/1705.05363)); Yuri Burda, Harrison Edwards, Amos Storkey, and Oleg Klimov (*Exploration by Random Network Distillation* / `RND` & Noisy-TV formulation, ICLR 2019, [`arXiv:1810.12894`](https://arxiv.org/abs/1810.12894)); Pranav Shyam, Wojciech Jaśkowski, and Faustino Gomez (*Model-Based Active Exploration* / `MAX`, ICML 2019, [`arXiv:1810.12162`](https://arxiv.org/abs/1810.12162)); Ramanan Sekar, Oleh Rybkin, Kostas Daniilidis, Pieter Abbeel, Danijar Hafner, and Deepak Pathak (*Planning to Explore via Self-Supervised World Models* / `Plan2Explore`, ICML 2020, [`arXiv:2005.05960`](https://arxiv.org/abs/2005.05960)); Anthony Kobanda and Waris Radji (*Intrinsic-Energy Joint Embedding Predictive Architectures Induce Quasimetric Spaces* / `IE-JEPA`, 2026, `arXiv:2602.12245`); Yuan-Peng He et al. (*QCG: Calibrated Directed Geometry for Planning with Visual World Models*, 2026, `arXiv:2612.09709`); Zheyuan Zhang (*ExpJEPA*, 2026); Cristina Pinneri, Shambhuraj Sawant, Sebastian Blaes, Jan Achterhold, Joerg Stueckler, Michal Rolinek, and Georg Martius (*iCEM*, CoRL 2020, [`arXiv:2008.06389`](https://arxiv.org/abs/2008.06389)).
- **Clean-Latent Flow (`JASPER`), Dual-Residual Action Grounding (`Res-JEPA`), Zero-Gradient Graph Adaptation (`Sphere-WM`), `LatentLab`, `OGBench` & `LIBERO` (`v1.6.0` to `v1.7.0`, Theorems 18 & 19):** Akash Karnatak, Abhishek Parmar, and Anurag Maurya (*JASPER*, Sentience Inc. Preprint, December 2026, [`https://sentience.run/jasper.pdf`](https://sentience.run/jasper.pdf), motivating `(1 - tau)^2` live-target clean-endpoint flow equivalence with noised-bridge stop-gradient); Cai et al. (*Res-JEPA*, December 2026, `arXiv:2612.30832`, motivating `DualResidualActionGrounder` `ORAG + PRAG` zero-privilege residual action grounding and `PRAGReflowActionDistiller`); William Muskus (*Sphere-WM*, December 2026, Zenodo [`doi:10.5281/zenodo.25522652`](https://doi.org/10.5281/zenodo.25522652), [GitHub](https://github.com/William-muskus/sphere-wm), MIT, motivating `HierarchicalGramianPlanner.sever_edge_on_surprise` zero-gradient online Voronoi graph surgery); Kris Gao (`05 · JEPA`, [`https://gxchris95.github.io/notes/05-jepa/`](https://gxchris95.github.io/notes/05-jepa/)); Weiyang Jin (`WayneJin0918/LatentLab`, [GitHub](https://github.com/WayneJin0918/LatentLab), Apache-2.0, 16-method Anti-Collapse Zoo and `LatentBench-Robo v2.0` 4-Lock evaluation suite); Seohong Park, Kevin Frans, Benjamin Eysenbach, and Sergey Levine (*OGBench: Benchmarking Offline Goal-Conditioned RL*, ICLR 2025, [`arXiv:2410.20092`](https://arxiv.org/abs/2410.20092), [GitHub](https://github.com/seohongpark/ogbench), MIT); and Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, and Peter Stone (*LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*, NeurIPS 2023, [`arXiv:2306.03310`](https://arxiv.org/abs/2306.03310), `robosuite`).
- **Kalman Minimal-Realization Duality, Random-Matrix Wishart / Wachter Thresholds, Hugging Face `LeRobot` & Bimanual `ALOHA` (`v0.8.0` to `v1.0.0`):** Rudolf E. Kalman (*On the General Theory of Control Systems*, 1st IFAC World Congress 1960, motivating Theorem 12's Controllability-Observability minimal-realization duality `KalmanMinimalGramReg`); Kenneth W. Wachter (*The Limiting Empirical Measure of Multiple Discriminant Ratios*, Annals of Statistics 1980) and Vladimir A. Marchenko & Leonid A. Pastur (*Distribution of Eigenvalues for Some Sets of Random Matrices*, Mat. Sb. 1967, motivating Theorems 11 & 12's `infer_controllable_subspace` and `infer_kalman_task_subspace` random-matrix noise edges); Rémi Cadene, Simon Alibert, Alexander Soare, Quentin Gallouédec, Adil Zouitine, Steven Palma, Pepijn Kooijmans, Michel Aractingi, Mustafa Shukor, Dana Aubakirova, Martino Russi, Francesco Capuano, Caroline Pascal, Jade Choghari, Jess Moss, and Thomas Wolf (*LeRobot: State-of-the-art Machine Learning for Real-World Robotics in PyTorch*, Hugging Face 2024-2026, [GitHub](https://github.com/huggingface/lerobot), Apache-2.0, `MIT` datasets `lerobot/pusht_image` and `lerobot/aloha_sim_insertion_human_image`); Tony Z. Zhao, Vikash Kumar, Sergey Levine, and Chelsea Finn (*Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* / `ALOHA`, RSS 2023, [`arXiv:2304.13705`](https://arxiv.org/abs/2304.13705)).

## Citation

If you use `jepa-gramreg`, `Balanced-GramReg`, `SupplyCoupledBalancedGramReg`, `KalmanMinimalGramReg`, `ContactTransitiveGramReg`, `BlockSumRoundTripDriftTrigger`, `Atlas-GramReg`, `PretrainedViTGramRegAdapter`, `GramianSubspaceFlowPredictor`, `GramianCuriosityExplorer`, `infer_controllable_subspace`, `infer_kalman_task_subspace`, `infer_contact_transitive_subspace`, or `LeRobotGramRegWorldModel` in academic or industrial work, cite:

```bibtex
@misc{boissiere2026contacttransitivejepa,
  title        = {Contact-Transitive, Multi-Camera Occlusion, Complementary 3D Stereo, and Multi-Task Sim-to-Wild Minimal-Realization World Models: Escaping Background Collapse, Symmetric Bifurcations, Noisy-TV Traps, Ego-Shadows, and Camera Blackouts in JEPAs},
  author       = {Boissiere, Manuel},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25671488},
  url          = {https://zenodo.org/records/25671488}
}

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
