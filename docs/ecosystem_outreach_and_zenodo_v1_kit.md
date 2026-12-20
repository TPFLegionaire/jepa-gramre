# Zenodo Paper 2 deposit, PyPI Trusted Publisher setup, and upstream showcase kit (`jepa-gramreg v1.1.0`)

All copy below is ready to paste directly (zero em dashes or en dashes, exact 5-seed RTX 3090 metrics, verified December 2026 citations, and audited Lean 4.36.0 proof counts).

---

## 1. Line-by-line Zenodo form for Paper 2 (`v1.1.0` 10-page technical report)

Upload these files to your new Zenodo upload (or as a new linked record alongside Paper 1 `10.5281/zenodo.25316851`):
1. `docs/papers/Boissiere_2026_Kalman_Minimal_Realization_JEPA_v1.pdf` (set as primary preview file)
2. `dist/jepa_gramreg-1.1.0-py3-none-any.whl`
3. `dist/jepa_gramreg-1.1.0.tar.gz`

Fill the Zenodo metadata fields as follows:

- **Resource type:** `Publication` -> `Preprint` (or `Technical note`)
- **Digital Object Identifier:** Select `No, I need one` (Zenodo will mint a fresh DOI for Paper 2)
- **Publication date:** `2026-12-20`
- **Title:**
  `Contact-Transitive and Kalman Minimal-Realization World Models: Escaping Background Collapse, Symmetric Bifurcations, Noisy-TV Traps, Pre-Contact Blindness, and Ego-Shadow Illusions in JEPAs`
- **Creators:**
  - Family name: `Boissiere`
  - Given names: `Manuel`
  - ORCID: `0009-0002-8942-9091`
  - Affiliation: `Independent Researcher`
- **Description / Abstract:**
  > Joint-Embedding Predictive Architectures (JEPAs) prevent representation collapse via isotropic covariance penalties (`VICReg`, `SIGReg`) that force unit variance across all `D` latent axes. Building on `Balanced-GramReg` (`10.5281/zenodo.25316851`), we show that scaling self-supervised world models to multi-room exploration, contact-rich manipulation, pretrained Vision Transformers (`DINOv2`/`DINOv3`), Hugging Face `LeRobot` datasets, and reward-free random play exposes seven additional failure modes: (1) slow-background global optima (`arXiv:2612.26987`) and multi-dimensional background dominance in `SIGReg + IDM` models; (2) spatial dilution of thin manipulators under `1x1 AvgPool` token readouts; (3) deterministic L2 midpoint collapse across symmetric contact bifurcations; (4) Noisy-TV addiction during online curiosity-driven data collection; (5) dependence on oracle controllable rank hints; (6) pre-contact passive-object blindness (`B_z = 0` prior to grasp); and (7) reward-free random-play object blindness and holonomic ego-shadow illusions, where passive objects bumped on only 5-17% of undirected play steps lack policy observability (`O_H = 0`) while curved overhead-lamp cast shadows move on 100% of motor steps and reverse under shifted illumination.
  >
  > We present `jepa-gramreg v1.1.0`, unifying 13 machine-checked Lean 4.36.0 theorems (`0 sorry`, `0` custom axioms) with modular MIT-licensed PyTorch layers. Across 5 seeds (`11, 23, 37, 53, 71`) on an NVIDIA RTX 3090: `SupplyCoupledBalancedGramReg` escapes the 10,000-background persistence trap (`53.4%` vs `0.64%` `LeWM` and `20.56%` `A2-JEPA`) and achieves `100.0%` `5/5`-seed 180-degree RGB swing-up; `DINOv2ControlAdapter` lifts 3D MuJoCo `reacher-easy` shifted-background reach `5.0x` over `SIGReg` (`25.0%` vs `5.0%`); `GramianSubspaceFlowPredictor` resolves bimodal `PushT` docking (`45.1%` vs `15.5%` deterministic L2 IoU, `0.00000` nullspace noise); `GramianCuriosityExplorer` reaches `96.2% +/- 5.0%` shifted-background visual arena goals vs `32.5%` ambient curiosity (`92.2%` vs `1.7%` with `subspace_dim=None` auto-rank); `LeRobotGramRegWorldModel` cuts background nuisance `12.2x` below a matched `Spotlight + SIGReg` ablation on real recorded `lerobot/pusht_image` (`2.0%` vs `24.3%`, `67.1%` vs `3.8%` `LeWM` Top-1); `KalmanMinimalGramReg` (`W_H + O_H` duality) recovers exact `2 + 4 = 6` task rank on goal-directed pre-contact Pick-and-Insert (`76.0%` vs `0.4%` pure `W_H`); and `ContactTransitiveGramReg` (`CTC-JEPA`, Theorem 13) outperforms 8 contemporary JEPA families (`LeWM`, `SADL`, `MotionJEPA`, `LpWM`, `Slow SVReg`, `SMWM`, `CF-JEPA`, and `v1.0.1`) on 100% reward-free random play, reaching `83.0% +/- 18.1%` 2-object sequential reach under flipped lighting (vs `0.0%-0.6%` across all 8 baselines, passive-object `R2 = 0.994`, flipped-lamp arm `R2 = 0.988`, `0.5%` nuisance) and leading off-axis `DINOv2-S/14` random-play closed-loop `PushT` (`24.6% +/- 4.2%` IoU, resting T-block `R2 = 0.865`, `7.2x` `v1.0.1`).
- **Version:** `1.1.0`
- **Language:** `English`
- **License:** `MIT License`
- **Keywords / Subjects (add one per tag):**
  `JEPA`, `World Models`, `Optimal Control`, `Contact-Transitive Controllability`, `Kalman Minimal Realization`, `Controllability Gramian`, `Flow Matching`, `Intrinsic Curiosity`, `LeRobot`, `DINOv2`, `Lean 4`
- **Related works / Identifiers:**
  1. Relation: `Continues` | Identifier: `10.5281/zenodo.25316851` | Resource type: `Publication / Preprint`
  2. Relation: `Is supplemented by` | Identifier: `https://github.com/TPFLegionaire/jepa-gramre/tree/v1.1.0` | Resource type: `Software`
  3. Relation: `Is supplemented by` | Identifier: `https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg` | Resource type: `Interactive resource`

---

## 2. 60-second PyPI Trusted Publisher activation (`pip install jepa-gramreg`)

The repository ships `.github/workflows/publish-pypi.yml` configured for passwordless OpenID Connect (OIDC) Trusted Publishing (zero long-lived API tokens stored in GitHub Secrets). To enable `pip install jepa-gramreg` on PyPI:

1. Log in to [pypi.org](https://pypi.org/) -> `Account settings` -> `Publishing` -> `Add a new pending publisher`.
2. Enter:
   - **PyPI Project Name:** `jepa-gramreg`
   - **Owner:** `TPFLegionaire`
   - **Repository name:** `jepa-gramre`
   - **Workflow name:** `publish-pypi.yml`
   - **Environment name:** `pypi`
3. Click `Add`, then open `https://github.com/TPFLegionaire/jepa-gramre/actions/workflows/publish-pypi.yml` and click `Run workflow` to publish immediately. (Optional: set repository Actions variable `PYPI_OIDC_CONFIGURED=true` under `Settings -> Secrets and variables -> Actions -> Variables` so future GitHub Releases also trigger PyPI publishing automatically.)

---

## 3. Ready-to-post social launch copy (X, LinkedIn, and Hugging Face)

### A. X (Twitter) algorithm-safe 2-post launch thread (zero links in Post 1)

**Post 1** *(Attach native video `x_post1_v11_ctc_random_play_pusht.mp4` or `card14_v11_contact_transitive_9way.png`, zero outbound URLs in Post 1)*:
We benchmarked 9 contemporary 2026 JEPA world-model regularizers (`LeWM`, `SADL`, `MotionJEPA`, `LpWM`, `Slow SVReg`, `SMWM`, `CF-JEPA`, Kalman `v1.0.1`, and our new `v1.1.0` `CTC-JEPA`) on a single brutal test:

100% reward-free undirected random play (zero expert goal demos, ~5-17% accidental object bumps) in a room with 25x-variance slow wallpaper, a bursty Noisy-TV, and an overhead lamp casting a curved arm shadow that flips direction at test time.

Every existing family hit a wall (`0.0%` to `0.6%` 2-object sequential reach):
- `LeWM`, `SADL`, `Slow SVReg`, `LpWM` memorized the slow wallpaper.
- Pure IDM / controllable factorization (`SMWM`, `CF-JEPA`) and pre-contact Kalman (`v1.0.1`) erased the resting objects (`O_H = 0` in random play) and locked onto the arm's cast shadow, driving backwards when the lamp flipped.

`ContactTransitiveGramReg` (`CTC-JEPA`, Lean 4 Theorem 13, `0 sorry`) prunes memoryless holonomic shadows via Hankel independent-state unmixing and rescues sparse-contact passive objects via Fisher-Wachter Newtonian impulse transitivity:
- `16D -> 8D` O(16) random play + flipped lamp: `83.0% +/- 18.1%` 2-object reach (vs `0.0%-0.6%` across all 8 baselines, passive-object `R2 = 0.994`, flipped-lamp arm `R2 = 0.988`, `0.5%` nuisance).
- Pretrained Meta `DINOv2-S/14` random-play closed-loop `PushT`: `#1` of 9 in Shapely IoU (`24.6%`), resting T-block `R2` (`0.865`, `7.2x` `v1.0.1`), and lowest nuisance (`42.4%`).

MIT code, 10-page preprint, live Space, and 1-click Colab in the reply below.

**Post 2 (immediate self-reply with links):**
Open-source release (`jepa-gramreg v1.1.0`, MIT, 56 unit tests, 13 Lean 4.36.0 theorems with `0 sorry`):
- Paper 2 Preprint (Zenodo DOI): https://doi.org/10.5281/zenodo.25464878
- GitHub + 10-page Paper 2 PDF: https://github.com/TPFLegionaire/jepa-gramre/releases/tag/v1.1.0
- Live Hugging Face Space: https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg
- Visual Google Colab Quickstart (~10s on CPU): https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb
- Foundation Paper 1 (Zenodo DOI): https://doi.org/10.5281/zenodo.25316851

### B. LinkedIn post

I am excited to release `jepa-gramreg v1.1.0` along with our updated 10-page technical preprint, live Hugging Face Space, and visual Google Colab notebook.

Before publishing Paper 2, we ran a systematic 215-paper 2025-2026 citation audit across the latest JEPA world-model preprints (`SMWM`, `CF-JEPA`, `Hamiltonian JEPA`, `LpWM`, `Slow SVReg`, `MotionJEPA`, `PolarReg`, `SADL`, `CALI`, `why-jepa-can-fail`) and asked one question: what happens when a robot collects 100% reward-free random play (no human demonstrator aiming at a target) under high-variance room clutter and overhead lighting that casts a moving arm shadow?

In a 5-seed, 9-method head-to-head benchmark on an RTX 3090, all 8 existing baselines scored `0.0%` to `0.6%` on 2-object sequential reach when room lighting flipped: variance-floor and slowness models memorized the wallpaper, while pure 1-step inverse-dynamics models (`SMWM`, `CF-JEPA`) and our own `v1.0.1` pre-contact Kalman filter erased passive objects bumped on only ~5% of steps and mistook the arm's cast shadow for the arm itself.

In `v1.1.0`, we introduce Contact-Transitive Controllability (`ContactTransitiveGramReg` / `CTC-JEPA`), backed by our 13th machine-checked Lean 4.36.0 theorem (`0 sorry`, `0` custom axioms):
- Prunes memoryless nonlinear cast shadows and wrist-camera glare via multi-step Hankel state-memory unmixing and precision-dual oblique normal-equation preconditioning.
- Rescues passive physical objects from sparse undirected collisions via a Fisher-Wachter contact-to-free innovation ratio paired with causal actuator impulse alignment, while rejecting bursty Noisy-TVs and slow wallpaper.
- Lifts `16D -> 8D` random-play 2-object sequential reach under flipped lighting from `0.0%-0.6%` across 8 baselines to `83.0% +/- 18.1%` (`Obj R2 = 0.994`, `Arm R2 = 0.988`, `0.5%` nuisance, exact `2 + 4 = 6` world rank on `5/5` seeds) and ranks `#1` of all 9 methods on `DINOv2-S/14` random-play closed-loop `PushT` (`24.6%` IoU, resting T-block `R2 = 0.865`, `7.2x` `v1.0.1`).

Paper 2 Zenodo Preprint DOI: https://doi.org/10.5281/zenodo.25464878
GitHub v1.1.0 Release & 10-page Preprint PDF: https://github.com/TPFLegionaire/jepa-gramre/releases/tag/v1.1.0
Interactive Hugging Face Space: https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg
Visual Google Colab Quickstart: https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb
Foundation Zenodo Paper 1: https://doi.org/10.5281/zenodo.25316851

---

## 4. Upstream ecosystem Discussion / PR showcase templates

### A. For `huggingface/lerobot` (GitHub Discussion -> Show and Tell)

**Title:** `[Community Plugin] jepa-gramreg v1.1.0: Contact-Transitive & Kalman Minimal-Realization JEPA World Models for LeRobot Datasets`

**Body:**
Hi `LeRobot` team and community,

Sharing a standalone MIT-licensed PyTorch plugin (`jepa-gramreg v1.1.0`, 56 tests, 13 Lean 4.36.0 theorems) providing action-conditioned JEPA world-model regularization, episode-boundary transition extraction, reward-free random-play object discovery (`use_contact_transitive=True`), and visual Latent-MPC / CEM planning directly on `LeRobotDataset` batches:

- **Paper 2 Preprint (Zenodo DOI):** https://doi.org/10.5281/zenodo.25464878
- **Repository & v1.1.0 Release:** https://github.com/TPFLegionaire/jepa-gramre/releases/tag/v1.1.0
- **Live Gradio Space:** https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg
- **10s Visual Colab Quickstart:** https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb

**Highlights across 5 seeds:**
- `lerobot/pusht_image` (160 train / 45 held-out test episodes): `67.1%` vs `3.8%` (`AvgPool + SIGReg`) Latent-MPC Top-1 action retrieval (`Action R2 = +0.951 +/- 0.005`), cutting paired-frame background nuisance `12.2x` below a matched `Spotlight + SIGReg + IDM` ablation (`2.0%` vs `24.3%`).
- `lerobot/aloha_sim_insertion_human_image` (14-DoF bimanual peg insertion): `22.8%` vs `6.1%` (`AvgPool + SIGReg`) Top-1 (`Action R2 = +0.505` vs `-0.633`), `7.6%` vs `70.7%` background nuisance, auto-discovering controllable rank `[17, 14, 13, 16, 15]` with `subspace_dim=None`.
- Reward-free random-play `DINOv2-S/14` closed-loop `PushT` (9-way benchmark against `LeWM`, `SADL`, `MotionJEPA`, `LpWM`, `Slow SVReg`, `SMWM`, `CF-JEPA`, `v1.0.1`): `CTC-JEPA` lifts resting T-block subspace `R2` `7.2x` (`0.865` vs `0.120`) and cuts shifted-room + flipped-lamp nuisance to `#1` lowest (`42.4%`).

### B. For `galilai-group/stable-worldmodel` or `galilai-group/lejepa` (GitHub Discussion / Issue Showcase)

**Title:** `9-Way Random-Play Benchmark + Contact-Transitive & Kalman Gramian Regularizers for Action-Conditioned JEPAs (jepa-gramreg v1.1.0)`

**Body:**
Hi team,

Thank you for open-sourcing `lejepa`, `le-wm`, `stable-worldmodel`, and your 2026 identifiability and sensorimotor papers (`SMWM` `arXiv:2606.20104`, `LpWM` `arXiv:2608.22764`, `Task Priors` `arXiv:2507.09871`). Building directly on your ecosystem, we released `jepa-gramreg v1.1.0` (`MIT` license, `torch` + `numpy` core, 13 kernel-checked Lean 4.36.0 theorems with `0 sorry`):

- **Paper 2 Preprint (Zenodo DOI):** https://doi.org/10.5281/zenodo.25464878
- **GitHub & 10-page Preprint:** https://github.com/TPFLegionaire/jepa-gramre/releases/tag/v1.1.0
- **Live HF Space:** https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg
- **Visual Colab Quickstart:** https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb

In `v1.1.0`, we benchmarked `LeWM` (`SIGReg`), `SADL`, `MotionJEPA` (`DISReg`), `LpWM` (`RDMReg`), `Slow SVReg`, `SMWM` (pure IDM), `CF-JEPA`, `KalmanMinimalGramReg` (`W_H + O_H`), and our new `ContactTransitiveGramReg` (`CTC-JEPA`) across 5 seeds on 100% reward-free random play with `25x`-variance slow wallpaper, a bursty Noisy-TV, and an overhead lamp casting a nonlinear arm shadow:
- **`16D -> 8D` O(16) random play (~5% sparse collisions + flipped lamp):** `CTC-JEPA` prunes the 2D holonomic ego-shadow via Hankel state-memory unmixing and rescues both 2D passive blocks via Fisher-Wachter contact-to-free innovation ratios (`83.0% +/- 18.1%` 2-object reach vs `0.0%-0.6%` across all 8 baselines, passive-object `R2 = 0.994`, flipped-lamp arm `R2 = 0.988`, `0.5%` nuisance).
- **`DINOv2-S/14` random-play closed-loop `PushT` (16.3% random contacts):** `CTC-JEPA` leads all 9 methods in Shapely IoU (`24.6% +/- 4.2%`), resting T-block subspace `R2` (`0.865` vs `0.447` `SMWM` and `0.075` `LeWM`), and lowest shifted-room + flipped-lamp nuisance (`42.4%`).

Sharing in case `ContactTransitiveGramReg`, `KalmanMinimalGramReg`, `GramianSubspaceFlowPredictor`, or `GramianCuriosityExplorer` are useful plug-in baselines for `stable-worldmodel` / `stable-pretraining`!
