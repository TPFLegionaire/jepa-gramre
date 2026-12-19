# Zenodo Paper 2 deposit, PyPI Trusted Publisher setup, and upstream showcase kit (`jepa-gramreg v1.0.0`)

All copy below is ready to paste directly (zero em dashes or en dashes, exact 5-seed RTX 3090 metrics, and audited Lean 4.36.0 proof counts).

---

## 1. Line-by-line Zenodo form for Paper 2 (`v1.0.0` technical report)

Upload these files to your new Zenodo upload (or as a new linked record alongside Paper 1 `10.5281/zenodo.25316851`):
1. `docs/papers/Boissiere_2026_Kalman_Minimal_Realization_JEPA_v1.pdf` (set as primary preview file)
2. `dist/jepa_gramreg-1.0.1-py3-none-any.whl`
3. `dist/jepa_gramreg-1.0.1.tar.gz`

Fill the Zenodo metadata fields as follows:

- **Resource type:** `Publication` -> `Preprint` (or `Technical note`)
- **Digital Object Identifier:** Select `No, I need one` (Zenodo will mint a fresh DOI for Paper 2)
- **Publication date:** `2026-12-19`
- **Title:**
  `Kalman Minimal-Realization World Models: Escaping Background Collapse, Symmetric Bifurcations, Noisy-TV Traps, and Pre-Contact Blindness in Action-Conditioned JEPAs`
- **Creators:**
  - Family name: `Boissiere`
  - Given names: `Manuel`
  - ORCID: `0009-0002-8942-9091`
  - Affiliation: `Independent Researcher`
- **Description / Abstract:**
  > Joint-Embedding Predictive Architectures (JEPAs) prevent representation collapse via isotropic covariance penalties (`VICReg`, `SIGReg`) that force unit variance across all `D` latent axes. Building on `Balanced-GramReg` (`10.5281/zenodo.25316851`), we show that scaling self-supervised world models to multi-room exploration, contact-rich manipulation, pretrained Vision Transformers (`DINOv2`/`DINOv3`), and multi-episode Hugging Face `LeRobot` robot-arm datasets exposes six additional failure modes: (1) slow-background global optima (`arXiv:2612.26987`) and multi-dimensional background variance dominance in `SIGReg + IDM` models; (2) spatial dilution of thin manipulators under `1x1 AvgPool` token readouts; (3) deterministic L2 midpoint collapse across symmetric contact bifurcations; (4) Noisy-TV addiction during online curiosity-driven data collection; (5) dependence on oracle controllable rank hints and drifting subspace visitation frames; and (6) pre-contact passive-object blindness, where resting tabletop targets (pegs, sockets, or blocks prior to gripper contact) have zero immediate motor derivative (`B_z = 0`) and are quenched alongside background clutter by pure Controllability-Gramian masking.
  >
  > We present `jepa-gramreg v1.0.0`, unifying 12 machine-checked Lean 4.36.0 theorems (`0 sorry`, `0` custom axioms) with modular MIT-licensed PyTorch layers. Across 5 seeds (`11, 23, 37, 53, 71`) on an NVIDIA RTX 3090: `SupplyCoupledBalancedGramReg` escapes the 10,000-background persistence trap (`53.4%` vs `0.64%` `LeWM` and `20.56%` `A2-JEPA`) and achieves `100.0%` `5/5`-seed 180-degree RGB swing-up; `DINOv2ControlAdapter` lifts 3D MuJoCo `reacher-easy` shifted-background reach `5.0x` over `SIGReg` (`25.0%` vs `5.0%`); `GramianSubspaceFlowPredictor` resolves bimodal `PushT` docking (`45.1%` vs `15.5%` deterministic L2 IoU, `0.00000` nullspace noise); `GramianCuriosityExplorer` reaches `96.2% +/- 5.0%` shifted-background visual arena goals vs `32.5%` ambient curiosity (`92.2%` vs `1.7%` with `subspace_dim=None` auto-rank); `LeRobotGramRegWorldModel` cuts background nuisance `12.2x` below a matched `Spotlight + SIGReg` ablation on real recorded `lerobot/pusht_image` (`2.0%` vs `24.3%`, `67.1%` vs `3.8%` `LeWM` Top-1) and `9.3x` below `LeWM` on 14-DoF bimanual `ALOHA` (`22.8%` vs `6.1%` Top-1); and `KalmanMinimalGramReg` (`W_H + O_H` duality) recovers exact `2 + 4 = 6` task rank across all 5 seeds on pre-contact 2-stage Pick-and-Insert (`76.0% +/- 22.6%` vs `0.4%` pure `W_H` and `11.8%` `SIGReg + IDM`, `1.2%` vs `91.8%` background nuisance) while reaching `41.2% +/- 6.0%` closed-loop `DINOv2` `PushT` polygon IoU (vs `31.3%` `Spotlight + SIGReg`, `20.5%` `LeWM`, and `46.1%` 1-step pusher-only `W_H`, lifting resting block subspace `R2` from `-0.030` to `+0.258` at `4.8%` vs `42.8%` and `99.4%` shifted-room nuisance).
- **Version:** `1.0.1`
- **Language:** `English`
- **License:** `MIT License`
- **Keywords / Subjects (add one per tag):**
  `JEPA`, `World Models`, `Optimal Control`, `Kalman Minimal Realization`, `Controllability Gramian`, `Flow Matching`, `Intrinsic Curiosity`, `LeRobot`, `DINOv2`, `Lean 4`
- **Related works / Identifiers:**
  1. Relation: `Continues` | Identifier: `10.5281/zenodo.25316851` | Resource type: `Publication / Preprint`
  2. Relation: `Is supplemented by` | Identifier: `https://github.com/TPFLegionaire/jepa-gramre/tree/v1.0.1` | Resource type: `Software`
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

### A. X (Twitter) launch thread

**Post 1:**
`jepa-gramreg v1.0.1` is live (MIT, 46 tests, 12 Lean 4.36.0 theorems with `0 sorry`, live HF Space, and 1-click Colab).

We hit a real physical boundary when testing pure Controllability-Gramian JEPAs on manipulation: before your gripper touches a resting peg on a table, wiggling the motors does not move the peg (`B_z = 0`), so pure motor-controllability masking erases the target object.

Code + Paper 2 PDF: https://github.com/TPFLegionaire/jepa-gramre/releases/tag/v1.0.1
Live Space: https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg

*(Attach `card13_v10_kalman_minimal_realization.png` and `card13_v10_closedloop_pusht.gif`)*

**Post 2:**
The fix comes straight from Rudolf Kalman's 1960 minimal-realization duality (formalized as Lean 4 Theorem 12):

1. Keep motor-actuated directions via the studentized Controllability Gramian (`W_H`).
2. Rescue pre-contact passive manipulands in `U_ctrl^perp` whose canonical correlation with policy and contact innovations clears the Wachter / Marchenko-Pastur random-matrix noise edge (`O_H`).
3. Quench only the true distractor intersection `ker W_H n ker O_H`.

**Post 3:**
Across 5 seeds (`11, 23, 37, 53, 71`) on an RTX 3090:
- `16D` 2-stage pre-contact Pick & Insert (`B_obj = 0`): `KalmanMinimalGramReg` recovers exact `2 + 4 = 6` task rank on `5/5` seeds, lifting shifted-BG reach from `0.4%` (pure `W_H`) and `11.8%` (`SIGReg + IDM`) to `76.0% +/- 22.6%` (`[65, 100, 88, 90, 37]`, `1.2%` vs `91.8%` background nuisance).
- Real recorded Hugging Face `LeRobot` (`lerobot/pusht_image` & 14-DoF bimanual `ALOHA`): `67.1%` vs `3.8%` `LeWM` Top-1 (`2.0%` vs `24.3%` `Spotlight+SIGReg` nuisance) and `22.8%` vs `6.1%` 14-DoF Top-1.
- Closed-loop `DINOv2-S/14` `PushT` CEM rollouts: `41.2% +/- 6.0%` vs `31.3%` `Spotlight+SIGReg` and `20.5%` `LeWM` IoU (`46.1%` on 1-step pusher-only `W_H`, lifting resting block subspace `R2` from `-0.030` to `+0.258` at `4.8%` vs `42.8%` shifted-room nuisance).

**Post 4:**
Try the 30-second Colab quickstart directly in your browser:
https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb

Built on the open ecosystems of Meta `DINOv2` & `eb_jepa`, `lejepa` / `stable-worldmodel`, `SADL`, `360-JEPA`, `why-jepa-can-fail`, and Hugging Face `LeRobot`. Feedback and hard edge cases welcome!

### B. LinkedIn post

I am excited to release `jepa-gramreg v1.0.0` along with our 7-page technical preprint, live Hugging Face Space, and 1-click Google Colab notebook.

When we tested our `v0.9.0` Controllability-Gramian world model on multi-stage robotic manipulation (`PushT` and 14-DoF bimanual `ALOHA` peg insertion from Hugging Face `LeRobot`), a clean ablation surfaced a classic control-theory boundary: before a robot gripper touches a resting peg or socket on a table, moving the arm joints moves the gripper, not the peg (`B_z = 0`). Filtering strictly by immediate motor controllability suppresses background clutter, but also blinds the policy to passive objects waiting to be grasped.

In `v1.0.0`, we close that gap using Rudolf Kalman's (1960) controllability-observability minimal-realization duality, backed by our 12th machine-checked Lean 4.36.0 theorem (`0 sorry`, `0` custom axioms):
- `KalmanMinimalGramReg` and `infer_kalman_task_subspace` combine studentized Controllability Gramian modes (`W_H`) with Wachter / Marchenko-Pastur canonical observability modes (`O_H`) in `U_ctrl^perp`, quenching only true `ker W_H n ker O_H` background distractions.
- Across 5 seeds on 2-stage pre-contact Pick-and-Insert under shifted clutter, `v1.0.1` discovers the exact `2 + 4 = 6` task rank on `5/5` seeds, lifting success from `0.4%` (pure `W_H`) and `11.8%` (`SIGReg + IDM`) to `76.0% +/- 22.6%` while cutting background nuisance `76.5x` (`1.2%` vs `91.8%`).
- Across real `DINOv2-S/14` camera benchmarks (`MuJoCo dm_control`, `pymunk PushT`, `lerobot/pusht_image`, and 14-DoF `ALOHA`), it pairs sub-patch spatial spotlight pooling with subspace flow matching (`v0.6`), Noisy-TV-immune online curiosity (`v0.7`), and zero-hint auto-rank discovery (`v0.8`).

GitHub v1.0.1 Release & Paper 2 PDF: https://github.com/TPFLegionaire/jepa-gramre/releases/tag/v1.0.1
Interactive Hugging Face Space: https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg
Foundation Zenodo Paper 1: https://doi.org/10.5281/zenodo.25316851

---

## 4. Upstream ecosystem Discussion / PR showcase templates

### A. For `huggingface/lerobot` (GitHub Discussion -> Show and Tell)

**Title:** `[Community Plugin] jepa-gramreg v1.0.0: Kalman Minimal-Realization JEPA World Models & Subspace Flow for LeRobot Datasets`

**Body:**
Hi `LeRobot` team and community,

Sharing a standalone MIT-licensed PyTorch plugin (`jepa-gramreg v1.0.0`) that provides action-conditioned JEPA world-model regularization, episode-boundary transition extraction, and visual Latent-MPC / CEM planning directly on `LeRobotDataset` dictionary batches (`observation.image`, `observation.images.*`, `action`, `episode_index`, `next.done`):

- **Repository & v1.0.0 Release:** https://github.com/TPFLegionaire/jepa-gramre/releases/tag/v1.0.0
- **Live Gradio Space:** https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg
- **30s Colab Quickstart:** https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb

**What it addresses on `LeRobot` camera datasets:**
1. `extract_lerobot_transition_batch` drops cross-episode `episode_index` and `next.done` reset jumps across `delta_timestamps` 5D windows or contiguous 4D episode shards.
2. `LeRobotActionNormalizer` persists unit statistics (`[12..510]` pixels in `lerobot/pusht_image` vs `[-1.5, 1.5]` radians in `lerobot/aloha_*`) inside `state_dict`.
3. `KalmanMinimalGramReg` + `DINOv2ControlAdapter` replace `1x1 AvgPool + isotropic SIGReg` with sub-patch keypoint spotlight pooling and Kalman controllability-observability covariance shaping (`min_var_per_ctrl_dim=0.85` for 14-DoF bimanual arms).

**5-seed results on held-out human episodes under shifted goal backgrounds:**
- `lerobot/pusht_image` (160 train / 45 held-out test episodes): `67.1%` vs `3.8%` (`AvgPool + SIGReg`) Latent-MPC Top-1 action retrieval (`Action R2 = +0.951 +/- 0.005`), cutting paired-frame background nuisance `12.2x` below a matched `Spotlight + SIGReg + IDM` ablation (`2.0%` vs `24.3%`).
- `lerobot/aloha_sim_insertion_human_image` (14-DoF bimanual peg insertion): `22.8%` vs `6.1%` (`AvgPool + SIGReg`) Top-1 (`Action R2 = +0.505` vs `-0.633`), `7.6%` vs `70.7%` background nuisance, auto-discovering controllable rank `[17, 14, 13, 16, 15]` with `subspace_dim=None`.

Happy to contribute an example script or benchmark wrapper if useful to anyone experimenting with JEPA world models on `LeRobot`!

### B. For `galilai-group/stable-worldmodel` or `galilai-group/lejepa` (GitHub Discussion / Issue Showcase)

**Title:** `Drop-in Controllability-Observability Gramian Regularizer, Auto-Rank Subspace Flow, and Noisy-TV Curiosity for Action-Conditioned JEPAs (jepa-gramreg v1.0.0)`

**Body:**
Hi team,

Thank you for open-sourcing `lejepa`, `le-wm`, and `stable-worldmodel` - they inspired a focused open-source extension we just released at `v1.0.0` (`MIT` license, `torch` + `numpy` core, 12 kernel-checked Lean 4.36.0 theorems with `0 sorry`):

- **GitHub:** https://github.com/TPFLegionaire/jepa-gramre
- **Live HF Space:** https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg
- **Zenodo Preprint #1:** https://doi.org/10.5281/zenodo.25316851 (plus 7-page `v1.0.0` Paper #2 PDF attached to the GitHub release)

`LeJEPAGramRegLoss`, `SupplyCoupledBalancedGramReg`, and `KalmanMinimalGramReg` act as drop-in replacements for isotropic covariance regularization in action-conditioned control pipelines where camera frames carry `>85%` dynamic background distractors, symmetric contact bifurcations (`PushT`), or high-entropy Noisy-TV regions:

- **Persistent + fast background escape (`D = 16`, 5 seeds):** `53.4%` vs `0.64%` (`Pred + SIGReg`) and `20.56%` (`Pred + SIGReg + IDM`) shifted-background stabilization (`4.7%` vs `89.6%` nuisance variance).
- **Zero-hint auto-rank subspace flow & curiosity (`subspace_dim=None`, Marchenko-Pastur SNR Gramian):** `45.1%` vs `15.5%` deterministic L2 IoU on symmetric Dual-Dock `PushT` (`0.00000` nullspace diffusion spread) and `96.2% +/- 5.0%` vs `32.5%` ambient curiosity on a `DINOv2-S/14` visual Noisy-TV arena.
- **Pre-contact passive objects (`KalmanMinimalGramReg`, `W_H + O_H`):** `76.0% +/- 22.6%` vs `0.4%` (pure `W_H`) and `11.8%` (`SIGReg + IDM`) on 2-stage pre-contact Pick-and-Insert (`1.2%` vs `91.8%` background nuisance).

Sharing in case any of the diagnostics (`conditional_action_variance_diagnostic`, `temporal_variance_fraction`, `infer_kalman_task_subspace`) or benchmarks are useful for `stable-worldmodel` evaluations!
