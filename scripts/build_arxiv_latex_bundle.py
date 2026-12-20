"""Deterministic arXiv LaTeX Source Bundle Builder (`jepa-gramreg v1.1.0`).

Generates a flat-root `.zip` archive (`docs/papers/Boissiere_2026_Kalman_JEPA_arXiv_Source.zip`)
containing `main.tex` (standard TeX Live 2025/2026 `article` class with zero external `.sty` files
and inline `thebibliography` so arXiv's server requires no BibTeX `.bbl` step) plus all 7 PNG
benchmark figures in the root directory per arXiv `cs.LG` / `cs.RO` submission rules.
"""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
OUT_ZIP = REPO_ROOT / "docs" / "papers" / "Boissiere_2026_Kalman_JEPA_arXiv_Source.zip"


def _load_json(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def _tex_escape_code(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def build_main_tex() -> str:
    v04 = _load_json("v04_benchmark_results.json")
    v05 = _load_json("v05_dinov2_benchmark_results.json")
    v06 = _load_json("v06_subspace_flow_results.json")
    v07 = _load_json("v07_gramian_curiosity_results.json")
    v09 = _load_json("v09_lerobot_benchmark_results.json")
    v10 = _load_json("v10_kalman_benchmark_results.json")
    v11 = _load_json("v11_contact_transitive_results.json")

    b04a = v04["benchmark_a_chen_slow_fast_escape_d16"]
    b04b = v04["benchmark_b_5seed_180_rgb_swingup"]
    b04c = v04["benchmark_c_pretrained_vit_micro_adapter"]

    b05_cp = v05["dm_control_cartpole_balance"]
    b05_rc = v05["dm_control_reacher_easy"]
    b05_pt = v05["pymunk_pusht_rigid_body"]

    b06a = v06["benchmark_a_16d_wedge_bifurcation_corridor"]
    b06b = v06["benchmark_b_dinov2_dualdock_pusht"]

    b07a = v07["benchmark_a_16d_noisy_tv_exploration"]
    b07b = v07["benchmark_b_dinov2_visual_arena_curiosity"]

    b09a = v09["benchmark_a_lerobot_pusht_image"]
    b09b = v09["benchmark_b_lerobot_aloha_14dof_insertion"]

    b10a = v10["benchmark_a_16d_precontact_2stage_pick_insert"]
    b10b = v10["benchmark_b_closedloop_lerobot_pusht"]

    b11a = v11["benchmark_a_16d_9way_random_play"]
    b11b = v11["benchmark_b_dinov2_random_play_pusht"]

    lean_rows = []
    for ln in (REPO_ROOT / "lean" / "declarations.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        if ln.strip():
            thm, fn, decl, axs = ln.split("\t")
            lean_rows.append(
                f"\\texttt{{{_tex_escape_code(thm)}}} & \\texttt{{lean/{_tex_escape_code(fn)}}} & "
                f"\\texttt{{{_tex_escape_code(decl)}}} & \\texttt{{{_tex_escape_code(axs)}}} \\\\"
            )
    lean_table_body = "\n".join(lean_rows)

    tex = rf"""\documentclass[10pt]{{article}}
\usepackage[a4paper,margin=18mm]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{array}}
\usepackage[hidelinks]{{hyperref}}
\usepackage{{url}}

\setlength{{\parskip}}{{4pt}}
\setlength{{\parindent}}{{0pt}}

\title{{\textbf{{Contact-Transitive and Kalman Minimal-Realization World Models: Escaping Background Collapse, Symmetric Bifurcations, Noisy-TV Traps, Pre-Contact Blindness, and Ego-Shadow Illusions in JEPAs}}}}

\author{{Manuel Boissiere\\
Independent Researcher, United Kingdom\\
ORCID: \href{{https://orcid.org/0009-0002-8942-9091}}{{0009-0002-8942-9091}}\\
\small Code \& Lean 4.36.0 Proofs: \url{{https://github.com/TPFLegionaire/jepa-gramre}}\\
\small Interactive Space: \url{{https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg}}\\
\small Visual Colab: \url{{https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb}}
}}

\date{{December 20, 2026 (\texttt{{jepa-gramreg v1.1.0}})}}

\begin{{document}}
\maketitle

\begin{{abstract}}
Joint-Embedding Predictive Architectures (JEPAs) prevent representation collapse via isotropic covariance penalties (\texttt{{VICReg}}, \texttt{{SIGReg}}) that force unit variance across all $D$ latent axes. Building on \texttt{{Balanced-GramReg}} (\texttt{{v0.1.0}}, Zenodo \texttt{{10.5281/zenodo.25316851}})~\cite{{boissiere2026gramreg}}, we show that scaling self-supervised world models to multi-room exploration, contact-rich manipulation, pretrained Vision Transformers (\texttt{{DINOv2}}/\texttt{{DINOv3}}), Hugging Face \texttt{{LeRobot}} datasets, and reward-free random play exposes seven additional failure modes: (1) slow-background global optima~\cite{{chen2026fail}} and multi-dimensional background dominance in \texttt{{SIGReg + IDM}} models~\cite{{li2026a2jepa}}; (2) spatial dilution of thin manipulators under \texttt{{1x1 AvgPool}} token readouts; (3) deterministic $L_2$ midpoint collapse across symmetric contact bifurcations; (4) Noisy-TV addiction during online curiosity-driven data collection; (5) dependence on oracle controllable rank hints; (6) pre-contact passive-object blindness ($B_z = 0$ prior to grasp); and (7) reward-free random-play object blindness and holonomic ego-shadow illusions, where passive objects bumped on only $5$--$17\%$ of undirected play transitions lack policy observability ($O_H = 0$) while curved overhead-lamp cast shadows move on $100\%$ of motor steps and reverse under shifted illumination.

We present \texttt{{jepa-gramreg v1.1.0}}, unifying 13 machine-checked Lean 4.36.0 theorems (\texttt{{0 sorry}}, \texttt{{0}} custom axioms) with modular MIT-licensed PyTorch layers. Across 5 seeds (\texttt{{11, 23, 37, 53, 71}}) on an NVIDIA RTX 3090: \texttt{{SupplyCoupledBalancedGramReg}} escapes the 10,000-background persistence trap ({b04a["mean_shifted_bg_acc_pct"]["gramreg_v04_supply_idm"]:.1f}\% vs.\ {b04a["mean_shifted_bg_acc_pct"]["lewm_sigreg"]:.2f}\% \texttt{{LeWM}} and {b04a["mean_shifted_bg_acc_pct"]["a2_jepa_sigreg_idm"]:.2f}\% \texttt{{A2-JEPA}}) and achieves 100.0\% 5/5-seed 180-degree RGB swing-up; \texttt{{DINOv2ControlAdapter}} lifts 3D MuJoCo \texttt{{reacher-easy}} shifted-background reach $5.0\times$ over \texttt{{SIGReg}} ({b05_rc["mean_target_reach_pct"]["v05_gramreg"]:.1f}\% vs.\ {b05_rc["mean_target_reach_pct"]["sigreg"]:.1f}\%); \texttt{{GramianSubspaceFlowPredictor}} resolves bimodal \texttt{{PushT}} docking ({b06b["mean_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]:.1f}\% vs.\ {b06b["mean_dual_dock_iou_pct"]["det_l2_gramreg_v05"]:.1f}\% deterministic $L_2$ IoU, 0.00000 nullspace noise); \texttt{{GramianCuriosityExplorer}} reaches ${b07b["mean_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}\% \pm {b07b["std_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}\%$ shifted-background visual arena goals vs.\ {b07b["mean_downstream_visual_reach_pct"]["ambient_curiosity"]:.1f}\% ambient curiosity; \texttt{{LeRobotGramRegWorldModel}} cuts background nuisance $12.2\times$ below a matched \texttt{{Spotlight + SIGReg}} ablation on \texttt{{lerobot/pusht\_image}} ({b09a["mean_paired_background_nuisance_pct"]["lerobot_gramreg_v09"]:.1f}\% vs.\ {b09a["mean_paired_background_nuisance_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}\%); \texttt{{KalmanMinimalGramReg}} ($W_H + O_H$ duality) recovers exact $2 + 4 = 6$ task rank on goal-directed pre-contact Pick-and-Insert (${b10a["mean_2stage_pick_insert_success_pct"]["v10_kalman_minimal_realization"]:.1f}\%$ vs.\ {b10a["mean_2stage_pick_insert_success_pct"]["v09_pure_controllability"]:.1f}\% pure $W_H$); and \texttt{{ContactTransitiveGramReg}} (\texttt{{CTC-JEPA}}, Theorem~13) outperforms 8 contemporary JEPA families (\texttt{{LeWM}}, \texttt{{SADL}}, \texttt{{MotionJEPA}}, \texttt{{LpWM}}, \texttt{{Slow SVReg}}, \texttt{{SMWM}}, \texttt{{CF-JEPA}}, and \texttt{{v1.0.1}}) on 100\% reward-free random play, reaching ${b11a["mean_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}\% \pm {b11a["std_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}\%$ 2-object sequential reach under flipped lighting (vs.\ $0.0\%$--$0.6\%$ across all 8 baselines, passive-object $R^2 = {b11a["mean_passive_objects_r2"]["v110_contact_transitive"]:.3f}$, {b11a["mean_shifted_room_and_lamp_nuisance_pct"]["v110_contact_transitive"]:.1f}\% nuisance) and leading off-axis \texttt{{DINOv2-S/14}} random-play closed-loop \texttt{{PushT}} (${b11b["mean_closedloop_goal_iou_pct"]["v110_contact_transitive"]:.1f}\% \pm {b11b["std_closedloop_goal_iou_pct"]["v110_contact_transitive"]:.1f}\%$ IoU, resting T-block $R^2 = {b11b["mean_subspace_resting_block_r2"]["v110_contact_transitive"]:.3f}$).
\end{{abstract}}

\section{{Introduction and Scope Separation}}
Self-supervised world models learn compact state representations from high-dimensional camera streams by predicting future latent embeddings rather than reconstructing raw pixels~\cite{{assran2023ijepa,zhou2024dinowm,sobal2025pldm,terver2026ebjepa,maes2026lewm}}. While isotropic variance-covariance regularization~\cite{{balestriero2025lejepa}}, task-prior identifiability analyses~\cite{{klindt2026ident}}, and recent non-isotropic, sparse, slowness, displacement, action-grounded, compositional, or pure inverse-dynamics formulations~\cite{{ivashkov2026smwm,kuang2026lpwm,karmann2026motionjepa,murphy2026hamiltonian,byrd2026cfjepa,das2026polarreg,ren2026svreg,toso2026unstable,cali2026,cowm2026}} prevent constant collapse, closed-loop physical control under clutter, passive multi-object contact, and ego-motion cast shadows imposes asymmetric system-theoretic constraints on the latent manifold.

To keep machine-checked algebra separate from non-convex deep-learning experiments, Section~2 summarizes all 13 kernel-checked Lean 4.36.0 theorems (compiled under \texttt{{-DwarningAsError=true}} with zero external Mathlib dependencies, zero \texttt{{sorry}} tokens, zero \texttt{{native\_decide}} calls, and only core \texttt{{propext}} and \texttt{{Quot.sound}} axioms). Sections~3 through~7 report deterministic 5-seed empirical benchmarks (seeds \texttt{{11, 23, 37, 53, 71}}) on PyTorch 2.x, Meta \texttt{{DINOv2-S/14}}~\cite{{oquab2024dinov2}}, MuJoCo \texttt{{dm\_control}}~\cite{{tassa2018dmcontrol}}, \texttt{{pymunk}} contact physics~\cite{{chi2023diffusion}}, and real recorded Hugging Face \texttt{{LeRobot}} Parquet datasets~\cite{{cadene2026lerobot,zhao2023aloha}}. Section~8 documents residual limitations.

\section{{Machine-Checked Formal Foundations (Lean 4.36.0, Theorems 1 to 13)}}
Table~\ref{{tab:lean}} lists the 11 verified top-level Lean proof declarations covering Theorems~1 through~13 in \texttt{{lean/declarations.tsv}}, audited in continuous integration by \texttt{{scripts/verify\_lean\_zero\_sorry.py}}.

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{Machine-checked Lean 4.36.0 kernel declarations (\texttt{{0 sorry}}, \texttt{{0 native\_decide}}, \texttt{{0}} custom axioms).}}
\label{{tab:lean}}
\begin{{tabular}}{{@{{}}p{{0.14\textwidth}}p{{0.24\textwidth}}p{{0.39\textwidth}}p{{0.18\textwidth}}@{{}}}}
\toprule
\textbf{{Theorem}} & \textbf{{Lean Proof File}} & \textbf{{Kernel Declaration}} & \textbf{{Kernel Axioms}} \\
\midrule
{lean_table_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\textbf{{Summary of Theorems 4 through 13 added since \texttt{{v0.1.0}}:}}
\begin{{itemize}}
  \item \textbf{{Identifiable block-sum drift diagnosis during hierarchical waypoint tracking (Theorems 4--5, \texttt{{v0.2.0}}):}} While hierarchical JEPA subgoal, quasimetric, and graph planning is established in prior work~\cite{{hjepa2026,iejepa2026,jin2026preplay}}, inside any open dead-end pocket prior to wall contact 1-step forward-inverse discrepancy vanishes, and over $k \ge 2$ steps per-step inverse dynamics fails under zero-sum perturbations $(a_1 + \delta, a_2 - \delta)$, whereas action block-sums~\cite{{tian2026roundtrip}} isolate physical force drift from visual OOD shifts.
  \item \textbf{{Closed-manifold global cancellation (Theorem 6, \texttt{{v0.3.0}}):}} Around any periodic rotary cycle $h_N = h_0$ on $S^1$, global linear control Jacobians sum identically to zero, motivating multi-chart \texttt{{AtlasGramReg}}.
  \item \textbf{{Persistent-background escape \& multi-dimensional clutter dominance (Theorems 7--8, \texttt{{v0.4.0}}):}} Whenever background persistence exceeds controllable state persistence ($r_A < r_D$)~\cite{{chen2026fail}}, every action-blind marginal JEPA prefers the uncontrollable background. Adding an IDM while keeping isotropic \texttt{{SIGReg}}~\cite{{li2026a2jepa}} still populates the remaining $K_{{\text{{null}}}}$ channels with unit-variance clutter, whereas \texttt{{Balanced-GramReg}} nullspace quenching restores controllable dominance.
  \item \textbf{{Symmetric bifurcation $L_2$ collapse \& subspace flow isolation (Theorem 9, \texttt{{v0.6.0}}):}} Across any symmetric split $\{{z_0 + \Delta, z_0 - \Delta\}}$ ($\Delta \ne 0$), $L_2$ risk decomposes as $2(\hat{{z}} - z_0)^2 + 2\Delta^2$, forcing deterministic predictors onto the midpoint $z_0$, whereas Rectified Flow Matching~\cite{{lipman2023flow,liu2023rectified}} inside Procrustes-anchored~\cite{{schonemann1966procrustes}} $U_{{\text{{ctrl}}}}$ achieves zero branch bias and zero ambient nullspace diffusion.
  \item \textbf{{Noisy-TV hijack, Marchenko-Pastur auto-rank, and ambient visitation invariance (Theorems 10--11, \texttt{{v0.7.0}}--\texttt{{v0.8.0}}):}} Ambient prediction-error curiosity~\cite{{pathak2017icm,burda2019rnd}} is hijacked whenever $K_{{\text{{null}}}} \cdot \text{{tv\_noise}} > \delta_{{\text{{frontier}}}}$, whereas projecting surprise onto $U_{{\text{{ctrl}}}}$ assigns exact zero reward to $\ker W_H$. Studentizing $W_{{\text{{SNR}}}} = M W_H M$ against residual innovation precision separates controllable modes above the Marchenko-Pastur Wishart upper edge~\cite{{marchenko1967}} without an oracle \texttt{{subspace\_dim}} hint, and storing visitation memory in raw ambient coordinates preserves exact isometric distances under orthogonal basis rotations.
  \item \textbf{{Kalman minimal-realization controllability-observability duality (Theorem 12, \texttt{{v1.0.0}}--\texttt{{v1.0.1}}):}} Prior to gripper contact, resting tabletop objects satisfy $w_{{\text{{obj}}}} \le \tau_w$ in $W_H$ and are discarded by pure controllability masking (incurring grasping regret $c_{{\text{{obj}}}}^2 v_{{\text{{obj}}}} > 0$). Unifying controllable modes with Wachter/Marchenko-Pastur canonical causal observability modes~\cite{{kalman1960,wachter1980}} ($(w > \tau_w) \lor (o > \tau_o)$) retains actuated joints, rescues pre-contact task manipulands, and quenches true $\ker W_H \cap \ker O_H$ clutter.
  \item \textbf{{Contact-transitive controllability \& holonomic ego-shadow immunity (Theorem 13, \texttt{{v1.1.0}}):}} During undirected random play ($o_{{\text{{obj}}}} \le \tau_o$), passive objects bumped on sparse collisions ($w_{{\text{{obj}}}} \le \tau_w$, Fisher contact ratio $f_{{\text{{obj}}}} > \tau_f$, causal impulse alignment $p_{{\text{{obj}}}} > \tau_p$) are discarded by pure 1-step IDM/controllability~\cite{{ivashkov2026smwm,byrd2026cfjepa}} and pre-contact Kalman, while memoryless holonomic ego-shadows ($w_{{\text{{sh}}}} > \tau_w$, Hankel memory $h_{{\text{{sh}}}} \le \tau_h$) inject positive flipped-lighting regret $c_{{\text{{sh}}}}^2 \delta_{{\text{{light}}}} > 0$; Contact-Transitive Controllability retains true ego states, prunes holonomic shadows, rescues sparse-contact objects, rejects bursty Noisy-TVs and slow wallpaper, and strictly generalizes Theorem~12.
\end{{itemize}}

\section{{Persistent-Background Escape and Pretrained ViT Adaptation (\texttt{{v0.4.0}} \& \texttt{{v0.5.0}})}}
Coupling BatchNorm-free pre-projector log-determinant capacity $k(H) = (D \log(1+\alpha))^{{-1}} \log\det(I + \alpha \Sigma_{{\text{{LW}}}}(H))$~\cite{{sun2026sadl}} strictly to controllable Gramian demand eliminates seed collapse on 180-degree RGB swing-up (lifting \texttt{{v0.3.0}}'s {b04b["v03_atlas_mean_pct"]:.1f}\% across 5 seeds to {b04b["v04_supply_atlas_mean_pct"]:.1f}\% across all 5/5 seeds, $\cos\theta$ $R^2 = {b04b["v04_cos_theta_r2_mean"]:.3f}$) while escaping the 10,000-background persistence trap at $D = 16$ (${b04a["mean_shifted_bg_acc_pct"]["gramreg_v04_supply_idm"]:.1f}\% \pm {b04a["std_shifted_bg_acc_pct"]["gramreg_v04_supply_idm"]:.2f}\%$ shifted-background stabilization and {b04a["mean_nuisance_variance_pct"]["gramreg_v04_supply_idm"]:.1f}\% nuisance variance vs.\ {b04a["mean_nuisance_variance_pct"]["a2_jepa_sigreg_idm"]:.1f}\% \texttt{{A2-JEPA}} and {b04a["mean_nuisance_variance_pct"]["lewm_sigreg"]:.1f}\% \texttt{{LeWM}}). On a 256-token Patch-ViT~\cite{{zhang2026jepa360}}, replacing \texttt{{1x1 AvgPool}} ($R^2 = {b04c["frozen_avgpool_angle_r2_mean"]:.3f}$, {b04c["frozen_avgpool_control_pct_mean"]:.1f}\% control) with \texttt{{SpatialSoftmaxPool2d}} and visible-patch anchoring reaches $R^2 = {b04c["v04_vit_adapter_angle_r2_mean"]:.3f}$, {b04c["v04_vit_adapter_control_nominal_pct_mean"]:.1f}\% nominal control, and {b04c["v04_vit_adapter_control_ood_lighting_pct_mean"]:.1f}\% OOD shifted-lighting control (Figure~\ref{{fig:v04}}).

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.98\textwidth]{{fig1_v04_chen_atlas.png}}
\caption{{\texttt{{v0.4.0}} ($n=5$ seeds): (A) 10,000-background persistence escape at $D=16$; (B) 5/5-seed 100.0\% 180-degree RGB swing-up; (C) 256-token Patch-ViT micro-adapter breaking the \texttt{{1x1 AvgPool}} ceiling.}}
\label{{fig:v04}}
\end{{figure}}

On pretrained Meta \texttt{{vit\_small\_patch14\_dinov2.lvd142m}} ($140\times 140$ RGB, $>90\%$ moving video clutter, unseen shifted goal scenes), \texttt{{DINOv2ControlAdapter}} pairs contrast-invariant keypoint coordinates with spotlight-attended sub-patch \texttt{{DINOv2}} value vectors. Across 5 seeds (Figure~\ref{{fig:v05}}), it lifts 3D MuJoCo \texttt{{cartpole-balance}} normalized return from ${b05_cp["mean_norm_return_1000"]["sigreg"]:.1f} \pm {b05_cp["std_norm_return_1000"]["sigreg"]:.1f}$ (\texttt{{SIGReg}}, {b05_cp["mean_nuisance_variance_pct"]["sigreg"]:.1f}\% nuisance) and ${b05_cp["mean_norm_return_1000"]["a2_jepa"]:.1f} \pm {b05_cp["std_norm_return_1000"]["a2_jepa"]:.1f}$ (\texttt{{A2-JEPA}}) to ${b05_cp["mean_norm_return_1000"]["v05_gramreg"]:.1f} \pm {b05_cp["std_norm_return_1000"]["v05_gramreg"]:.1f}$ ({b05_cp["mean_nuisance_variance_pct"]["v05_gramreg"]:.1f}\% nuisance), lifts \texttt{{reacher-easy}} shifted-background target reach $5.0\times$ over \texttt{{SIGReg}} ({b05_rc["mean_target_reach_pct"]["v05_gramreg"]:.1f}\% vs.\ {b05_rc["mean_target_reach_pct"]["sigreg"]:.1f}\%), and lifts \texttt{{PushT}} pose decoding from $R^2 = {b05_pt["mean_block_pose_r2"]["sigreg"]:.3f}$ to $R^2 = {b05_pt["mean_block_pose_r2"]["v05_gramreg"]:.3f}$.

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.98\textwidth]{{fig2_v05_dinov2.png}}
\caption{{\texttt{{v0.5.0}} ($n=5$ seeds, pretrained Meta \texttt{{DINOv2-S/14}}): Closed-loop 3D MuJoCo \texttt{{cartpole-balance}}, shifted-background \texttt{{reacher-easy}}, and 2D rigid-body \texttt{{PushT}} under $>90\%$ dynamic video clutter.}}
\label{{fig:v05}}
\end{{figure}}

\section{{Multimodal Subspace Flow and Noisy-TV-Immune Exploration (\texttt{{v0.6.0}} to \texttt{{v0.8.0}})}}
\texttt{{GramianSubspaceFlowPredictor}} anchors $U_{{\text{{ctrl}}}}$ across SGD updates via orthogonal Procrustes alignment ($R^* = P Q^\top \in O(d)$) and integrates a 12-step Heun Rectified Flow ODE strictly inside $U_{{\text{{ctrl}}}}$. Across 5 seeds (Figure~\ref{{fig:v06}}), it lifts 16D bifurcation-corridor safe goal reach $8.0\times$ over deterministic $L_2$ (${b06a["mean_safe_goal_pct"]["subspace_flow_gramreg_v06"]:.1f}\% \pm {b06a["std_safe_goal_pct"]["subspace_flow_gramreg_v06"]:.1f}\%$ vs.\ ${b06a["mean_safe_goal_pct"]["det_l2_gramreg_v05"]:.1f}\% \pm {b06a["std_safe_goal_pct"]["det_l2_gramreg_v05"]:.1f}\%$, cutting collision crashes from {b06a["mean_crash_pct"]["det_l2_gramreg_v05"]:.1f}\% to {b06a["mean_crash_pct"]["subspace_flow_gramreg_v06"]:.1f}\% with {b06a["mean_nullspace_generative_spread"]["subspace_flow_gramreg_v06"]:.5f} nullspace spread) and lifts \texttt{{DINOv2-S/14}} Dual-Dock \texttt{{PushT}} IoU $2.91\times$ ({b06b["mean_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]:.1f}\% vs.\ {b06b["mean_dual_dock_iou_pct"]["det_l2_gramreg_v05"]:.1f}\%).

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.98\textwidth]{{fig3_v06_subspace_flow.png}}
\caption{{\texttt{{v0.6.0}} ($n=5$ seeds): Procrustes-anchored \texttt{{GramianSubspaceFlowPredictor}} resolving symmetric contact bifurcations on the 16D corridor and \texttt{{DINOv2-S/14}} Dual-Dock \texttt{{PushT}}.}}
\label{{fig:v06}}
\end{{figure}}

For autonomous online exploration, \texttt{{GramianCuriosityExplorer}} restricts ensemble heteroscedastic Shannon information gain and kinetic-gated Mahalanobis + RBF novelty strictly to $U_{{\text{{ctrl}}}}$. On the 16D Noisy-TV plant, it lifts zero-shot outer-room reach from 0.0\% (\texttt{{Random}} and \texttt{{Ambient}}) to {b07a["mean_downstream_goal_reach_pct"]["gramian_curiosity_v07"]:.1f}\% with oracle $d=2$ and further to 92.2\% vs.\ 1.7\% matched \texttt{{Ambient}} in \texttt{{v0.8.0}} with zero-hint Marchenko-Pastur auto-rank (\texttt{{subspace\_dim=None}}, recovering exact ranks \texttt{{[2, 2, 2, 2, 2]}} and cutting Noisy-TV dwell $6.3\times$ from 72.1\% to 11.5\%). On the \texttt{{DINOv2-S/14}} 4-quadrant visual arena (Figure~\ref{{fig:v07}}), it cuts TV addiction from {b07b["mean_noisy_tv_addiction_pct"]["ambient_curiosity"]:.1f}\% to {b07b["mean_noisy_tv_addiction_pct"]["gramian_curiosity_v07"]:.1f}\% and reaches ${b07b["mean_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}\% \pm {b07b["std_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}\%$ zero-shot shifted-background outer-room goals vs.\ {b07b["mean_downstream_visual_reach_pct"]["ambient_curiosity"]:.1f}\% ambient curiosity.

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.98\textwidth]{{fig4_v07_curiosity.png}}
\caption{{\texttt{{v0.7.0}} ($n=5$ seeds): Autonomous online exploration escaping the Noisy-TV trap on the 16D two-regime plant and pretrained \texttt{{DINOv2-S/14}} 4-quadrant visual arena.}}
\label{{fig:v07}}
\end{{figure}}

\section{{Real Recorded Hugging Face \texttt{{LeRobot}} Camera Benchmarks (\texttt{{v0.9.0}})}}
\texttt{{jepa\_gramreg.lerobot}} provides \texttt{{extract\_lerobot\_transition\_batch}} (filtering cross-episode \texttt{{episode\_index}} and \texttt{{next.done}} boundaries), persisted \texttt{{LeRobotActionNormalizer}} buffers across heterogeneous pixel and radian units, and per-DoF controllable trace scaling (\texttt{{min\_var\_per\_ctrl\_dim = 0.85}}). Table~\ref{{tab:lerobot}} and Figure~\ref{{fig:v09}} report 5-seed evaluations on official human-teleoperated Parquet shards held out strictly by \texttt{{episode\_index}} under unseen shifted goal backgrounds.

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed benchmarks on real recorded Hugging Face \texttt{{LeRobot}} Parquet datasets under dynamic video clutter.}}
\label{{tab:lerobot}}
\begin{{tabular}}{{@{{}}p{{0.24\textwidth}}p{{0.22\textwidth}}cccc@{{}}}}
\toprule
\textbf{{Dataset ($n=5$ seeds)}} & \textbf{{Metric}} & \textbf{{LeWM}} & \textbf{{A2-JEPA}} & \textbf{{Spot.+SIGReg}} & \textbf{{v0.9.0 (Ours)}} \\
\midrule
\texttt{{lerobot/pusht\_image}} & Shifted-BG Top-1 (\%) & {b09a["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_avgpool_sigreg"]:.1f}\% & {b09a["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_avgpool_a2jepa"]:.1f}\% & {b09a["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}\% & \textbf{{{b09a["mean_shifted_bg_latent_mpc_top1_pct"]["lerobot_gramreg_v09"]:.1f}\%}} \\
(160 train / 45 test eps) & Latent-MPC Action $R^2$ & ${b09a["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_sigreg"]:+.3f}$ & ${b09a["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_a2jepa"]:+.3f}$ & ${b09a["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_spotlight_sigreg_ablation"]:+.3f}$ & \textbf{{${b09a["mean_shifted_bg_latent_mpc_action_r2"]["lerobot_gramreg_v09"]:+.3f}$}} \\
 & Paired-Frame Nuisance & {b09a["mean_paired_background_nuisance_pct"]["dinov2_avgpool_sigreg"]:.1f}\% & {b09a["mean_paired_background_nuisance_pct"]["dinov2_avgpool_a2jepa"]:.1f}\% & {b09a["mean_paired_background_nuisance_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}\% & \textbf{{{b09a["mean_paired_background_nuisance_pct"]["lerobot_gramreg_v09"]:.1f}\%}} \\
\midrule
\texttt{{aloha\_sim\_insertion}} & 14-DoF Top-1 (\%) & {b09b["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_avgpool_sigreg"]:.1f}\% & {b09b["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_avgpool_a2jepa"]:.1f}\% & {b09b["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}\% & \textbf{{{b09b["mean_shifted_bg_latent_mpc_top1_pct"]["lerobot_gramreg_v09"]:.1f}\%}} \\
(14-DoF ViperX 300s) & Latent-MPC Action $R^2$ & ${b09b["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_sigreg"]:+.3f}$ & ${b09b["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_a2jepa"]:+.3f}$ & ${b09b["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_spotlight_sigreg_ablation"]:+.3f}$ & \textbf{{${b09b["mean_shifted_bg_latent_mpc_action_r2"]["lerobot_gramreg_v09"]:+.3f}$}} \\
 & Paired-Frame Nuisance & {b09b["mean_paired_background_nuisance_pct"]["dinov2_avgpool_sigreg"]:.1f}\% & {b09b["mean_paired_background_nuisance_pct"]["dinov2_avgpool_a2jepa"]:.1f}\% & {b09b["mean_paired_background_nuisance_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}\% & \textbf{{{b09b["mean_paired_background_nuisance_pct"]["lerobot_gramreg_v09"]:.1f}\%}} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.98\textwidth]{{fig5_v09_lerobot.png}}
\caption{{\texttt{{v0.9.0}} ($n=5$ seeds, Hugging Face \texttt{{LeRobot}} Parquet shards): 4-way ablation decoupling \texttt{{DINOv2}} spotlight pooling from \texttt{{GramReg}} covariance shaping on \texttt{{pusht\_image}} and 14-DoF \texttt{{ALOHA}}.}}
\label{{fig:v09}}
\end{{figure}}

\section{{Kalman Minimal-Realization Duality and Closed-Loop Execution (\texttt{{v1.0.0}} \& \texttt{{v1.0.1}})}}
Prior to gripper contact, resting tabletop objects have zero immediate motor derivative ($B_z = 0$), causing pure Controllability-Gramian masking to quench passive task targets. Drawing on Kalman's minimal-realization duality~\cite{{kalman1960}}, \texttt{{KalmanMinimalGramReg}} and \texttt{{infer\_kalman\_task\_subspace}} augment $U_{{\text{{ctrl}}}}$ with orthogonal directions in $U_{{\text{{ctrl}}}}^\perp$ whose canonical squared correlation with residualized policy/contact innovations exceeds the Wachter/Marchenko-Pastur extreme-value null edge~\cite{{wachter1980}}:
\begin{{equation}}
\tau_{{O,\text{{MP}}}} = c_{{\text{{TW}}}} \, N_{{\text{{eff}}}}^{{-1}} \left(\sqrt{{d_{{\text{{rem}}}}}} + \sqrt{{p_{{\text{{eff}}}}}}\right)^2, \qquad
U_{{\text{{task}}}} = \operatorname{{span}}(U_{{\text{{ctrl}}}} \cup U_{{\text{{obs}}}}), \qquad
\ker_{{\text{{quench}}}} = \ker W_H \cap \ker O_H.
\end{{equation}}

In \texttt{{v1.0.1}}, when $m \cdot H < D$, the full $(D - d_{{\text{{ctrl}}}})$ orthogonal complement is extracted via complete SVD of $U_{{\text{{ctrl}}}}$ alongside continuous Lyapunov dead-zone whitening, single-pass CPU-guarded \texttt{{float64}} symmetric eigendecomposition, and DistributedDataParallel-safe conditional registration of \texttt{{obs\_action\_head}}. Table~\ref{{tab:kalman}} and Figure~\ref{{fig:v10}} summarize the 5-seed results.

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed \texttt{{v1.0.1}} Kalman Minimal-Realization and closed-loop \texttt{{DINOv2}} \texttt{{LeRobot}} \texttt{{PushT}} benchmarks.}}
\label{{tab:kalman}}
\begin{{tabular}}{{@{{}}p{{0.24\textwidth}}p{{0.23\textwidth}}cccc@{{}}}}
\toprule
\textbf{{Benchmark ($n=5$ seeds)}} & \textbf{{Metric}} & \textbf{{LeWM}} & \textbf{{SIGReg+IDM}} & \textbf{{v0.9 Pure $W_H$}} & \textbf{{v1.0.1 Kalman}} \\
\midrule
A. 16D $O(16)$ 2-Stage & 2-Stage Reach (\%) & ${b10a["mean_2stage_pick_insert_success_pct"]["lewm_sigreg"]:.1f} \pm {b10a["std_2stage_pick_insert_success_pct"]["lewm_sigreg"]:.1f}$ & ${b10a["mean_2stage_pick_insert_success_pct"]["isotropic_sigreg_idm"]:.1f} \pm {b10a["std_2stage_pick_insert_success_pct"]["isotropic_sigreg_idm"]:.1f}$ & ${b10a["mean_2stage_pick_insert_success_pct"]["v09_pure_controllability"]:.1f} \pm {b10a["std_2stage_pick_insert_success_pct"]["v09_pure_controllability"]:.1f}$ & \textbf{{${b10a["mean_2stage_pick_insert_success_pct"]["v10_kalman_minimal_realization"]:.1f} \pm {b10a["std_2stage_pick_insert_success_pct"]["v10_kalman_minimal_realization"]:.1f}$}} \\
Pre-Contact Pick \& Insert & Peg+Socket Probe $R^2$ & ${b10a["mean_resting_peg_socket_r2"]["lewm_sigreg"]:+.3f}$ & ${b10a["mean_resting_peg_socket_r2"]["isotropic_sigreg_idm"]:+.3f}$ & ${b10a["mean_resting_peg_socket_r2"]["v09_pure_controllability"]:+.3f}$ & \textbf{{${b10a["mean_resting_peg_socket_r2"]["v10_kalman_minimal_realization"]:+.3f}$}} \\
($B_{{\text{{obj}}}} = 0$, $K=26$) & Paired-Frame Nuisance & {b10a["mean_paired_background_nuisance_pct"]["lewm_sigreg"]:.1f}\% & {b10a["mean_paired_background_nuisance_pct"]["isotropic_sigreg_idm"]:.1f}\% & {b10a["mean_paired_background_nuisance_pct"]["v09_pure_controllability"]:.1f}\% & \textbf{{{b10a["mean_paired_background_nuisance_pct"]["v10_kalman_minimal_realization"]:.1f}\%}} \\
\midrule
B. Closed-Loop \texttt{{DINOv2}} & Shapely T-Goal IoU (\%) & ${b10b["mean_closedloop_goal_iou_pct"]["lewm_avgpool_sigreg"]:.1f} \pm {b10b["std_closedloop_goal_iou_pct"]["lewm_avgpool_sigreg"]:.1f}$ & ${b10b["mean_closedloop_goal_iou_pct"]["spotlight_sigreg_idm"]:.1f} \pm {b10b["std_closedloop_goal_iou_pct"]["spotlight_sigreg_idm"]:.1f}$ & ${b10b["mean_closedloop_goal_iou_pct"]["v09_lerobot_pure_ctrl"]:.1f} \pm {b10b["std_closedloop_goal_iou_pct"]["v09_lerobot_pure_ctrl"]:.1f}$ & \textbf{{${b10b["mean_closedloop_goal_iou_pct"]["v10_lerobot_kalman_minimal"]:.1f} \pm {b10b["std_closedloop_goal_iou_pct"]["v10_lerobot_kalman_minimal"]:.1f}$}} \\
Turnkey \texttt{{LeRobot}} \texttt{{PushT}} & Resting Block Subsp.\ $R^2$ & ${b10b["mean_subspace_resting_block_r2"]["lewm_avgpool_sigreg"]:+.3f}$ & ${b10b["mean_subspace_resting_block_r2"]["spotlight_sigreg_idm"]:+.3f}$ & ${b10b["mean_subspace_resting_block_r2"]["v09_lerobot_pure_ctrl"]:+.3f}$ & \textbf{{${b10b["mean_subspace_resting_block_r2"]["v10_lerobot_kalman_minimal"]:+.3f}$}} \\
(22-step live \texttt{{pymunk}}) & Shifted-Room Nuisance & {b10b["mean_paired_background_nuisance_pct"]["lewm_avgpool_sigreg"]:.1f}\% & {b10b["mean_paired_background_nuisance_pct"]["spotlight_sigreg_idm"]:.1f}\% & {b10b["mean_paired_background_nuisance_pct"]["v09_lerobot_pure_ctrl"]:.1f}\% & \textbf{{{b10b["mean_paired_background_nuisance_pct"]["v10_lerobot_kalman_minimal"]:.1f}\%}} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.98\textwidth]{{fig6_v10_kalman.png}}
\caption{{\texttt{{v1.0.1}} ($n=5$ seeds): (A) 16D $O(16)$ 2-stage pre-contact Pick-and-Insert recovering exact $2+4=6$ task rank; (B) live 22-step closed-loop \texttt{{DINOv2-S/14}} \texttt{{PushT}} rollouts; (C) paired-frame background nuisance share.}}
\label{{fig:v10}}
\end{{figure}}

\section{{Contact-Transitive Controllability and 9-Way Random-Play Evaluation (\texttt{{v1.1.0}})}}
During 100\% reward-free undirected random play ($a_t \sim \text{{Uniform}}$, zero goal policy), passive tabletop manipulands bumped on $5$--$17\%$ of transitions lack pre-contact policy observability ($O_H = 0$), causing pure IDM and controllable-factorization methods (\texttt{{SMWM}}~\cite{{ivashkov2026smwm}}, \texttt{{CF-JEPA}}~\cite{{byrd2026cfjepa}}, and \texttt{{v1.0.1}}) to erase them while slowness and variance-floor methods (\texttt{{LeWM}}~\cite{{maes2026lewm}}, \texttt{{SADL}}~\cite{{sun2026sadl}}, \texttt{{Slow SVReg}}~\cite{{ren2026svreg}}, \texttt{{LpWM}}~\cite{{kuang2026lpwm}}) allocate bottleneck capacity to higher-variance slow wallpaper, and nonlinear holonomic ego-shadows $sh_t = \psi(s_{{\text{{ego}},t}})$ fool 1-step IDM and reverse sign under flipped lighting. \texttt{{infer\_contact\_transitive\_subspace}} and \texttt{{ContactTransitiveGramReg}} (\texttt{{CTC-JEPA}}, Theorem~13) unmix holonomic shadows via $H$-step Hankel residuals, extract contact-transitive objects above the Fisher-Wachter ratio $F_{{\text{{CTC}}}} = M_F \operatorname{{Cov}}_E(\Delta q_\perp) M_F > \tau_F$ with canonical impulse alignment, and precondition bottleneck projectors via precision-dual oblique normal equations $\| n^{{-1}} \Sigma_h^{{-1}} H^\top (Z - Z_{{\text{{target}}}}) \|_F^2$. Table~\ref{{tab:ctc}} and Figure~\ref{{fig:v11}} summarize the 5-seed 9-method comparison.

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed 9-method head-to-head random-play and holonomic cast-shadow immunity benchmarks (\texttt{{v1.1.0}}).}}
\label{{tab:ctc}}
\begin{{tabular}}{{@{{}}p{{0.25\textwidth}}cccccc@{{}}}}
\toprule
\textbf{{Method ($n=5$ seeds)}} & \textbf{{A: 2-Obj Reach}} & \textbf{{A: Obj $R^2$}} & \textbf{{A: Shadow $R^2$}} & \textbf{{A: Nuisance}} & \textbf{{B: PushT IoU}} & \textbf{{B: Block $R^2$}} \\
\midrule
\texttt{{LeWM}} (\texttt{{SIGReg}}) & ${b11a["mean_2obj_shifted_room_success_pct"]["lewm_sigreg"]:.1f} \pm {b11a["std_2obj_shifted_room_success_pct"]["lewm_sigreg"]:.1f}$\% & {b11a["mean_passive_objects_r2"]["lewm_sigreg"]:.3f} & {b11a["mean_nonlinear_shadow_leak_r2"]["lewm_sigreg"]:.3f} & {b11a["mean_shifted_room_and_lamp_nuisance_pct"]["lewm_sigreg"]:.1f}\% & ${b11b["mean_closedloop_goal_iou_pct"]["lewm_sigreg"]:.1f} \pm {b11b["std_closedloop_goal_iou_pct"]["lewm_sigreg"]:.1f}$\% & {b11b["mean_subspace_resting_block_r2"]["lewm_sigreg"]:.3f} \\
\texttt{{SADL}} (ICLR 2027) & ${b11a["mean_2obj_shifted_room_success_pct"]["sadl"]:.1f} \pm {b11a["std_2obj_shifted_room_success_pct"]["sadl"]:.1f}$\% & {b11a["mean_passive_objects_r2"]["sadl"]:.3f} & {b11a["mean_nonlinear_shadow_leak_r2"]["sadl"]:.3f} & {b11a["mean_shifted_room_and_lamp_nuisance_pct"]["sadl"]:.1f}\% & ${b11b["mean_closedloop_goal_iou_pct"]["sadl"]:.1f} \pm {b11b["std_closedloop_goal_iou_pct"]["sadl"]:.1f}$\% & {b11b["mean_subspace_resting_block_r2"]["sadl"]:.3f} \\
\texttt{{MotionJEPA}} (\texttt{{DISReg}}) & ${b11a["mean_2obj_shifted_room_success_pct"]["motion_jepa_disreg"]:.1f} \pm {b11a["std_2obj_shifted_room_success_pct"]["motion_jepa_disreg"]:.1f}$\% & {b11a["mean_passive_objects_r2"]["motion_jepa_disreg"]:.3f} & {b11a["mean_nonlinear_shadow_leak_r2"]["motion_jepa_disreg"]:.3f} & {b11a["mean_shifted_room_and_lamp_nuisance_pct"]["motion_jepa_disreg"]:.1f}\% & ${b11b["mean_closedloop_goal_iou_pct"]["motion_jepa_disreg"]:.1f} \pm {b11b["std_closedloop_goal_iou_pct"]["motion_jepa_disreg"]:.1f}$\% & {b11b["mean_subspace_resting_block_r2"]["motion_jepa_disreg"]:.3f} \\
\texttt{{LpWM}} (\texttt{{RDMReg}}) & ${b11a["mean_2obj_shifted_room_success_pct"]["lpwm_rdmreg"]:.1f} \pm {b11a["std_2obj_shifted_room_success_pct"]["lpwm_rdmreg"]:.1f}$\% & {b11a["mean_passive_objects_r2"]["lpwm_rdmreg"]:.3f} & {b11a["mean_nonlinear_shadow_leak_r2"]["lpwm_rdmreg"]:.3f} & {b11a["mean_shifted_room_and_lamp_nuisance_pct"]["lpwm_rdmreg"]:.1f}\% & ${b11b["mean_closedloop_goal_iou_pct"]["lpwm_rdmreg"]:.1f} \pm {b11b["std_closedloop_goal_iou_pct"]["lpwm_rdmreg"]:.1f}$\% & {b11b["mean_subspace_resting_block_r2"]["lpwm_rdmreg"]:.3f} \\
\texttt{{Slow SVReg}} & ${b11a["mean_2obj_shifted_room_success_pct"]["slow_svreg"]:.1f} \pm {b11a["std_2obj_shifted_room_success_pct"]["slow_svreg"]:.1f}$\% & {b11a["mean_passive_objects_r2"]["slow_svreg"]:.3f} & {b11a["mean_nonlinear_shadow_leak_r2"]["slow_svreg"]:.3f} & {b11a["mean_shifted_room_and_lamp_nuisance_pct"]["slow_svreg"]:.1f}\% & ${b11b["mean_closedloop_goal_iou_pct"]["slow_svreg"]:.1f} \pm {b11b["std_closedloop_goal_iou_pct"]["slow_svreg"]:.1f}$\% & {b11b["mean_subspace_resting_block_r2"]["slow_svreg"]:.3f} \\
\texttt{{SMWM}} (Pure IDM) & ${b11a["mean_2obj_shifted_room_success_pct"]["smwm_pure_idm"]:.1f} \pm {b11a["std_2obj_shifted_room_success_pct"]["smwm_pure_idm"]:.1f}$\% & {b11a["mean_passive_objects_r2"]["smwm_pure_idm"]:.3f} & {b11a["mean_nonlinear_shadow_leak_r2"]["smwm_pure_idm"]:.3f} & {b11a["mean_shifted_room_and_lamp_nuisance_pct"]["smwm_pure_idm"]:.1f}\% & ${b11b["mean_closedloop_goal_iou_pct"]["smwm_pure_idm"]:.1f} \pm {b11b["std_closedloop_goal_iou_pct"]["smwm_pure_idm"]:.1f}$\% & {b11b["mean_subspace_resting_block_r2"]["smwm_pure_idm"]:.3f} \\
\texttt{{CF-JEPA}} (IDM+GRL) & ${b11a["mean_2obj_shifted_room_success_pct"]["cf_jepa"]:.1f} \pm {b11a["std_2obj_shifted_room_success_pct"]["cf_jepa"]:.1f}$\% & {b11a["mean_passive_objects_r2"]["cf_jepa"]:.3f} & {b11a["mean_nonlinear_shadow_leak_r2"]["cf_jepa"]:.3f} & {b11a["mean_shifted_room_and_lamp_nuisance_pct"]["cf_jepa"]:.1f}\% & ${b11b["mean_closedloop_goal_iou_pct"]["cf_jepa"]:.1f} \pm {b11b["std_closedloop_goal_iou_pct"]["cf_jepa"]:.1f}$\% & {b11b["mean_subspace_resting_block_r2"]["cf_jepa"]:.3f} \\
\texttt{{v1.0.1}} Kalman ($W_H+O_H$) & ${b11a["mean_2obj_shifted_room_success_pct"]["v101_kalman_minimal"]:.1f} \pm {b11a["std_2obj_shifted_room_success_pct"]["v101_kalman_minimal"]:.1f}$\% & {b11a["mean_passive_objects_r2"]["v101_kalman_minimal"]:.3f} & {b11a["mean_nonlinear_shadow_leak_r2"]["v101_kalman_minimal"]:.3f} & {b11a["mean_shifted_room_and_lamp_nuisance_pct"]["v101_kalman_minimal"]:.1f}\% & ${b11b["mean_closedloop_goal_iou_pct"]["v101_kalman_minimal"]:.1f} \pm {b11b["std_closedloop_goal_iou_pct"]["v101_kalman_minimal"]:.1f}$\% & {b11b["mean_subspace_resting_block_r2"]["v101_kalman_minimal"]:.3f} \\
\textbf{{\texttt{{v1.1.0}} \texttt{{CTC-JEPA}} (Ours)}} & \textbf{{${b11a["mean_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f} \pm {b11a["std_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}$\%}} & \textbf{{{b11a["mean_passive_objects_r2"]["v110_contact_transitive"]:.3f}}} & \textbf{{{b11a["mean_nonlinear_shadow_leak_r2"]["v110_contact_transitive"]:.3f}}} & \textbf{{{b11a["mean_shifted_room_and_lamp_nuisance_pct"]["v110_contact_transitive"]:.1f}\%}} & \textbf{{${b11b["mean_closedloop_goal_iou_pct"]["v110_contact_transitive"]:.1f} \pm {b11b["std_closedloop_goal_iou_pct"]["v110_contact_transitive"]:.1f}$\%}} & \textbf{{{b11b["mean_subspace_resting_block_r2"]["v110_contact_transitive"]:.3f}}} \\
\bottomrule
\end{{tabular}}
\end{{table}}

In Benchmark~A, \texttt{{CTC-JEPA}} recovers exact world rank \texttt{{ctrl = [2,2,2,2,2]}} + \texttt{{ctc = [4,4,4,4,4]}} = \texttt{{[6,6,6,6,6]}} and prunes exact \texttt{{holonomic\_pruned = [2,2,2,2,2]}} shadow dimensions across all 5 seeds, lifting flipped-lamp actuated-arm probe $R^2$ to {b11a["mean_actuated_arm_r2"]["v110_contact_transitive"]:.3f} (vs.\ $0.000$--$0.201$ across all 8 baselines). In Benchmark~B (off-axis random-play \texttt{{DINOv2-S/14}} \texttt{{PushT}}, ${b11b["mean_random_play_contact_pct"]:.1f}\%$ random contacts), \texttt{{CTC-JEPA}} ranks first among all 9 methods in Shapely T-goal IoU (${b11b["mean_closedloop_goal_iou_pct"]["v110_contact_transitive"]:.1f}\% \pm {b11b["std_closedloop_goal_iou_pct"]["v110_contact_transitive"]:.1f}\%$), resting T-block subspace $R^2$ ({b11b["mean_subspace_resting_block_r2"]["v110_contact_transitive"]:.3f}, $7.2\times$ \texttt{{v1.0.1}} {b11b["mean_subspace_resting_block_r2"]["v101_kalman_minimal"]:.3f}), and lowest shifted-room + flipped-lamp nuisance ({b11b["mean_shifted_room_and_lamp_nuisance_pct"]["v110_contact_transitive"]:.1f}\% vs.\ $72.1\%$--$99.4\%$), while final T-block center-of-mass error across all 9 off-axis methods lies in a narrow $21.72$--$25.60$~px band ({b11b["mean_final_block_center_error_px"]["v110_contact_transitive"]:.2f}~px on \texttt{{CTC-JEPA}}) because a memoryless quadratic stage probe without multi-step contact trajectory optimization only partially corrects lateral push angles.

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.98\textwidth]{{fig7_v11_ctc_9way.png}}
\caption{{\texttt{{v1.1.0}} ($n=5$ seeds, 9-way head-to-head): (A) $16\text{{D}}\to 8\text{{D}}$ $O(16)$ random-play 2-object reach ($\sim 5\%$ contact, flipped lamp); (B) clutter and cast-shadow contamination; (C) pretrained \texttt{{DINOv2-S/14}} off-axis random-play closed-loop \texttt{{PushT}} ($\sim {b11b["mean_random_play_contact_pct"]:.1f}\%$ contacts).}}
\label{{fig:v11}}
\end{{figure}}

\section{{Limitations and Residual Scope}}
\begin{{enumerate}}
  \item \textbf{{Small-sample high-DoF covariance variance on 10-episode \texttt{{ALOHA}}:}} On \texttt{{lerobot/aloha\_sim\_insertion\_human\_image}} (10 training demonstrations across 14 joints, where both peg and socket are held in-gripper for $\sim 85\%$ of frames), empirical $24\times 24$ covariance noise leaves \texttt{{v0.9.0}} 2.6~pp behind the unquenched \texttt{{Spotlight + SIGReg + IDM}} ablation on 1-step Top-1 retrieval (22.8\% vs.\ 25.4\%) while achieving lower background nuisance (7.6\% vs.\ 9.4\%, and 2.0\% vs.\ 24.3\% on 160-episode \texttt{{lerobot/pusht\_image}}).
  \item \textbf{{3D bimanual closed-loop simulation \& physical hardware validation:}} While \texttt{{v1.1.0}} executes live multi-step closed-loop physics rollouts on 3D MuJoCo \texttt{{dm\_control}} and 2D \texttt{{pymunk}} \texttt{{PushT}}, our 14-DoF bimanual \texttt{{ALOHA}} evaluation uses offline held-out human Parquet trajectories composited over dynamic video backgrounds rather than live \texttt{{gym-aloha}} or physical ViperX hardware execution.
  \item \textbf{{Minimum random-play collision sample floor \& formal vs.\ non-convex SGD boundary:}} Contact-transitive discovery requires $\sim 10$--$15$ physical collisions inside the rolling transition window ($N \ge 256$ at $\sim 5\%$ contact rate) to clear the Fisher-Wachter noise edge, and our 13 Lean 4.36.0 theorems verify exact algebraic and spectral properties rather than global convergence of non-convex neural network training under AdamW.
\end{{enumerate}}

\begin{{thebibliography}}{{99}}
\bibitem{{assran2023ijepa}} M.~Assran, Q.~Duval, I.~Misra, P.~Bojanowski, P.~Vincent, M.~Rabbat, Y.~LeCun, and N.~Ballas. Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA). In \emph{{CVPR}}, 2023 (arXiv:2301.08243).
\bibitem{{balestriero2025lejepa}} R.~Balestriero and Y.~LeCun. LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics. Preprint, arXiv:2511.08544, 2025.
\bibitem{{boissiere2026gramreg}} M.~Boissiere. Balanced-GramReg: Reconciling Collapse Prevention and Unstable Continuous Control in Joint-Embedding Predictive Architectures. Zenodo Preprint, DOI: \texttt{{10.5281/zenodo.25316851}}, 2026.
\bibitem{{burda2019rnd}} Y.~Burda, H.~Edwards, A.~Storkey, and O.~Klimov. Exploration by Random Network Distillation. In \emph{{ICLR}}, 2019 (arXiv:1810.12894).
\bibitem{{byrd2026cfjepa}} M.~Byrd, R.~Wright, and S.~Ha. CF-JEPA: Improving Robustness of JEPA World Models via Controllability Factorization. Preprint, arXiv:2610.00727, 2026.
\bibitem{{cadene2026lerobot}} R.~Cadene, S.~Alibert, A.~Soare, Q.~Gallouedec, A.~Zouitine, S.~Palma, et~al., and T.~Wolf. LeRobot: State-of-the-art Machine Learning for Real-World Robotics in PyTorch. Hugging Face Open-Source Repository, \url{{https://github.com/huggingface/lerobot}}, 2024--2026.
\bibitem{{cali2026}} J.~Li and Z.-Y.~Song. Invariance Is Not Enough: Action-Grounding for Distractor-Robust Planning with JEPA World Models (CALI). Preprint, arXiv:2612.07779, 2026.
\bibitem{{chen2026fail}} T.~Chen. Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical Impossibility Result for Predictive Representation Learning. Preprint, arXiv:2612.26987, Dec.\ 2026.
\bibitem{{chi2023diffusion}} C.~Chi, Z.~Xu, S.~Feng, E.~Cousineau, Y.~Du, B.~Burchfiel, R.~Tedrake, and S.~Song. Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. In \emph{{RSS}}, 2023 (arXiv:2303.04137).
\bibitem{{cowm2026}} X.~Wen, J.-H.~Ma, W.-X.~Liu, and R.-M.~Zhang (CoWM, arXiv:2612.28519); J.-H.~Ma et~al. (DeWM, arXiv:2612.28582); T.-C.~Xu et~al. (Inertial-JEPA, arXiv:2612.26477); Z.~Jin et~al. and M.~Pavone (DeepJEPA, arXiv:2610.00368); H.~Shen et~al. (LiND-JEPA, arXiv:2611.40543); K.~Zhao et~al. (Sub-JEPA, arXiv:2605.09241); H.~Nam, Q.~Le~Lidec, L.~Maes, Y.~LeCun, and R.~Balestriero (Causal-JEPA, arXiv:2602.11389); and M.~Arbel, B.~Terver, and J.~Ponce (PEIRA, \emph{{NeurIPS}}, 2026, arXiv:2605.17671).
\bibitem{{das2026polarreg}} R.~Das and P.~Chaudhari. LeJEPA Features Are Not Isotropic, and Should Not Be (PolarReg). Preprint, arXiv:2611.31216, 2026.
\bibitem{{hjepa2026}} W.~Zhang, B.~Terver, M.~G.~Rabbat, Y.~LeCun, and R.~Balestriero (H-JEPA, arXiv:2610.06805); Y.~Zhao et~al. (JEPA-CTS, arXiv:2612.09657); T.~Oved and L.~Wolf (Short Hops, Long Plans, arXiv:2612.11606); and K.~Lv, H.~Fan, and X.-P.~Dong (LeShell, arXiv:2612.27309), 2026.
\bibitem{{iejepa2026}} A.~Kobanda and W.~Radji (IE-JEPA, arXiv:2602.12245); and Y.-P.~He et~al. (QCG: Calibrated Directed Geometry for Planning with Visual World Models, arXiv:2612.09709), 2026.
\bibitem{{ivashkov2026smwm}} P.~Ivashkov, R.~Balestriero, and B.~Scholkopf. Sensorimotor World Models: Perception for Action via Inverse Dynamics (SMWM). Preprint, arXiv:2606.20104, 2026.
\bibitem{{jin2026preplay}} Z.~Jin, S.~Li, Y.~Qin, D.~Cao, and Y.~Zhao. Preplay: Global Reachability Graph Planning in Latent World Models. Preprint, arXiv:2612.21260, 2026.
\bibitem{{kalman1960}} R.~E.~Kalman. On the General Theory of Control Systems. In \emph{{Proc.\ 1st IFAC World Congress}}, vol.~1, pp.~481--492, 1960.
\bibitem{{karmann2026motionjepa}} M.~Karmann, S.~Li, C.~Interno, B.~Andreis, D.~A.~Klindt, R.~Balestriero, J.~Gu, P.~H.~S.~Torr, et~al. MotionJEPA: Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space (DISReg). In \emph{{ICLR}}, 2027 (arXiv:2609.23881).
\bibitem{{klindt2026ident}} D.~Klindt, Y.~LeCun, and R.~Balestriero. When Does LeJEPA Learn a World Model? (\emph{{NeurIPS}}, 2026, arXiv:2605.26379); and N.~Patel and R.~Balestriero, Task Priors (arXiv:2507.09871, OpenReview:NhYAjAAdQT).
\bibitem{{kuang2026lpwm}} Y.-L.~Kuang, Y.~Dagade, Q.~Le~Lidec, L.~Maes, R.~Balestriero, and Y.~LeCun. LpWM: A Case for Sparse Representations in World Models (RDMReg). Preprint, arXiv:2608.22764, 2026.
\bibitem{{li2026a2jepa}} J.~Li, Y.~Shen, M.~Huang, B.~Yang, J.~Ma, Z.~Yu, S.~Cui, and C.~Zhang. A2-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models. Preprint, arXiv:2612.28528, Dec.\ 2026.
\bibitem{{lipman2023flow}} Y.~Lipman, R.~T.~Q.~Chen, H.~Ben-Hamu, M.~Nickel, and M.~Le. Flow Matching for Generative Modeling. In \emph{{ICLR}}, 2023 (arXiv:2210.02747).
\bibitem{{liu2023rectified}} X.~Liu, C.~Gong, and Q.~Liu. Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. In \emph{{ICLR}}, 2023 (arXiv:2209.03003).
\bibitem{{maes2026lewm}} L.~Maes, Q.~Le~Lidec, D.~Scieur, Y.~LeCun, and R.~Balestriero. LeWorldModel \& stable-worldmodel. Preprints, arXiv:2603.19312 and arXiv:2605.21800, 2026.
\bibitem{{marchenko1967}} V.~A.~Marchenko and L.~A.~Pastur. Distribution of Eigenvalues for Some Sets of Random Matrices. \emph{{Mat.\ Sb.}}, 72(4):507--536, 1967.
\bibitem{{murphy2026hamiltonian}} T.~Zoabi, A.~Ali, and L.~Wolf. Hamiltonian JEPA: Action-Conditioned World Models with an Inherited Control State. Preprint, arXiv:2609.33497, 2026.
\bibitem{{oquab2024dinov2}} M.~Oquab, T.~Darcet, T.~Moutakanni, H.~Vo, M.~Szafraniec, et~al., and P.~Bojanowski. DINOv2: Learning Robust Visual Features without Supervision. \emph{{TMLR}}, 2024 (arXiv:2304.07193).
\bibitem{{pathak2017icm}} D.~Pathak, P.~Agrawal, A.~A.~Efros, and T.~Darrell. Curiosity-driven Exploration by Self-supervised Prediction. In \emph{{ICML}}, 2017 (arXiv:1705.05363).
\bibitem{{ren2026svreg}} M.~Ren, Y.~Wang, C.~Hoang, Y.~Kuang, and Y.~LeCun. The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps (Slow SVReg). Preprint, arXiv:2611.35007, 2026.
\bibitem{{schonemann1966procrustes}} P.~H.~Schonemann. A Generalized Solution of the Orthogonal Procrustes Problem. \emph{{Psychometrika}}, 31(1):1--10, 1966.
\bibitem{{sobal2025pldm}} V.~Sobal, Y.~LeCun, N.~Ballas, et~al. PLDM: Planning with Latent Dynamics Models (arXiv:2502.14819, 2025); and B.~Terver, T.-Y.~Yang, J.~Ponce, A.~Bardes, and Y.~LeCun, What Drives Success in Physical Planning with Joint-Embedding Predictive World Models? (jepa-wms, arXiv:2512.24497, 2025).
\bibitem{{sun2026sadl}} J.~Sun, Y.~Feng, M.~Liu, H.~Xu, L.~Ye, Z.~Han, et~al., and G.~Zhang. SADL: On the Demand-Supply Geometry of Representation Collapse. In \emph{{ICLR}}, 2027 (arXiv:2611.21596).
\bibitem{{tassa2018dmcontrol}} Y.~Tassa, Y.~Doron, A.~Muldal, T.~Erez, Y.~Li, et~al., and M.~Riedmiller. DeepMind Control Suite. Technical Report, arXiv:1801.00690, 2018.
\bibitem{{terver2026ebjepa}} B.~Terver, R.~Balestriero, M.~Dervishi, D.~Fan, Q.~Garrido, et~al., Y.~LeCun, and A.~Bar. EB-JEPA: A Lightweight Library for Energy-Based JEPAs. Preprint, arXiv:2602.03604, 2026.
\bibitem{{tian2026roundtrip}} H.~Tian, C.-Y.~Wen, and S.~Li. Round-Trip Check for Latent World Models. Preprint, arXiv:2611.27124, 2026.
\bibitem{{toso2026unstable}} L.~F.~Toso, Y.~LeCun, J.~Anderson, and O.~Bounou. Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models. Preprint, arXiv:2610.07540, 2026.
\bibitem{{wachter1980}} K.~W.~Wachter. The Limiting Empirical Measure of Multiple Discriminant Ratios. \emph{{Ann.\ Statist.}}, 8(5):937--957, 1980.
\bibitem{{zhang2026jepa360}} Y.~Zhang, S.~Lian, B.~Yu, H.~Liu, C.~Wu, et~al., and K.~Chen. 360-JEPA: Latent Prediction Is All You Need. Preprint, arXiv:2612.22573, Dec.\ 2026.
\bibitem{{zhao2023aloha}} T.~Z.~Zhao, V.~Kumar, S.~Levine, and C.~Finn. Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ALOHA). In \emph{{RSS}}, 2023 (arXiv:2304.13705).
\bibitem{{zhou2024dinowm}} G.~Zhou, H.~Pan, Y.~LeCun, and L.~Pinto. DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning. Preprint, arXiv:2411.04983, 2024.
\end{{thebibliography}}

\end{{document}}
"""
    return tex


def build_bundle(out_zip: Path = OUT_ZIP) -> dict[str, object]:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    main_tex = build_main_tex()

    fig_map = {
        "fig1_v04_chen_atlas.png": ASSETS_DIR / "card7_v04_chen_escape_and_5seed_atlas.png",
        "fig2_v05_dinov2.png": ASSETS_DIR / "card8_v05_community_benchmarks.png",
        "fig3_v06_subspace_flow.png": ASSETS_DIR / "card10_v06_subspace_flow.png",
        "fig4_v07_curiosity.png": ASSETS_DIR / "card11_v07_gramian_curiosity.png",
        "fig5_v09_lerobot.png": ASSETS_DIR / "card12_v09_lerobot_benchmarks.png",
        "fig6_v10_kalman.png": ASSETS_DIR / "card13_v10_kalman_minimal_realization.png",
        "fig7_v11_ctc_9way.png": ASSETS_DIR / "card14_v11_contact_transitive_9way.png",
    }

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("main.tex", main_tex.encode("utf-8"))
        for arc_name, src_path in fig_map.items():
            if not src_path.exists():
                raise FileNotFoundError(f"Missing figure asset: {src_path}")
            zf.write(src_path, arcname=arc_name)

    return {
        "zip_path": str(out_zip),
        "size_bytes": out_zip.stat().st_size,
        "files": ["main.tex", *fig_map.keys()],
    }


if __name__ == "__main__":
    print(json.dumps(build_bundle(), indent=2))
