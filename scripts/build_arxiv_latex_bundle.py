"""Deterministic arXiv LaTeX Source Bundle Builder (`jepa-gramreg v1.0.1`).

Generates a flat-root `.zip` archive (`docs/papers/Boissiere_2026_Kalman_JEPA_arXiv_Source.zip`)
containing `main.tex` (standard TeX Live 2025/2026 `article` class with zero external `.sty` files
and inline `thebibliography` so arXiv's server requires no BibTeX `.bbl` step) plus all 6 PNG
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

\title{{\textbf{{Kalman Minimal-Realization World Models: Escaping Background Collapse, Symmetric Bifurcations, Noisy-TV Traps, and Pre-Contact Blindness in Action-Conditioned JEPAs}}}}

\author{{Manuel Boissiere\\
Independent Researcher, United Kingdom\\
ORCID: \href{{https://orcid.org/0009-0002-8942-9091}}{{0009-0002-8942-9091}}\\
\small Code \& Lean 4.36.0 Proofs: \url{{https://github.com/TPFLegionaire/jepa-gramre}}\\
\small Interactive Space: \url{{https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg}}\\
\small Visual Colab: \url{{https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb}}
}}

\date{{December 19, 2026 (\texttt{{jepa-gramreg v1.0.1}})}}

\begin{{document}}
\maketitle

\begin{{abstract}}
Joint-Embedding Predictive Architectures (JEPAs) prevent representation collapse via isotropic covariance penalties (\texttt{{VICReg}}, \texttt{{SIGReg}}) that force unit variance across all $D$ latent axes. Building on \texttt{{Balanced-GramReg}} (\texttt{{v0.1.0}}, Zenodo \texttt{{10.5281/zenodo.25316851}})~\cite{{boissiere2026gramreg}}, we show that scaling self-supervised world models to multi-room exploration, contact-rich manipulation, pretrained Vision Transformers (\texttt{{DINOv2}}/\texttt{{DINOv3}}), and multi-episode Hugging Face \texttt{{LeRobot}} robot-arm datasets exposes six additional failure modes: (1) slow-background global optima~\cite{{chen2026fail}} and multi-dimensional background variance dominance in \texttt{{SIGReg + IDM}} models~\cite{{li2026a2jepa}}; (2) spatial dilution of thin manipulators under \texttt{{1x1 AvgPool}} token readouts; (3) deterministic $L_2$ midpoint collapse across symmetric contact bifurcations; (4) Noisy-TV addiction during online curiosity-driven data collection; (5) dependence on oracle controllable rank hints and drifting subspace visitation frames; and (6) pre-contact passive-object blindness, where resting tabletop targets (pegs, sockets, or blocks prior to gripper contact) have zero immediate motor derivative ($B_z = 0$) and are quenched alongside background clutter by pure Controllability-Gramian masking.

We present \texttt{{jepa-gramreg v1.0.1}}, unifying 12 machine-checked Lean 4.36.0 theorems (\texttt{{0 sorry}}, \texttt{{0}} custom axioms) with modular MIT-licensed PyTorch layers. Across 5 seeds (\texttt{{11, 23, 37, 53, 71}}) on an NVIDIA RTX 3090: \texttt{{SupplyCoupledBalancedGramReg}} escapes the 10,000-background persistence trap ({b04a["mean_shifted_bg_acc_pct"]["gramreg_v04_supply_idm"]:.1f}\% vs.\ {b04a["mean_shifted_bg_acc_pct"]["lewm_sigreg"]:.2f}\% \texttt{{LeWM}} and {b04a["mean_shifted_bg_acc_pct"]["a2_jepa_sigreg_idm"]:.2f}\% \texttt{{A2-JEPA}}) and achieves 100.0\% 5/5-seed 180-degree RGB swing-up; \texttt{{DINOv2ControlAdapter}} lifts 3D MuJoCo \texttt{{reacher-easy}} shifted-background reach $5.0\times$ over \texttt{{SIGReg}} ({b05_rc["mean_target_reach_pct"]["v05_gramreg"]:.1f}\% vs.\ {b05_rc["mean_target_reach_pct"]["sigreg"]:.1f}\%); \texttt{{GramianSubspaceFlowPredictor}} resolves bimodal \texttt{{PushT}} docking ({b06b["mean_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]:.1f}\% vs.\ {b06b["mean_dual_dock_iou_pct"]["det_l2_gramreg_v05"]:.1f}\% deterministic $L_2$ IoU, 0.00000 nullspace noise); \texttt{{GramianCuriosityExplorer}} reaches ${b07b["mean_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}\% \pm {b07b["std_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}\%$ shifted-background visual arena goals vs.\ {b07b["mean_downstream_visual_reach_pct"]["ambient_curiosity"]:.1f}\% ambient curiosity (92.2\% vs.\ 1.7\% with \texttt{{subspace\_dim=None}}); \texttt{{LeRobotGramRegWorldModel}} cuts background nuisance $12.2\times$ below a matched \texttt{{Spotlight + SIGReg}} ablation on real recorded \texttt{{lerobot/pusht\_image}} ({b09a["mean_paired_background_nuisance_pct"]["lerobot_gramreg_v09"]:.1f}\% vs.\ {b09a["mean_paired_background_nuisance_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}\%, {b09a["mean_shifted_bg_latent_mpc_top1_pct"]["lerobot_gramreg_v09"]:.1f}\% vs.\ {b09a["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_avgpool_sigreg"]:.1f}\% \texttt{{LeWM}} Top-1); and \texttt{{KalmanMinimalGramReg}} ($W_H + O_H$ duality) recovers exact $2 + 4 = 6$ task rank across all 5 seeds on pre-contact 2-stage Pick-and-Insert (${b10a["mean_2stage_pick_insert_success_pct"]["v10_kalman_minimal_realization"]:.1f}\% \pm {b10a["std_2stage_pick_insert_success_pct"]["v10_kalman_minimal_realization"]:.1f}\%$ vs.\ {b10a["mean_2stage_pick_insert_success_pct"]["v09_pure_controllability"]:.1f}\% pure $W_H$ and {b10a["mean_2stage_pick_insert_success_pct"]["isotropic_sigreg_idm"]:.1f}\% \texttt{{SIGReg + IDM}}, 1.2\% vs.\ 91.8\% nuisance) while reaching ${b10b["mean_closedloop_goal_iou_pct"]["v10_lerobot_kalman_minimal"]:.1f}\% \pm {b10b["std_closedloop_goal_iou_pct"]["v10_lerobot_kalman_minimal"]:.1f}\%$ closed-loop \texttt{{DINOv2}} \texttt{{PushT}} polygon IoU (vs.\ {b10b["mean_closedloop_goal_iou_pct"]["spotlight_sigreg_idm"]:.1f}\% \texttt{{Spotlight + SIGReg}}, {b10b["mean_closedloop_goal_iou_pct"]["lewm_avgpool_sigreg"]:.1f}\% \texttt{{LeWM}}, and {b10b["mean_closedloop_goal_iou_pct"]["v09_lerobot_pure_ctrl"]:.1f}\% 1-step pusher-only $W_H$, lifting resting block subspace $R^2$ from $-0.030$ to $+0.258$ at 4.8\% shifted-room nuisance).
\end{{abstract}}

\section{{Introduction and Scope Separation}}
Self-supervised world models learn compact state representations from high-dimensional camera streams by predicting future latent embeddings rather than reconstructing raw pixels~\cite{{assran2023ijepa,zhou2024dinowm,terver2026ebjepa,maes2026lewm}}. While isotropic variance-covariance regularization~\cite{{balestriero2025lejepa}} prevents constant collapse in static image recognition, closed-loop physical control imposes asymmetric geometric constraints on the latent manifold.

To keep machine-checked algebra separate from non-convex deep-learning experiments, Section~2 summarizes all 12 kernel-checked Lean 4.36.0 theorems (compiled under \texttt{{-DwarningAsError=true}} with zero external Mathlib dependencies, zero \texttt{{sorry}} tokens, zero \texttt{{native\_decide}} calls, and only core \texttt{{propext}} and \texttt{{Quot.sound}} axioms). Sections~3 through~6 report deterministic 5-seed empirical benchmarks (seeds \texttt{{11, 23, 37, 53, 71}}) on PyTorch 2.x, Meta \texttt{{DINOv2-S/14}}~\cite{{oquab2024dinov2}}, MuJoCo \texttt{{dm\_control}}~\cite{{tassa2018dmcontrol}}, \texttt{{pymunk}} contact physics~\cite{{chi2023diffusion}}, and real recorded Hugging Face \texttt{{LeRobot}} Parquet datasets~\cite{{cadene2026lerobot,zhao2023aloha}}. Section~7 documents residual limitations.

\section{{Machine-Checked Formal Foundations (Lean 4.36.0, Theorems 1 to 12)}}
Table~\ref{{tab:lean}} lists the 10 verified top-level Lean proof declarations covering Theorems~1 through~12 in \texttt{{lean/declarations.tsv}}, audited in continuous integration by \texttt{{scripts/verify\_lean\_zero\_sorry.py}}.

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

\textbf{{Summary of Theorems 4 through 12 added since \texttt{{v0.1.0}}:}}
\begin{{itemize}}
  \item \textbf{{Topological pocket blindness \& block-sum drift diagnosis (Theorems 4--5, \texttt{{v0.2.0}}):}} Inside any open dead-end pocket prior to wall contact, 1-step forward-inverse discrepancy vanishes while Euclidean goal distance shrinks toward the trap. Over $k \ge 2$ steps, per-step inverse dynamics fails under zero-sum perturbations $(a_1 + \delta, a_2 - \delta)$, whereas action block-sums isolate physical force drift from visual OOD shifts.
  \item \textbf{{Closed-manifold global cancellation (Theorem 6, \texttt{{v0.3.0}}):}} Around any periodic rotary cycle $h_N = h_0$ on $S^1$, global linear control Jacobians sum identically to zero, motivating multi-chart \texttt{{AtlasGramReg}}.
  \item \textbf{{Persistent-background escape \& multi-dimensional clutter dominance (Theorems 7--8, \texttt{{v0.4.0}}):}} Whenever background persistence exceeds controllable state persistence ($r_A < r_D$)~\cite{{chen2026fail}}, every action-blind marginal JEPA prefers the uncontrollable background. Adding an IDM while keeping isotropic \texttt{{SIGReg}}~\cite{{li2026a2jepa}} still populates the remaining $K_{{\text{{null}}}}$ channels with unit-variance clutter, whereas \texttt{{Balanced-GramReg}} nullspace quenching restores controllable dominance.
  \item \textbf{{Symmetric bifurcation $L_2$ collapse \& subspace flow isolation (Theorem 9, \texttt{{v0.6.0}}):}} Across any symmetric split $\{{z_0 + \Delta, z_0 - \Delta\}}$ ($\Delta \ne 0$), $L_2$ risk decomposes as $2(\hat{{z}} - z_0)^2 + 2\Delta^2$, forcing deterministic predictors onto the midpoint $z_0$, whereas Rectified Flow Matching~\cite{{lipman2023flow,liu2023rectified}} inside Procrustes-anchored~\cite{{schonemann1966procrustes}} $U_{{\text{{ctrl}}}}$ achieves zero branch bias and zero ambient nullspace diffusion.
  \item \textbf{{Noisy-TV hijack, Marchenko-Pastur auto-rank, and ambient visitation invariance (Theorems 10--11, \texttt{{v0.7.0}}--\texttt{{v0.8.0}}):}} Ambient prediction-error curiosity~\cite{{pathak2017icm,burda2019rnd}} is hijacked whenever $K_{{\text{{null}}}} \cdot \text{{tv\_noise}} > \delta_{{\text{{frontier}}}}$, whereas projecting surprise onto $U_{{\text{{ctrl}}}}$ assigns exact zero reward to $\ker W_H$. Studentizing $W_{{\text{{SNR}}}} = M W_H M$ against residual innovation precision separates controllable modes above the Marchenko-Pastur Wishart upper edge~\cite{{marchenko1967}} without an oracle \texttt{{subspace\_dim}} hint, and storing visitation memory in raw ambient coordinates preserves exact isometric distances under orthogonal basis rotations.
  \item \textbf{{Kalman minimal-realization controllability-observability duality (Theorem 12, \texttt{{v1.0.0}}--\texttt{{v1.0.1}}):}} Prior to gripper contact, resting tabletop objects satisfy $w_{{\text{{obj}}}} \le \tau_w$ in $W_H$ and are discarded by pure controllability masking (incurring grasping regret $c_{{\text{{obj}}}}^2 v_{{\text{{obj}}}} > 0$). Unifying controllable modes with Wachter/Marchenko-Pastur canonical causal observability modes~\cite{{kalman1960,wachter1980}} ($(w > \tau_w) \lor (o > \tau_o)$) retains actuated joints, rescues pre-contact task manipulands, and quenches true $\ker W_H \cap \ker O_H$ clutter.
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

\section{{Limitations and Residual Scope}}
\begin{{enumerate}}
  \item \textbf{{Small-sample high-DoF covariance variance on 10-episode \texttt{{ALOHA}}:}} On \texttt{{lerobot/aloha\_sim\_insertion\_human\_image}} (10 training demonstrations across 14 joints, where both peg and socket are held in-gripper for $\sim 85\%$ of frames), empirical $24\times 24$ covariance noise leaves \texttt{{v0.9.0}} 2.6~pp behind the unquenched \texttt{{Spotlight + SIGReg + IDM}} ablation on 1-step Top-1 retrieval (22.8\% vs.\ 25.4\%) while achieving lower background nuisance (7.6\% vs.\ 9.4\%, and 2.0\% vs.\ 24.3\% on 160-episode \texttt{{lerobot/pusht\_image}}).
  \item \textbf{{3D bimanual closed-loop simulation \& physical hardware validation:}} While \texttt{{v1.0.1}} executes live multi-step closed-loop physics rollouts on 3D MuJoCo \texttt{{dm\_control}} and 2D \texttt{{pymunk}} \texttt{{PushT}}, our 14-DoF bimanual \texttt{{ALOHA}} evaluation uses offline held-out human Parquet trajectories composited over dynamic video backgrounds rather than live \texttt{{gym-aloha}} or physical ViperX hardware execution.
  \item \textbf{{Formal vs.\ non-convex SGD boundary:}} Our 12 Lean 4.36.0 theorems prove exact algebraic and spectral properties of the objective targets and subspace projections; they do not guarantee global convergence of non-convex neural network training under AdamW.
\end{{enumerate}}

\begin{{thebibliography}}{{99}}
\bibitem{{assran2023ijepa}} M.~Assran, Q.~Duval, I.~Misra, P.~Bojanowski, P.~Vincent, M.~Rabbat, Y.~LeCun, and N.~Ballas. Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA). In \emph{{CVPR}}, 2023 (arXiv:2301.08243).
\bibitem{{balestriero2025lejepa}} R.~Balestriero and Y.~LeCun. LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics. Preprint, arXiv:2511.08544, 2025.
\bibitem{{boissiere2026gramreg}} M.~Boissiere. Balanced-GramReg: Reconciling Collapse Prevention and Unstable Continuous Control in Joint-Embedding Predictive Architectures. Zenodo Preprint, DOI: \texttt{{10.5281/zenodo.25316851}}, 2026.
\bibitem{{burda2019rnd}} Y.~Burda, H.~Edwards, A.~Storkey, and O.~Klimov. Exploration by Random Network Distillation. In \emph{{ICLR}}, 2019 (arXiv:1810.12894).
\bibitem{{cadene2026lerobot}} R.~Cadene, S.~Alibert, A.~Soare, Q.~Gallouedec, A.~Zouitine, S.~Palma, et~al., and T.~Wolf. LeRobot: State-of-the-art Machine Learning for Real-World Robotics in PyTorch. Hugging Face Open-Source Repository, \url{{https://github.com/huggingface/lerobot}}, 2024--2026.
\bibitem{{chen2026fail}} T.~Chen. Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical Impossibility Result for Predictive Representation Learning. Preprint, arXiv:2612.26987, Dec.\ 2026.
\bibitem{{chi2023diffusion}} C.~Chi, Z.~Xu, S.~Feng, E.~Cousineau, Y.~Du, B.~Burchfiel, R.~Tedrake, and S.~Song. Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. In \emph{{RSS}}, 2023 (arXiv:2303.04137).
\bibitem{{kalman1960}} R.~E.~Kalman. On the General Theory of Control Systems. In \emph{{Proc.\ 1st IFAC World Congress}}, vol.~1, pp.~481--492, 1960.
\bibitem{{li2026a2jepa}} J.~Li, Y.~Shen, M.~Huang, B.~Yang, J.~Ma, Z.~Yu, S.~Cui, and C.~Zhang. A2-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models. Preprint, arXiv:2612.28528, Dec.\ 2026.
\bibitem{{lipman2023flow}} Y.~Lipman, R.~T.~Q.~Chen, H.~Ben-Hamu, M.~Nickel, and M.~Le. Flow Matching for Generative Modeling. In \emph{{ICLR}}, 2023 (arXiv:2210.02747).
\bibitem{{liu2023rectified}} X.~Liu, C.~Gong, and Q.~Liu. Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. In \emph{{ICLR}}, 2023 (arXiv:2209.03003).
\bibitem{{maes2026lewm}} L.~Maes, Q.~Le~Lidec, D.~Scieur, Y.~LeCun, and R.~Balestriero. LeWorldModel \& stable-worldmodel. Preprints, arXiv:2603.19312 and arXiv:2605.21800, 2026.
\bibitem{{marchenko1967}} V.~A.~Marchenko and L.~A.~Pastur. Distribution of Eigenvalues for Some Sets of Random Matrices. \emph{{Mat.\ Sb.}}, 72(4):507--536, 1967.
\bibitem{{oquab2024dinov2}} M.~Oquab, T.~Darcet, T.~Moutakanni, H.~Vo, M.~Szafraniec, et~al., and P.~Bojanowski. DINOv2: Learning Robust Visual Features without Supervision. \emph{{TMLR}}, 2024 (arXiv:2304.07193).
\bibitem{{pathak2017icm}} D.~Pathak, P.~Agrawal, A.~A.~Efros, and T.~Darrell. Curiosity-driven Exploration by Self-supervised Prediction. In \emph{{ICML}}, 2017 (arXiv:1705.05363).
\bibitem{{schonemann1966procrustes}} P.~H.~Schonemann. A Generalized Solution of the Orthogonal Procrustes Problem. \emph{{Psychometrika}}, 31(1):1--10, 1966.
\bibitem{{sun2026sadl}} J.~Sun, Y.~Feng, M.~Liu, H.~Xu, L.~Ye, Z.~Han, et~al., and G.~Zhang. SADL: On the Demand-Supply Geometry of Representation Collapse. Preprint, arXiv:2611.21596, 2026.
\bibitem{{tassa2018dmcontrol}} Y.~Tassa, Y.~Doron, A.~Muldal, T.~Erez, Y.~Li, et~al., and M.~Riedmiller. DeepMind Control Suite. Technical Report, arXiv:1801.00690, 2018.
\bibitem{{terver2026ebjepa}} B.~Terver, R.~Balestriero, M.~Dervishi, D.~Fan, Q.~Garrido, et~al., Y.~LeCun, and A.~Bar. EB-JEPA: A Lightweight Library for Energy-Based JEPAs. Preprint, arXiv:2602.03604, 2026.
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
