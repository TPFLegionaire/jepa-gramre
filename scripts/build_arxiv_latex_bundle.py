"""Deterministic arXiv LaTeX Source Bundle Builder (`jepa-gramreg v1.4.0`).

Generates a flat-root `.zip` archive (`docs/papers/Boissiere_2026_Kalman_JEPA_arXiv_Source.zip`)
containing `main.tex` (standard TeX Live 2025/2026 `article` class with zero external `.sty` files
and inline `thebibliography` so arXiv's server requires no BibTeX `.bbl` step) plus all 12 PNG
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
    v12 = _load_json("v12_hjepa_detour_results.json")
    v13_mj = _load_json("v13_mujoco_dualcam_occlusion_results.json")
    v13_so = _load_json("v13_real_so101_hardware_results.json")
    v14_so = _load_json("v14_real_so101_stereo_results.json")
    v14_mj = _load_json("v14_mujoco_3d_stereo_results.json")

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

    b12a = v12["benchmark_2a_16d_u_trap_detour"]
    b12b = v12["benchmark_2b_visual_barrier_puck_detour"]

    so14_reg = v14_so["regimes"]
    mj14_reg = v14_mj["regimes"]

    lean_rows = []
    for ln in (REPO_ROOT / "lean" / "declarations.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        if ln.strip():
            thm, fn, decl, axs = ln.split("\t")
            lean_rows.append(
                f"\\texttt{{{_tex_escape_code(thm)}}} & \\texttt{{lean/{_tex_escape_code(fn)}}} & "
                f"\\texttt{{{_tex_escape_code(decl)}}} & \\texttt{{{_tex_escape_code(axs)}}} \\\\"
            )
    lean_table_body = "\n".join(lean_rows)

    methods_14 = [
        ("act_official", "Official \\texttt{ACTPolicy}"),
        ("diffusion_official", "Official \\texttt{DiffusionPolicy}"),
        ("jepa_gramreg_v02_concat", "\\texttt{JEPAGramReg v0.2} (Concat)"),
        ("jepa_gramreg_v03_belief", "\\texttt{JEPAGramReg v0.3} (Cam0 Belief)"),
        ("jepa_gramreg_v04_stereo", "\\textbf{\\texttt{JEPAGramReg v0.4} (3D Stereo)}"),
    ]

    so14_tex_rows = []
    for mk, mlabel in methods_14:
        is_ours = mk == "jepa_gramreg_v04_stereo"
        cl_p = so14_reg["clean_real_dualcam"]["precision_sub_8deg_pct"][mk]["mean"]
        cl_m = so14_reg["clean_real_dualcam"]["joint_mae_deg"][mk]["mean"]
        sh_p = so14_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"][mk]["mean"]
        sh_m = so14_reg["real_lighting_clutter_shift"]["joint_mae_deg"][mk]["mean"]
        up_p = so14_reg["real_up_cam_blackout"]["precision_sub_8deg_pct"][mk]["mean"]
        up_m = so14_reg["real_up_cam_blackout"]["joint_mae_deg"][mk]["mean"]
        sd_p = so14_reg["real_side_cam_blackout"]["precision_sub_8deg_pct"][mk]["mean"]
        du_p = so14_reg["real_intermittent_dual_blackout"]["precision_sub_8deg_pct"][mk]["mean"]
        nu_b = v14_so["blackout_latent_nuisance_pct"][mk]["mean"]
        cells = [
            f"{cl_p:.1f}\\% ({cl_m:.1f}d)",
            f"{sh_p:.1f}\\% ({sh_m:.1f}d)",
            f"{up_p:.1f}\\% ({up_m:.1f}d)",
            f"{sd_p:.1f}\\%",
            f"{du_p:.1f}\\%",
            f"{nu_b:.1f}\\%",
        ]
        if is_ours:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        so14_tex_rows.append(f"{mlabel} & " + " & ".join(cells) + r" \\")
    so14_tex_body = "\n".join(so14_tex_rows)

    mj14_tex_rows = []
    for mk, mlabel in methods_14:
        is_ours = mk == "jepa_gramreg_v04_stereo"
        cl_s = mj14_reg["clean_3d_stereo"]["dock_3d_success_pct"][mk]["mean"]
        cl_e = mj14_reg["clean_3d_stereo"]["terminal_3d_error_cm"][mk]["mean"]
        rw_s = mj14_reg["robowild_3d_shift"]["dock_3d_success_pct"][mk]["mean"]
        tb_s = mj14_reg["robowild_top_blackout"]["dock_3d_success_pct"][mk]["mean"]
        tb_e = mj14_reg["robowild_top_blackout"]["terminal_3d_error_cm"][mk]["mean"]
        sb_s = mj14_reg["robowild_side_blackout"]["dock_3d_success_pct"][mk]["mean"]
        db_s = mj14_reg["robowild_dual_blackout"]["dock_3d_success_pct"][mk]["mean"]
        nu_t = v14_mj["top_blackout_latent_nuisance_pct"][mk]["mean"]
        cells = [
            f"{cl_s:.1f}\\% ({cl_e:.1f}cm)",
            f"{rw_s:.1f}\\%",
            f"{tb_s:.1f}\\% ({tb_e:.1f}cm)",
            f"{sb_s:.1f}\\%",
            f"{db_s:.1f}\\%",
            f"{nu_t:.1f}\\%",
        ]
        if is_ours:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        mj14_tex_rows.append(f"{mlabel} & " + " & ".join(cells) + r" \\")
    mj14_tex_body = "\n".join(mj14_tex_rows)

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

\title{{\textbf{{Contact-Transitive, Multi-Camera Occlusion, and Complementary 3D Stereo Minimal-Realization World Models: Escaping Background Collapse, Symmetric Bifurcations, Noisy-TV Traps, Ego-Shadows, and Camera Blackouts in JEPAs}}}}

\author{{Manuel Boissiere\\
Independent Researcher, United Kingdom\\
ORCID: \href{{https://orcid.org/0009-0002-8942-9091}}{{0009-0002-8942-9091}}\\
\small Core Library \& Lean 4.36.0 Proofs: \url{{https://github.com/TPFLegionaire/jepa-gramre}}\\
\small LeRobot Policy Plugin: \url{{https://github.com/TPFLegionaire/lerobot_policy_jepa_gramreg}}\\
\small Interactive Space: \url{{https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg}}\\
\small Visual Colab: \url{{https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb}}
}}

\date{{December 23, 2026 (\texttt{{jepa-gramreg v1.4.0}} / \texttt{{lerobot\_policy\_jepa\_gramreg v0.4.0}})}}

\begin{{document}}
\maketitle

\begin{{abstract}}
Joint-Embedding Predictive Architectures (JEPAs) prevent representation collapse via isotropic covariance penalties (\texttt{{VICReg}}, \texttt{{SIGReg}}) that force unit variance across all $D$ latent axes. Building on \texttt{{Balanced-GramReg}} (\texttt{{v0.1.0}}, Zenodo \texttt{{10.5281/zenodo.25316851}})~\cite{{boissiere2026gramreg}}, we show that scaling self-supervised world models to multi-room exploration, non-convex barrier detours, pretrained Vision Transformers (\texttt{{DINOv2}}/\texttt{{DINOv3}}), reward-free random play, and physical multi-camera robot arms exposes ten distinct failure walls: (1) slow-background global optima~\cite{{chen2026fail}} and multi-dimensional background dominance in \texttt{{SIGReg + IDM}} models~\cite{{li2026a2jepa}}; (2) spatial dilution of thin manipulators under \texttt{{1x1 AvgPool}} token readouts; (3) deterministic $L_2$ midpoint collapse across symmetric contact bifurcations; (4) Noisy-TV addiction during online curiosity-driven data collection; (5) dependence on oracle controllable rank hints; (6) pre-contact passive-object blindness ($B_z = 0$ prior to grasp); (7) reward-free random-play object blindness and holonomic ego-shadow illusions; (8) slow-distractor macro hijacking and dead-end U-pocket barrier trapping in hierarchical planners (\texttt{{H-JEPA}})~\cite{{hjepa2026}}; (9) out-of-distribution collapse of unweighted multi-camera concatenation under lens occlusion or USB webcam dropout; and (10) primary-camera optical-axis depth foreshortening, cross-camera differential glare amplification, and scalar-precision shrinkage bias in multi-view 3D spatial control.

We present \texttt{{jepa-gramreg v1.4.0}} and \texttt{{lerobot\_policy\_jepa\_gramreg v0.4.0}}, unifying 16 machine-checked Lean 4.36.0 theorems (\texttt{{0 sorry}}, \texttt{{0 native\_decide}}, \texttt{{0}} custom axioms) with modular MIT-licensed PyTorch layers. Across 5 seeds (\texttt{{11, 23, 37, 53, 71}}) on an NVIDIA RTX 3090: \texttt{{SupplyCoupledBalancedGramReg}} escapes the 10,000-background persistence trap ({b04a["mean_shifted_bg_acc_pct"]["gramreg_v04_supply_idm"]:.1f}\% vs.\ {b04a["mean_shifted_bg_acc_pct"]["lewm_sigreg"]:.2f}\% \texttt{{LeWM}}) and achieves 100.0\% 5/5-seed 180-degree RGB swing-up; \texttt{{DINOv2ControlAdapter}} lifts 3D MuJoCo \texttt{{reacher-easy}} shifted-background reach $5.0\times$ over \texttt{{SIGReg}}; \texttt{{GramianSubspaceFlowPredictor}} resolves bimodal \texttt{{PushT}} docking ({b06b["mean_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]:.1f}\% vs.\ {b06b["mean_dual_dock_iou_pct"]["det_l2_gramreg_v05"]:.1f}\% $L_2$ IoU, 0.00000 nullspace noise); \texttt{{GramianCuriosityExplorer}} reaches ${b07b["mean_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}\% \pm {b07b["std_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}\%$ shifted-background visual arena goals vs.\ {b07b["mean_downstream_visual_reach_pct"]["ambient_curiosity"]:.1f}\% ambient curiosity; \texttt{{ContactTransitiveGramReg}} (\texttt{{CTC-JEPA}}, Theorem~13) outperforms 8 contemporary JEPA families on 100\% reward-free random play (${b11a["mean_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}\% \pm {b11a["std_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}\%$ vs.\ $0.0\%$--$0.6\%$); \texttt{{HierarchicalGramianPlanner}} (Theorem~14) lifts 16D U-pocket detour escape under $25\times$ slow drift from $0.00\%$--$0.94\%$ to ${b12a["u_trap_escape_success_pct"]["h_gramreg_v12"]["mean"]:.2f}\% \pm {b12a["u_trap_escape_success_pct"]["h_gramreg_v12"]["std"]:.2f}\%$ (99.82\% physical purity); and complementary 3D stereo belief fusion (\texttt{{infer\_complementary\_stereo\_subspace}} + directional \texttt{{KalmanWorldBeliefFilter}} + \texttt{{LocalRetinaContrastNorm}}, Theorems~15--16) validates on real physical \texttt{{LeRobot}} \texttt{{SO-101}} 6-DoF dual-webcam hardware (\texttt{{lerobot/svla\_so101\_pickplace}}, 11,939 AV1 frames), reaching {so14_reg["clean_real_dualcam"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% Clean sub-8-deg precision while winning \#1 in $<8.0^\circ$ joint precision across all 5/5 seeds on Room Lighting/Glare/Clutter Shift ({so14_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% vs.\ {so14_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"]["diffusion_official"]["mean"]:.2f}\% \texttt{{DiffusionPolicy}} and {so14_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"]["act_official"]["mean"]:.2f}\% \texttt{{ACTPolicy}}), Overhead Webcam Blackout ({so14_reg["real_up_cam_blackout"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\%, {so14_reg["real_up_cam_blackout"]["joint_mae_deg"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}~deg mean MAE), Side Webcam Blackout ({so14_reg["real_side_cam_blackout"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\%), and Dual-Webcam Blackout ({so14_reg["real_intermittent_dual_blackout"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\%, {v14_so["blackout_latent_nuisance_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% mean blackout nuisance, 4/5 seeds), alongside 3D \texttt{{MuJoCo 4.2.0}} 6-DoF complementary stereo spatial docking ({mj14_reg["clean_3d_stereo"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% Clean, {mj14_reg["robowild_3d_shift"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% Full 3D \texttt{{RoboWild}}, {mj14_reg["robowild_top_blackout"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% Overhead Blackout, and {mj14_reg["robowild_dual_blackout"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% Dual Blackout).
\end{{abstract}}

\section{{Introduction and Scope Separation}}
Self-supervised world models learn compact state representations from high-dimensional camera streams by predicting future latent embeddings rather than reconstructing raw pixels~\cite{{assran2023ijepa,zhou2024dinowm,sobal2025pldm,terver2026ebjepa,maes2026lewm}}. While isotropic variance-covariance regularization~\cite{{balestriero2025lejepa}}, task-prior identifiability analyses~\cite{{klindt2026ident}}, and recent non-isotropic, sparse, slowness, displacement, action-grounded, compositional, or pure inverse-dynamics formulations~\cite{{ivashkov2026smwm,kuang2026lpwm,karmann2026motionjepa,murphy2026hamiltonian,byrd2026cfjepa,das2026polarreg,ren2026svreg,toso2026unstable,cali2026,cowm2026}} prevent constant collapse, closed-loop physical control under clutter, passive multi-object contact, ego-motion cast shadows, non-convex barrier detours, and multi-camera occlusions imposes asymmetric system-theoretic constraints on the latent manifold.

To keep machine-checked algebra separate from non-convex deep-learning experiments, Section~2 summarizes all 16 kernel-checked Lean 4.36.0 theorems (compiled across 73 Lake jobs under \texttt{{-DwarningAsError=true}} with zero external Mathlib dependencies, zero \texttt{{sorry}} tokens, zero \texttt{{native\_decide}} calls, and only core \texttt{{propext}} and \texttt{{Quot.sound}} axioms). Sections~3 through~10 report deterministic 5-seed empirical benchmarks (seeds \texttt{{11, 23, 37, 53, 71}}, \texttt{{ddof=0}}) across PyTorch 2.x, Meta \texttt{{DINOv2-S/14}}~\cite{{oquab2024dinov2}}, 3D \texttt{{MuJoCo 4.2.0}}~\cite{{tassa2018dmcontrol}}, \texttt{{pymunk}} contact physics~\cite{{chi2023diffusion}}, and official Hugging Face \texttt{{LeRobot}} datasets including real physical \texttt{{SO-101}} 6-DoF dual-webcam hardware recordings~\cite{{cadene2026lerobot,zhao2023aloha}}. Section~11 documents residual limitations.

\section{{Machine-Checked Formal Foundations (Lean 4.36.0, Theorems 1 to 16)}}
Table~\ref{{tab:lean}} lists the 14 verified top-level Lean proof declarations covering Theorems~1 through~16 in \texttt{{lean/declarations.tsv}}, audited in continuous integration by \texttt{{scripts/verify\_lean\_zero\_sorry.py}}.

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{Machine-checked Lean 4.36.0 kernel declarations (\texttt{{0 sorry}}, \texttt{{0 native\_decide}}, \texttt{{0}} custom axioms).}}
\label{{tab:lean}}
\begin{{tabular}}{{@{{}}p{{0.17\textwidth}}p{{0.24\textwidth}}p{{0.37\textwidth}}p{{0.17\textwidth}}@{{}}}}
\toprule
\textbf{{Theorem}} & \textbf{{Lean Proof File}} & \textbf{{Kernel Declaration}} & \textbf{{Kernel Axioms}} \\
\midrule
{lean_table_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\textbf{{Summary of Theorems 4 through 16 added since \texttt{{v0.1.0}}:}}
\begin{{itemize}}
  \item \textbf{{Identifiable block-sum drift diagnosis (Theorems 4--5, \texttt{{v0.2.0}}):}} Inside any open dead-end pocket prior to wall contact, 1-step forward-inverse discrepancy vanishes, and over $k \ge 2$ steps per-step inverse dynamics fails under zero-sum perturbations $(a_1 + \delta, a_2 - \delta)$, whereas action block-sums~\cite{{tian2026roundtrip}} isolate physical force drift from visual OOD shifts.
  \item \textbf{{Closed-manifold global cancellation (Theorem 6, \texttt{{v0.3.0}}):}} Around any periodic rotary cycle $h_N = h_0$ on $S^1$, global linear control Jacobians sum identically to zero, motivating multi-chart \texttt{{AtlasGramReg}}.
  \item \textbf{{Persistent-background escape \& multi-dimensional clutter dominance (Theorems 7--8, \texttt{{v0.4.0}}):}} Whenever background persistence exceeds controllable state persistence ($r_A < r_D$)~\cite{{chen2026fail}}, action-blind marginal JEPAs prefer the background, and adding an IDM while keeping isotropic \texttt{{SIGReg}}~\cite{{li2026a2jepa}} still populates $K_{{\text{{null}}}}$ channels with unit-variance clutter, whereas \texttt{{Balanced-GramReg}} nullspace quenching restores controllable dominance.
  \item \textbf{{Symmetric bifurcation $L_2$ collapse \& subspace flow isolation (Theorem 9, \texttt{{v0.6.0}}):}} Across any symmetric split $\{{z_0 + \Delta, z_0 - \Delta\}}$ ($\Delta \ne 0$), $L_2$ risk forces deterministic predictors onto midpoint $z_0$, whereas Rectified Flow Matching~\cite{{lipman2023flow,liu2023rectified}} inside Procrustes-anchored~\cite{{schonemann1966procrustes}} $U_{{\text{{ctrl}}}}$ achieves zero branch bias and zero ambient nullspace diffusion.
  \item \textbf{{Noisy-TV hijack, Marchenko-Pastur auto-rank, and ambient visitation invariance (Theorems 10--11, \texttt{{v0.7.0}}--\texttt{{v0.8.0}}):}} Projecting prediction-error curiosity~\cite{{pathak2017icm,burda2019rnd}} onto $U_{{\text{{ctrl}}}}$ assigns zero reward to $\ker W_H$, studentized $W_{{\text{{SNR}}}} = M W_H M$ thresholding above the Marchenko-Pastur Wishart upper edge~\cite{{marchenko1967}} recovers exact discrete rank without hints, and raw ambient visitation storage preserves isometric distances under orthogonal basis rotations.
  \item \textbf{{Kalman minimal-realization controllability-observability duality (Theorem 12, \texttt{{v1.0.0}}--\texttt{{v1.0.1}}):}} Prior to gripper contact, resting objects satisfy $w_{{\text{{obj}}}} \le \tau_w$ and are erased by pure $W_H$ masking; unifying $W_H$ with Wachter/Marchenko-Pastur canonical causal observability~\cite{{kalman1960,wachter1980}} rescues pre-contact task manipulands while quenching $\ker W_H \cap \ker O_H$.
  \item \textbf{{Contact-transitive controllability \& holonomic ego-shadow immunity (Theorem 13, \texttt{{v1.1.0}}):}} Under undirected random play ($o_{{\text{{obj}}}} \le \tau_o$), Contact-Transitive Controllability prunes memoryless holonomic ego-shadows ($h_{{\text{{sh}}}} \le \tau_h$), rescues sparse-contact passive objects ($f_{{\text{{obj}}}} > \tau_f, p_{{\text{{obj}}}} > \tau_p$), rejects bursty Noisy-TVs and slow wallpaper, and strictly generalizes Theorem~12.
  \item \textbf{{Hierarchical Voronoi-witnessed subgoal planning \& slow-distractor immunity (Theorem 14, \texttt{{v1.2.0}}):}} Whenever background drift persistence exceeds physical persistence above $\tau_{{\text{{slow}}}}$ ($p_{{\text{{bg}}}} > p_{{\text{{world}}}} > \tau_{{\text{{slow}}}}$), ambient slow-feature \texttt{{H-JEPA}}~\cite{{hjepa2026}} selects background drift whereas $U_{{\text{{world}}}}$-projected macro selection assigns $0$ to $\ker W_H$ and uniquely selects the physical mode; across any barrier cut where no observed transition crosses (\texttt{{NoTransitionCrossesBarrier}}), no Voronoi-witnessed edge tunnels through the barrier; two-hop geodesic cost-to-go strictly descends at dead-end walls where greedy Euclidean control stalls; and $U_{{\text{{ctc}}}}$ goal projection eliminates mismatched goal ego-pose regret.
  \item \textbf{{Multi-camera occlusion belief filtering \& object permanence in $U_{{\text{{world}}}}$ (Theorem 15, \texttt{{v1.3.0}}):}} With dynamics prior precision $\tau_{{\text{{dyn}}}} > 0$ and auxiliary camera precision $\tau_2 > 0$: unweighted two-camera summation incurs squared residual $\ge M^2 > 0$ under single-camera corruption $|\xi_1| \ge M$; setting $\tau_1 = 0$ makes the posterior numerator identically invariant to arbitrary $\xi_1$; active camera~2 strictly contracts posterior error below open-loop drift $\varepsilon_{{\text{{dyn}}}} \ne 0$; simultaneous dual blackout ($\tau_1 = \tau_2 = 0$) coasts on $\tau_{{\text{{dyn}}}}$ with strictly smaller error than corrupted passthrough ($\varepsilon_{{\text{{dyn}}}}^2 < \xi_1^2$); and $U_{{\text{{world}}}}$-projected velocity eliminates ambient background-change error.
  \item \textbf{{Complementary 3D stereo observability \& anisotropic directional-precision fusion (Theorem 16, \texttt{{v1.4.0}}):}} Across shared axis $w_s$, Camera-0 exclusive axis $w_x$, and Camera-0 foreshortened vertical axis $w_z$ ($|w_z| \ge H_z > 0$): (1) slaving Camera~1 to Camera~0 incurs squared 3D depth error $w_z^2 \ge H_z^2 > 0$; (2) differential test glare $|L_{{\text{{shift}}}}| \ge K\varepsilon$ amplifies antisymmetric cross-view mode energy by $\ge K^2$, whereas action-controlled innovation on $(I - P_{{h_0}}) h_1$ separates vertical control $(b_z u)^2 > 0$ from static lighting offset innovation $(L_{{\text{{shift}}}} - L_{{\text{{shift}}}})^2 = 0$; (3) isotropic scalar precision $\tau_0 > 0$ induces positive vertical shrinkage bias on foreshortened $y_{{0,z}} = 0$, whereas anisotropic directional precision ($\tau_{{0,z}} = 0, \tau_{{1,x}} = 0$) achieves exact $0$ clean 3D residual across $(w_s, w_x, w_z)$; and (4) under Camera-0 blackout ($g_0 = 0$), corruption $(\xi_{{0,s}}, \xi_{{0,x}}, \xi_{{0,z}})$ vanishes identically across all 3 subspaces $(w_s, w_z, w_x)$, Camera~1 contracts $w_z$ below drift $\varepsilon_z \ne 0$, causal prior $\tau_{{\text{{dyn}}}} > 0$ preserves $w_x$ better than zero-collapse ($\varepsilon_x^2 < w_x^2$), and dual blackout ($g_0 = g_1 = 0$) preserves full 3D object permanence.
\end{{itemize}}

\section{{Persistent-Background Escape and Pretrained ViT Adaptation (\texttt{{v0.4.0}} \& \texttt{{v0.5.0}})}}
Coupling BatchNorm-free pre-projector log-determinant capacity $k(H) = (D \log(1+\alpha))^{{-1}} \log\det(I + \alpha \Sigma_{{\text{{LW}}}}(H))$~\cite{{sun2026sadl}} strictly to controllable Gramian demand eliminates seed collapse on 180-degree RGB swing-up (lifting \texttt{{v0.3.0}}'s {b04b["v03_atlas_mean_pct"]:.1f}\% across 5 seeds to {b04b["v04_supply_atlas_mean_pct"]:.1f}\% across all 5/5 seeds, $\cos\theta$ $R^2 = {b04b["v04_cos_theta_r2_mean"]:.3f}$) while escaping the 10,000-background persistence trap at $D = 16$ (${b04a["mean_shifted_bg_acc_pct"]["gramreg_v04_supply_idm"]:.1f}\% \pm {b04a["std_shifted_bg_acc_pct"]["gramreg_v04_supply_idm"]:.2f}\%$ shifted-background stabilization and {b04a["mean_nuisance_variance_pct"]["gramreg_v04_supply_idm"]:.1f}\% nuisance variance vs.\ {b04a["mean_nuisance_variance_pct"]["a2_jepa_sigreg_idm"]:.1f}\% \texttt{{A2-JEPA}} and {b04a["mean_nuisance_variance_pct"]["lewm_sigreg"]:.1f}\% \texttt{{LeWM}}). On a 256-token Patch-ViT~\cite{{zhang2026jepa360}}, replacing \texttt{{1x1 AvgPool}} ($R^2 = {b04c["frozen_avgpool_angle_r2_mean"]:.3f}$, {b04c["frozen_avgpool_control_pct_mean"]:.1f}\% control) with \texttt{{SpatialSoftmaxPool2d}} and visible-patch anchoring reaches $R^2 = {b04c["v04_vit_adapter_angle_r2_mean"]:.3f}$, {b04c["v04_vit_adapter_control_nominal_pct_mean"]:.1f}\% nominal control, and {b04c["v04_vit_adapter_control_ood_lighting_pct_mean"]:.1f}\% OOD shifted-lighting control (Figure~\ref{{fig:v04}}).

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig1_v04_chen_atlas.png}}
\caption{{\texttt{{v0.4.0}} ($n=5$ seeds): (A) 10,000-background persistence escape at $D=16$; (B) 5/5-seed 100.0\% 180-degree RGB swing-up; (C) 256-token Patch-ViT micro-adapter breaking the \texttt{{1x1 AvgPool}} ceiling.}}
\label{{fig:v04}}
\end{{figure}}

On pretrained Meta \texttt{{vit\_small\_patch14\_dinov2.lvd142m}} ($140\times 140$ RGB, $>90\%$ moving video clutter, unseen shifted goal scenes), \texttt{{DINOv2ControlAdapter}} pairs contrast-invariant keypoint coordinates with spotlight-attended sub-patch \texttt{{DINOv2}} value vectors, lifting 3D MuJoCo \texttt{{cartpole-balance}} return from ${b05_cp["mean_norm_return_1000"]["sigreg"]:.1f} \pm {b05_cp["std_norm_return_1000"]["sigreg"]:.1f}$ (\texttt{{SIGReg}}) to ${b05_cp["mean_norm_return_1000"]["v05_gramreg"]:.1f} \pm {b05_cp["std_norm_return_1000"]["v05_gramreg"]:.1f}$ ({b05_cp["mean_nuisance_variance_pct"]["v05_gramreg"]:.1f}\% nuisance), \texttt{{reacher-easy}} shifted-background target reach $5.0\times$ over \texttt{{SIGReg}} ({b05_rc["mean_target_reach_pct"]["v05_gramreg"]:.1f}\% vs.\ {b05_rc["mean_target_reach_pct"]["sigreg"]:.1f}\%), and \texttt{{PushT}} pose decoding from $R^2 = {b05_pt["mean_block_pose_r2"]["sigreg"]:.3f}$ to $R^2 = {b05_pt["mean_block_pose_r2"]["v05_gramreg"]:.3f}$ (Figure~\ref{{fig:v05}}).

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig2_v05_dinov2.png}}
\caption{{\texttt{{v0.5.0}} ($n=5$ seeds, pretrained Meta \texttt{{DINOv2-S/14}}): Closed-loop 3D MuJoCo \texttt{{cartpole-balance}}, shifted-background \texttt{{reacher-easy}}, and 2D rigid-body \texttt{{PushT}} under $>90\%$ dynamic video clutter.}}
\label{{fig:v05}}
\end{{figure}}

\section{{Multimodal Subspace Flow and Noisy-TV-Immune Exploration (\texttt{{v0.6.0}} to \texttt{{v0.8.0}})}}
\texttt{{GramianSubspaceFlowPredictor}} anchors $U_{{\text{{ctrl}}}}$ across SGD updates via orthogonal Procrustes alignment ($R^* = P Q^\top \in O(d)$) and integrates a 12-step Heun Rectified Flow ODE strictly inside $U_{{\text{{ctrl}}}}$, lifting 16D bifurcation-corridor safe goal reach $8.0\times$ over deterministic $L_2$ (${b06a["mean_safe_goal_pct"]["subspace_flow_gramreg_v06"]:.1f}\% \pm {b06a["std_safe_goal_pct"]["subspace_flow_gramreg_v06"]:.1f}\%$ vs.\ ${b06a["mean_safe_goal_pct"]["det_l2_gramreg_v05"]:.1f}\%$, {b06a["mean_nullspace_generative_spread"]["subspace_flow_gramreg_v06"]:.5f} nullspace spread) and lifting \texttt{{DINOv2-S/14}} Dual-Dock \texttt{{PushT}} IoU $2.91\times$ ({b06b["mean_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]:.1f}\% vs.\ {b06b["mean_dual_dock_iou_pct"]["det_l2_gramreg_v05"]:.1f}\%, Figure~\ref{{fig:v06}}).

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig3_v06_subspace_flow.png}}
\caption{{\texttt{{v0.6.0}} ($n=5$ seeds): Procrustes-anchored \texttt{{GramianSubspaceFlowPredictor}} resolving symmetric contact bifurcations on the 16D corridor and \texttt{{DINOv2-S/14}} Dual-Dock \texttt{{PushT}}.}}
\label{{fig:v06}}
\end{{figure}}

\texttt{{GramianCuriosityExplorer}} restricts ensemble heteroscedastic Shannon information gain and kinetic-gated Mahalanobis + RBF novelty strictly to $U_{{\text{{ctrl}}}}$, reaching 92.2\% vs.\ 1.7\% matched \texttt{{Ambient}} on the 16D Noisy-TV plant in \texttt{{v0.8.0}} with zero-hint Marchenko-Pastur auto-rank (\texttt{{subspace\_dim=None}}, exact ranks \texttt{{[2, 2, 2, 2, 2]}}) and ${b07b["mean_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}\% \pm {b07b["std_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}\%$ zero-shot shifted-background outer-room goals on the \texttt{{DINOv2-S/14}} 4-quadrant visual arena vs.\ {b07b["mean_downstream_visual_reach_pct"]["ambient_curiosity"]:.1f}\% ambient curiosity (Figure~\ref{{fig:v07}}).

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig4_v07_curiosity.png}}
\caption{{\texttt{{v0.7.0}} ($n=5$ seeds): Autonomous online exploration escaping the Noisy-TV trap on the 16D two-regime plant and pretrained \texttt{{DINOv2-S/14}} 4-quadrant visual arena.}}
\label{{fig:v07}}
\end{{figure}}

\section{{Real Recorded Hugging Face \texttt{{LeRobot}} Camera Benchmarks (\texttt{{v0.9.0}})}}
Table~\ref{{tab:lerobot}} and Figure~\ref{{fig:v09}} report 5-seed evaluations of \texttt{{LeRobotGramRegWorldModel}} on official human-teleoperated Parquet shards held out strictly by \texttt{{episode\_index}} under unseen shifted goal backgrounds.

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
\includegraphics[width=0.96\textwidth]{{fig5_v09_lerobot.png}}
\caption{{\texttt{{v0.9.0}} ($n=5$ seeds): 4-way ablation decoupling \texttt{{DINOv2}} spotlight pooling from \texttt{{GramReg}} covariance shaping on \texttt{{pusht\_image}} and 14-DoF \texttt{{ALOHA}}.}}
\label{{fig:v09}}
\end{{figure}}

\section{{Kalman Minimal-Realization Duality and Closed-Loop Execution (\texttt{{v1.0.0}} \& \texttt{{v1.0.1}})}}
\texttt{{KalmanMinimalGramReg}} and \texttt{{infer\_kalman\_task\_subspace}} (Theorem~12) augment $U_{{\text{{ctrl}}}}$ with orthogonal directions in $U_{{\text{{ctrl}}}}^\perp$ exceeding the Wachter/Marchenko-Pastur extreme-value null edge~\cite{{kalman1960,wachter1980}}, recovering exact $2+4=6$ task rank across all 5 seeds on 16D 2-stage pre-contact Pick-and-Insert (${b10a["mean_2stage_pick_insert_success_pct"]["v10_kalman_minimal_realization"]:.1f}\% \pm {b10a["std_2stage_pick_insert_success_pct"]["v10_kalman_minimal_realization"]:.1f}\%$ vs.\ {b10a["mean_2stage_pick_insert_success_pct"]["v09_pure_controllability"]:.1f}\% pure $W_H$, 1.2\% vs.\ 91.8\% nuisance) and reaching ${b10b["mean_closedloop_goal_iou_pct"]["v10_lerobot_kalman_minimal"]:.1f}\% \pm {b10b["std_closedloop_goal_iou_pct"]["v10_lerobot_kalman_minimal"]:.1f}\%$ closed-loop \texttt{{DINOv2-S/14}} \texttt{{PushT}} IoU (4.8\% vs.\ 42.8\% and 99.4\% nuisance, Figure~\ref{{fig:v10}}).

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig6_v10_kalman.png}}
\caption{{\texttt{{v1.0.1}} ($n=5$ seeds): (A) 16D $O(16)$ 2-stage pre-contact Pick-and-Insert recovering exact $2+4=6$ task rank; (B) live 22-step closed-loop \texttt{{DINOv2-S/14}} \texttt{{PushT}} rollouts; (C) paired-frame background nuisance share.}}
\label{{fig:v10}}
\end{{figure}}

\section{{Contact-Transitive Controllability and 9-Way Random-Play Evaluation (\texttt{{v1.1.0}})}}
\texttt{{ContactTransitiveGramReg}} (\texttt{{CTC-JEPA}}, Theorem~13) unmixes holonomic shadows via $H$-step Hankel residuals and extracts contact-transitive objects above the Fisher-Wachter ratio $F_{{\text{{CTC}}}} > \tau_F$ with precision-dual oblique normal-equation preconditioning. Table~\ref{{tab:ctc}} and Figure~\ref{{fig:v11}} summarize the 5-seed 9-method comparison.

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

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig7_v11_ctc_9way.png}}
\caption{{\texttt{{v1.1.0}} ($n=5$ seeds, 9-way head-to-head): (A) $16\text{{D}}\to 8\text{{D}}$ $O(16)$ random-play 2-object reach; (B) clutter and cast-shadow contamination; (C) pretrained \texttt{{DINOv2-S/14}} off-axis random-play closed-loop \texttt{{PushT}}.}}
\label{{fig:v11}}
\end{{figure}}

\section{{Hierarchical Voronoi-Witnessed Subgoal Detours (\texttt{{v1.2.0}}, Theorem 14)}}
\texttt{{HierarchicalGramianPlanner}} restricts macro landmark clustering strictly to $U_{{\text{{world}}}} = U_{{\text{{ctrl}}}} \oplus U_{{\text{{ctc}}}}$, verifies k-NN midpoint sample density to prevent Voronoi shortcut tunneling across unvisited barriers, solves all-pairs tropical min-plus Bellman shortest paths in $O(\lceil\log_2 V\rceil)$ GPU matrix squarings with IEEE \texttt{{inf}} disconnected-component safety, and selects Chew~\cite{{chew1989}} Delaunay-consistent ($1.38 > 4/\pi$) lookahead subgoals while unifying contact-free flight via \texttt{{min\_contact\_event\_fraction = 0.015}}. Across 5 seeds on the 16D $O(16)$-mixed Dead-End U-Pocket under $25\times$ $0.998$ slow AR(1) drift and flipped quadratic glare (0 demonstrations, Figure~\ref{{fig:v12}}), \texttt{{HierarchicalGramianPlanner}} lifts U-pocket escape from 0.00\% (\texttt{{Greedy Subspace MPC}}, \texttt{{Subspace Flow}}, \texttt{{Ambient SFA H-JEPA}}) and ${b12a["u_trap_escape_success_pct"]["lewm_sigreg_hjepa"]["mean"]:.2f}\% \pm {b12a["u_trap_escape_success_pct"]["lewm_sigreg_hjepa"]["std"]:.2f}\%$ (\texttt{{LeWM-SIGReg + H}}) to \textbf{{${b12a["u_trap_escape_success_pct"]["h_gramreg_v12"]["mean"]:.2f}\% \pm {b12a["u_trap_escape_success_pct"]["h_gramreg_v12"]["std"]:.2f}\%$}} ({b12a["macro_subspace_true_xy_r2_pct"]["h_gramreg_v12"]["mean"]:.2f}\% macro physical purity vs.\ {b12a["macro_subspace_true_xy_r2_pct"]["ambient_sfa_hjepa"]["mean"]:.2f}\% \texttt{{Ambient SFA}}, exact \texttt{{2+0=2}} zero-contact rank on 5/5 seeds), and leads $64\times 64$ visual rigid-barrier puck-detour under \texttt{{Full RoboWild}} (${b12b["full_robowild_barrier_detour_success_pct"]["jepa_gramreg_v02_h_gramreg"]["mean"]:.2f}\% \pm {b12b["full_robowild_barrier_detour_success_pct"]["jepa_gramreg_v02_h_gramreg"]["std"]:.2f}\%$, up to 29.17\% on Seed~11 vs.\ 0.00\% \texttt{{ACT}}/\texttt{{Diffusion}}/\texttt{{LeWM-H}}).

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig8_v12_hjepa_detour.png}}
\caption{{\texttt{{v1.2.0}} ($n=5$ seeds, Theorem 14): 16D $O(16)$ Dead-End U-Pocket escape under $25\times$ $0.998$ slow drift and $64\times 64$ visual rigid-barrier puck-detour under \texttt{{Full RoboWild}}.}}
\label{{fig:v12}}
\end{{figure}}

\section{{Multi-Camera Occlusion Belief Filtering (\texttt{{v1.3.0}}, Theorem 15)}}
In \texttt{{v1.3.0}} (\texttt{{lerobot\_policy\_jepa\_gramreg v0.3.0}}, Theorem~15), \texttt{{compute\_spatial\_softmax\_precision}} gates dead, uniform, or \texttt{{NaN}} camera frames to exact $0.00$ precision and \texttt{{KalmanWorldBeliefFilter}} fuses active views with the 1-step causal $U_{{\text{{world}}}}$ predictor prior. Across 5 seeds on 3D \texttt{{MuJoCo 4.2.0}} 6-DoF dual-camera manipulation (Figure~\ref{{fig:v13mj}}), \texttt{{v0.3.0}} cuts Overhead-Blackout + \texttt{{RoboWild}} representation shift $36.9\times$ below \texttt{{v0.2.0 Concat}} and \texttt{{ACTPolicy}} (${v13_mj["top_blackout_latent_nuisance_pct"]["jepa_gramreg_v03_belief"]["mean"]:.2f}\% \pm {v13_mj["top_blackout_latent_nuisance_pct"]["jepa_gramreg_v03_belief"]["std"]:.2f}\%$ vs.\ 100.00\%) and lifts Overhead Blackout docking to ${v13_mj["robowild_top_blackout_success_pct"]["jepa_gramreg_v03_belief"]["mean"]:.2f}\% \pm {v13_mj["robowild_top_blackout_success_pct"]["jepa_gramreg_v03_belief"]["std"]:.2f}\%$. On real physical \texttt{{SO-101}} dual-webcam recordings (Figure~\ref{{fig:v13so}}), \texttt{{v0.3.0}} lifts Overhead Webcam Blackout sub-8-deg precision $6.90\times$ over \texttt{{v0.2.0 Concat}} (${v13_so["precision_pct"]["real_up_cam_blackout"]["jepa_gramreg_v03_belief"]["mean"]:.2f}\%$ vs.\ ${v13_so["precision_pct"]["real_up_cam_blackout"]["jepa_gramreg_v02_concat"]["mean"]:.2f}\%$), while exposing a clean-camera foreshortening ceiling (67.78\% vs.\ 77.39\% \texttt{{v0.2.0 Concat}}) from slaving the side view to Camera~0's 2D subspace.

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig9_v13_mujoco_occlusion.png}}
\caption{{\texttt{{v1.3.0}} ($n=5$ seeds, Theorem 15): 3D \texttt{{MuJoCo 4.2.0}} 6-DoF dual-camera tabletop manipulation under Full 3D \texttt{{RoboWild}} and camera blackouts.}}
\label{{fig:v13mj}}
\end{{figure}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig10_v13_so101_hardware.png}}
\caption{{\texttt{{v1.3.0}} ($n=5$ seeds, Theorem 15): Baseline primary-camera belief filtering on real physical \texttt{{SO-101}} 6-DoF dual-webcam recordings (\texttt{{lerobot/svla\_so101\_pickplace}}).}}
\label{{fig:v13so}}
\end{{figure}}

\section{{Complementary 3D Stereo Observability and Physical \texttt{{SO-101}} / 3D \texttt{{MuJoCo}} Validation (\texttt{{v1.4.0}}, Theorem 16)}}
To eliminate \texttt{{v1.3.0}}'s primary-camera foreshortening ceiling without re-introducing \texttt{{v0.2.0}}'s cross-camera illumination blow-up, \texttt{{jepa-gramreg v1.4.0}} (\texttt{{lerobot\_policy\_jepa\_gramreg v0.4.0}}, Theorem~16) combines: (1) \texttt{{LocalRetinaContrastNorm}} ($7\times 7$ local retina contrast normalization canceling smooth room lighting domes); (2) \texttt{{infer\_complementary\_stereo\_subspace}}, forming $U_{{\text{{world}}}} = U_0 \oplus U_{{1 \setminus 0}}$ on the linear and radial-quadratic orthogonal complement of Camera~0 by unifying complementary Controllability-Gramian modes ($W_H$, capturing foreshortened vertical effector motion) with ego-holonomy-cleaned Wachter/Marchenko-Pastur Kalman Observability modes ($O_H$, capturing static pre-contact target height $B_{{\text{{tgt}}}} = 0$) while pruning pose-coupled glare; and (3) \texttt{{KalmanWorldBeliefFilter(anisotropic\_precision=True)}}, assigning directional $[C, D]$ precisions so Camera~0 applies zero shrinkage weight ($\tau_{{0,z}} = 0$) on Camera~1's exclusive stereo depth/elevation axes.

Table~\ref{{tab:so14}} and Figure~\ref{{fig:v14so}} report 5-seed results on real physical \texttt{{SO-101}} 6-DoF dual-webcam hardware (\texttt{{lerobot/svla\_so101\_pickplace}}, 50 episodes, 11,939 AV1 frames, 40 train / 10 held-out test episodes per seed, pure dual-webcam control with a constant 1D \texttt{{observation.state}} token; \texttt{{v0.4.0}} pairs \texttt{{LocalRetinaContrastNorm}} with unsupervised training-split stem warm-start white-balance $[0.62, 1.38]$, radial vignette, Gaussian glare dome, and upper-backdrop jitter plus \texttt{{belief\_include\_velocity=True}} and \texttt{{belief\_camera\_dropout\_prob=0.30}} vs.\ \texttt{{False}}/$0.35$ on \texttt{{v0.3.0}}; non-blackout room-shift latent nuisance is ${v14_so["room_shift_latent_nuisance_pct"]["diffusion_official"]["mean"]:.2f}\% \pm {v14_so["room_shift_latent_nuisance_pct"]["diffusion_official"]["std"]:.2f}\%$ on \texttt{{DiffusionPolicy}}, ${v14_so["room_shift_latent_nuisance_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% \pm {v14_so["room_shift_latent_nuisance_pct"]["jepa_gramreg_v04_stereo"]["std"]:.2f}\%$ on \texttt{{v0.4.0}}, ${v14_so["room_shift_latent_nuisance_pct"]["jepa_gramreg_v03_belief"]["mean"]:.2f}\%$ on \texttt{{v0.3.0}}, and $100.00\%$ on \texttt{{ACTPolicy}}/\texttt{{v0.2.0}}, while \texttt{{v0.4.0}} wins \#1 in $<8^\circ$ precision on 5/5 seeds across all 4 shifted/blackout regimes and strict lowest on 4/5 seeds in blackout nuisance and Overhead-Blackout MAE). Table~\ref{{tab:mj14}} and Figure~\ref{{fig:v14mj}} report 5-seed closed-loop 3D spherical docking ($<4.0$~cm, trained on 96 Clean Lab 3D episodes = 1,536 transitions with \texttt{{primary\_clean\_keypoint\_filter=True}} extending keypoint holonomy glare pruning symmetrically to Camera~0 alongside Camera~1 and \texttt{{LocalRetinaContrastNorm}} stem warm-start under $[0.65, 1.35]$ white-balance + Gaussian glare dome jitter vs.\ $[0.80, 1.20]$ on non-retina stems) on a 6-DoF articulated arm in 3D \texttt{{MuJoCo 4.2.0}} with orthogonal Top ($XY$) and Side ($YZ$) cameras across Clean 3D Stereo, Full 3D \texttt{{RoboWild}}, Single-Camera Blackouts, and Simultaneous Dual-Camera Blackout.

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed real physical \texttt{{SO-101}} 6-DoF dual-webcam benchmark (\texttt{{lerobot/svla\_so101\_pickplace}}, $<8.0^\circ$ precision and MAE).}}
\label{{tab:so14}}
\begin{{tabular}}{{@{{}}p{{0.25\textwidth}}cccccc@{{}}}}
\toprule
\textbf{{Policy ($n=5$ seeds)}} & \textbf{{Clean}} & \textbf{{Room Shift}} & \textbf{{Up Blackout}} & \textbf{{Side Blackout}} & \textbf{{Dual Blackout}} & \textbf{{BO Nuis.}} \\
\midrule
{so14_tex_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig11_v14_so101_stereo.png}}
\caption{{\texttt{{v1.4.0}} / \texttt{{lerobot\_policy\_jepa\_gramreg v0.4.0}} ($n=5$ seeds, Theorem 16): Real physical \texttt{{SO-101}} 6-DoF dual-webcam hardware validation across Clean, Room Shift, Single-Webcam Blackouts, and Dual-Webcam Blackout.}}
\label{{fig:v14so}}
\end{{figure}}

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed closed-loop 3D \texttt{{MuJoCo 4.2.0}} 6-DoF complementary stereo spatial docking ($<4.0$~cm success and terminal 3D error).}}
\label{{tab:mj14}}
\begin{{tabular}}{{@{{}}p{{0.25\textwidth}}cccccc@{{}}}}
\toprule
\textbf{{Policy ($n=5$ seeds)}} & \textbf{{Clean 3D}} & \textbf{{3D RoboWild}} & \textbf{{Top Blackout}} & \textbf{{Side Blackout}} & \textbf{{Dual Blackout}} & \textbf{{TopBO Nuis.}} \\
\midrule
{mj14_tex_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig12_v14_mujoco_3d_stereo.png}}
\caption{{\texttt{{v1.4.0}} / \texttt{{lerobot\_policy\_jepa\_gramreg v0.4.0}} ($n=5$ seeds, Theorem 16): Closed-loop 3D \texttt{{MuJoCo 4.2.0}} 6-DoF complementary stereo spatial reach across Clean, Full 3D \texttt{{RoboWild}}, and camera blackouts.}}
\label{{fig:v14mj}}
\end{{figure}}

\section{{Limitations and Residual Scope}}
\begin{{enumerate}}
  \item \textbf{{Small-sample 14-DoF bimanual \texttt{{ALOHA}} covariance variance:}} On 10-episode \texttt{{lerobot/aloha\_sim\_insertion\_human\_image}}, empirical $24\times 24$ covariance noise leaves \texttt{{v0.9.0}} 2.6~pp behind unquenched \texttt{{Spotlight + SIGReg + IDM}} on 1-step Top-1 retrieval (22.8\% vs.\ 25.4\%) while achieving lower background nuisance (7.6\% vs.\ 9.4\%); live bimanual \texttt{{gym-aloha}} or ViperX execution remains future work beyond our single-arm 6-DoF physical \texttt{{SO-101}} and live 3D \texttt{{MuJoCo 4.2.0}} 6-DoF evaluations.
  \item \textbf{{Open-loop action chunks vs.\ multi-step contact MPC on multi-leg detours:}} In \texttt{{v1.1.0}} Benchmark~B (off-axis random-play \texttt{{PushT}}) and \texttt{{v1.2.0}} Benchmark~2B (4-leg non-prehensile visual barrier puck-detour), reactive action-chunk execution without online multi-step contact trajectory optimization accumulates lateral re-flanking drift across sequential contact legs.
  \item \textbf{{Held-out real hardware video trajectories vs.\ live physical servo grasping \& formal-empirical boundary:}} Section~10 evaluates episode-disjoint real physical \texttt{{SO-101}} dual-webcam recordings (\texttt{{lerobot/svla\_so101\_pickplace}}) under Clean, Room-Shift, and USB Webcam Blackout perturbations alongside a live dual-USB-webcam dry-run inference script; measuring end-to-end physical grasp completion rates on live actuated servos across varied objects requires physical benchtop trials. Finally, our 16 Lean 4.36.0 theorems verify exact algebraic, spectral, graph-cut, and posterior-precision properties rather than global convergence of non-convex neural network training under AdamW.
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
\bibitem{{chew1989}} L.~P.~Chew. There are planar graphs almost as good as the complete graph. \emph{{J.\ Comput.\ Syst.\ Sci.}}, 39(2):205--219, 1989.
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
\bibitem{{sobal2025pldm}} V.~Sobal, Y.~LeCun, N.~Ballas, et~al. PLDM: Planning with Latent Dynamics Models (arXiv:2502.14819, 2025); and B.~Terver, T.-Y.~Yang, J.~Ponce, A.~Bardes, and Y.~LeCun, jepa-wms (arXiv:2512.24497, 2025).
\bibitem{{sun2026sadl}} J.~Sun, Y.~Feng, M.~Liu, H.~Xu, L.~Ye, Z.~Han, et~al., and G.~Zhang. SADL: On the Demand-Supply Geometry of Representation Collapse. In \emph{{ICLR}}, 2027 (arXiv:2611.21596).
\bibitem{{tassa2018dmcontrol}} Y.~Tassa, Y.~Doron, A.~Muldal, T.~Erez, Y.~Li, et~al., and M.~Riedmiller. DeepMind Control Suite. Technical Report, arXiv:1801.00690, 2018.
\bibitem{{terver2026ebjepa}} B.~Terver, R.~Balestriero, M.~Dervishi, D.~Fan, Q.~Garrido, et~al., Y.~LeCun, and A.~Bar. EB-JEPA: A Lightweight Library for Energy-Based JEPAs. Preprint, arXiv:2602.03604, 2026.
\bibitem{{tian2026roundtrip}} H.~Tian, C.-Y.~Wen, and S.~Li. Round-Trip Check for Latent World Models. Preprint, arXiv:2611.27124, 2026.
\bibitem{{toso2026unstable}} L.~F.~Toso, Y.~LeCun, J.~Anderson, and O.~Bounou. Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models. Preprint, arXiv:2610.07540, 2026.
\bibitem{{wachter1980}} K.~W.~Wachter. The Limiting Empirical Measure of Multiple Discriminant Ratios. \emph{{Ann.\ Statist.}}, 8(5):937--957, 1980.
\bibitem{{zhang2026jepa360}} Y.~Zhang, S.~Lian, B.~Yu, H.~Liu, C.~Wu, et~al., and K.~Chen. 360-JEPA: Latent Prediction Is All You Need. Preprint, arXiv:2612.22573, Dec.\ 2026.
\bibitem{{zhao2023aloha}} T.~Z.~Zhao, V.~Kumar, S.~Levine, and C.~Finn. Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (Action Chunking with Transformers / ALOHA). In \emph{{RSS}}, 2023 (arXiv:2304.13705).
\bibitem{{zhou2024dinowm}} G.~Zhou, H.~Pan, Y.~LeCun, and L.~Pinto. DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning. Preprint, arXiv:2411.04983, 2024.
\end{{thebibliography}}

\end{{document}}
"""
    if "\u2014" in tex or "\u2013" in tex:
        raise ValueError("LaTeX source contains disallowed Unicode em-dash or en-dash characters.")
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
        "fig8_v12_hjepa_detour.png": ASSETS_DIR / "card15_v12_hjepa_detour_benchmarks.png",
        "fig9_v13_mujoco_occlusion.png": ASSETS_DIR / "card16_v13_mujoco_dualcam_occlusion.png",
        "fig10_v13_so101_hardware.png": ASSETS_DIR / "card17_v13_real_so101_hardware.png",
        "fig11_v14_so101_stereo.png": ASSETS_DIR / "card18_v14_real_so101_stereo.png",
        "fig12_v14_mujoco_3d_stereo.png": ASSETS_DIR / "card19_v14_mujoco_3d_stereo.png",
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
