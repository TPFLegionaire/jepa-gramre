"""Deterministic Paper #2 (`jepa-gramreg v1.4.0`) Academic Preprint PDF Compiler.

Reads authoritative verified benchmark artifacts (`results/*.json`), machine-checked Lean 4.36.0
kernel declarations (`lean/declarations.tsv`), and high-DPI benchmark cards (`docs/assets/card*.png`),
builds a self-contained print-typeset HTML manuscript (enforcing zero em/en dashes), and compiles
a vector-searchable PDF via Headless Chrome (`docs/papers/Boissiere_2026_Kalman_Minimal_Realization_JEPA_v1.pdf`).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import subprocess
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
OUT_PDF = REPO_ROOT / "docs" / "papers" / "Boissiere_2026_Kalman_Minimal_Realization_JEPA_v1.pdf"


def _b64_png(name: str) -> str:
    p = ASSETS_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Missing required figure asset: {p}")
    enc = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{enc}"


def _load_json(name: str) -> dict:
    p = RESULTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8"))


def _find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    raise RuntimeError("Neither Chrome nor Edge found for headless PDF printing.")


def build_html_manuscript() -> str:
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

    decl_rows = []
    for ln in (REPO_ROOT / "lean" / "declarations.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        if ln.strip():
            thm, fn, decl, axs = ln.split("\t")
            decl_rows.append((thm, fn, decl, axs))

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

    img_c7 = _b64_png("card7_v04_chen_escape_and_5seed_atlas.png")
    img_c8 = _b64_png("card8_v05_community_benchmarks.png")
    img_c10 = _b64_png("card10_v06_subspace_flow.png")
    img_c11 = _b64_png("card11_v07_gramian_curiosity.png")
    img_c12 = _b64_png("card12_v09_lerobot_benchmarks.png")
    img_c13 = _b64_png("card13_v10_kalman_minimal_realization.png")
    img_c14 = _b64_png("card14_v11_contact_transitive_9way.png")
    img_c15 = _b64_png("card15_v12_hjepa_detour_benchmarks.png")
    img_c16 = _b64_png("card16_v13_mujoco_dualcam_occlusion.png")
    img_c17 = _b64_png("card17_v13_real_so101_hardware.png")
    img_c18 = _b64_png("card18_v14_real_so101_stereo.png")
    img_c19 = _b64_png("card19_v14_mujoco_3d_stereo.png")

    lean_tr_html = "\n".join(
        f"<tr><td><code>{t}</code></td><td><code>lean/{f}</code></td><td><code>{d}</code></td><td><code>{a}</code></td></tr>"
        for t, f, d, a in decl_rows
    )

    methods_14 = [
        ("act_official", "Official <code>LeRobot</code> <code>ACTPolicy</code> (ResNet18)"),
        ("diffusion_official", "Official <code>LeRobot</code> <code>DiffusionPolicy</code> (DDPM UNet)"),
        ("jepa_gramreg_v02_concat", "<code>JEPAGramRegPolicy v0.2.0</code> (<code>Concat</code>)"),
        ("jepa_gramreg_v03_belief", "<code>JEPAGramRegPolicy v0.3.0</code> (<code>Cam0 Belief</code>, Thm 15)"),
        ("jepa_gramreg_v04_stereo", "<strong><code>JEPAGramRegPolicy v0.4.0</code> (<code>3D Stereo</code>, Thm 16)</strong>"),
    ]

    so14_rows_html = []
    for mk, mlabel in methods_14:
        is_ours = mk == "jepa_gramreg_v04_stereo"
        b_o = "<strong>" if is_ours else ""
        b_c = "</strong>" if is_ours else ""
        cl_p = so14_reg["clean_real_dualcam"]["precision_sub_8deg_pct"][mk]
        cl_m = so14_reg["clean_real_dualcam"]["joint_mae_deg"][mk]
        sh_p = so14_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"][mk]
        sh_m = so14_reg["real_lighting_clutter_shift"]["joint_mae_deg"][mk]
        up_p = so14_reg["real_up_cam_blackout"]["precision_sub_8deg_pct"][mk]
        up_m = so14_reg["real_up_cam_blackout"]["joint_mae_deg"][mk]
        sd_p = so14_reg["real_side_cam_blackout"]["precision_sub_8deg_pct"][mk]
        sd_m = so14_reg["real_side_cam_blackout"]["joint_mae_deg"][mk]
        du_p = so14_reg["real_intermittent_dual_blackout"]["precision_sub_8deg_pct"][mk]
        du_m = so14_reg["real_intermittent_dual_blackout"]["joint_mae_deg"][mk]
        nu_b = v14_so["blackout_latent_nuisance_pct"][mk]
        so14_rows_html.append(
            f"<tr><td>{mlabel}</td>"
            f"<td>{b_o}<code>{cl_p['mean']:.2f}% &plusmn; {cl_p['std']:.2f}%</code> (<code>{cl_m['mean']:.2f}d</code>){b_c}</td>"
            f"<td>{b_o}<code>{sh_p['mean']:.2f}% &plusmn; {sh_p['std']:.2f}%</code> (<code>{sh_m['mean']:.2f}d</code>){b_c}</td>"
            f"<td>{b_o}<code>{up_p['mean']:.2f}% &plusmn; {up_p['std']:.2f}%</code> (<code>{up_m['mean']:.2f}d</code>){b_c}</td>"
            f"<td>{b_o}<code>{sd_p['mean']:.2f}% &plusmn; {sd_p['std']:.2f}%</code> (<code>{sd_m['mean']:.2f}d</code>){b_c}</td>"
            f"<td>{b_o}<code>{du_p['mean']:.2f}% &plusmn; {du_p['std']:.2f}%</code> (<code>{du_m['mean']:.2f}d</code>){b_c}</td>"
            f"<td>{b_o}<code>{nu_b['mean']:.2f}% &plusmn; {nu_b['std']:.2f}%</code>{b_c}</td></tr>"
        )
    so14_table_html = "\n".join(so14_rows_html)

    mj14_rows_html = []
    for mk, mlabel in methods_14:
        is_ours = mk == "jepa_gramreg_v04_stereo"
        b_o = "<strong>" if is_ours else ""
        b_c = "</strong>" if is_ours else ""
        cl_s = mj14_reg["clean_3d_stereo"]["dock_3d_success_pct"][mk]
        cl_e = mj14_reg["clean_3d_stereo"]["terminal_3d_error_cm"][mk]
        rw_s = mj14_reg["robowild_3d_shift"]["dock_3d_success_pct"][mk]
        rw_e = mj14_reg["robowild_3d_shift"]["terminal_3d_error_cm"][mk]
        tb_s = mj14_reg["robowild_top_blackout"]["dock_3d_success_pct"][mk]
        tb_e = mj14_reg["robowild_top_blackout"]["terminal_3d_error_cm"][mk]
        sb_s = mj14_reg["robowild_side_blackout"]["dock_3d_success_pct"][mk]
        db_s = mj14_reg["robowild_dual_blackout"]["dock_3d_success_pct"][mk]
        nu_t = v14_mj["top_blackout_latent_nuisance_pct"][mk]
        mj14_rows_html.append(
            f"<tr><td>{mlabel}</td>"
            f"<td>{b_o}<code>{cl_s['mean']:.2f}% &plusmn; {cl_s['std']:.2f}%</code> (<code>{cl_e['mean']:.2f}cm</code>){b_c}</td>"
            f"<td>{b_o}<code>{rw_s['mean']:.2f}% &plusmn; {rw_s['std']:.2f}%</code> (<code>{rw_e['mean']:.2f}cm</code>){b_c}</td>"
            f"<td>{b_o}<code>{tb_s['mean']:.2f}% &plusmn; {tb_s['std']:.2f}%</code> (<code>{tb_e['mean']:.2f}cm</code>){b_c}</td>"
            f"<td>{b_o}<code>{sb_s['mean']:.2f}% &plusmn; {sb_s['std']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{db_s['mean']:.2f}% &plusmn; {db_s['std']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{nu_t['mean']:.2f}% &plusmn; {nu_t['std']:.2f}%</code>{b_c}</td></tr>"
        )
    mj14_table_html = "\n".join(mj14_rows_html)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Contact-Transitive, Multi-Camera Occlusion, and Complementary 3D Stereo Minimal-Realization World Models: Escaping Background Collapse, Symmetric Bifurcations, Noisy-TV Traps, Ego-Shadows, and Camera Blackouts in JEPAs</title>
<style>
  @page {{
    size: A4;
    margin: 16mm 15mm 16mm 15mm;
  }}
  body {{
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 9.7pt;
    line-height: 1.43;
    color: #111827;
    margin: 0;
    padding: 0;
  }}
  h1 {{
    font-size: 15.8pt;
    line-height: 1.22;
    text-align: center;
    margin: 0 0 8pt 0;
    color: #0f172a;
  }}
  .authors {{
    text-align: center;
    font-size: 10.1pt;
    margin-bottom: 9pt;
    color: #1f2937;
  }}
  .meta-links {{
    text-align: center;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.0pt;
    color: #334155;
    margin-bottom: 11pt;
  }}
  .abstract-box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 4pt;
    padding: 9pt 12pt;
    margin-bottom: 12pt;
    font-size: 9.0pt;
  }}
  .abstract-title {{
    font-weight: bold;
    text-transform: uppercase;
    font-size: 8.4pt;
    letter-spacing: 0.04em;
    margin-bottom: 4pt;
    color: #0f172a;
  }}
  h2 {{
    font-size: 11.8pt;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 2pt;
    margin: 12pt 0 6pt 0;
    color: #0f172a;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.2pt;
    margin: 9pt 0 4pt 0;
    color: #1e293b;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 6pt 0;
    text-align: justify;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 7pt 0 10pt 0;
    font-size: 7.9pt;
    page-break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 3.2pt 4.5pt;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: #f1f5f9;
    font-weight: bold;
    color: #0f172a;
  }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.7pt;
    background: #f1f5f9;
    padding: 0.5pt 2.2pt;
    border-radius: 2pt;
  }}
  .eq {{
    font-family: "Cambria Math", "Georgia", serif;
    background: #f8fafc;
    border-left: 2.5pt solid #16a34a;
    padding: 4pt 8pt;
    margin: 5pt 0 7pt 0;
    font-size: 9.1pt;
  }}
  .fig {{
    margin: 8pt 0 11pt 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .fig img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #e2e8f0;
  }}
  .fig-cap {{
    font-size: 8.1pt;
    color: #334155;
    margin-top: 3pt;
    text-align: left;
  }}
  ul, ol {{
    margin: 3pt 0 7pt 16pt;
    padding: 0;
  }}
  li {{
    margin-bottom: 3pt;
  }}
</style>
</head>
<body>

<h1>Contact-Transitive, Multi-Camera Occlusion, and Complementary 3D Stereo Minimal-Realization World Models: Escaping Background Collapse, Symmetric Bifurcations, Noisy-TV Traps, Ego-Shadows, and Camera Blackouts in JEPAs</h1>

<div class="authors">
  <strong>Manuel Boissiere</strong> (Independent Researcher, United Kingdom &middot; ORCID: 0009-0002-8942-9091)<br/>
  Preprint Technical Report for <code>jepa-gramreg v1.4.0</code> and <code>lerobot_policy_jepa_gramreg v0.4.0</code> &middot; December 23, 2026
</div>

<div class="meta-links">
  Core Library &amp; Lean 4.36.0 Proofs: https://github.com/TPFLegionaire/jepa-gramre &middot;
  LeRobot Policy Plugin: https://github.com/TPFLegionaire/lerobot_policy_jepa_gramreg<br/>
  Live Space: https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg &middot;
  Visual Colab Quickstart: https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb<br/>
  Paper #2 Zenodo DOI: 10.5281/zenodo.25464878 &middot; Paper #1 Zenodo DOI: 10.5281/zenodo.25316851
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  Joint-Embedding Predictive Architectures (JEPAs) prevent representation collapse via isotropic covariance penalties (<code>VICReg</code>, <code>SIGReg</code>) that force unit variance across all <i>D</i> latent axes. Building on <code>Balanced-GramReg</code> (<code>v0.1.0</code>, Zenodo <code>10.5281/zenodo.25316851</code>), we show that scaling self-supervised world models to multi-room exploration, non-convex barrier detours, pretrained Vision Transformers (<code>DINOv2</code>/<code>DINOv3</code>), reward-free random play, and physical multi-camera robot arms exposes ten distinct failure walls: (1) slow-background global optima (<code>arXiv:2612.26987</code>) and multi-dimensional background dominance in <code>SIGReg + IDM</code> models; (2) spatial dilution of thin manipulators under <code>1x1 AvgPool</code> readouts; (3) deterministic L2 midpoint collapse across symmetric contact bifurcations; (4) Noisy-TV addiction during online curiosity-driven data collection; (5) dependence on oracle controllable rank hints; (6) pre-contact passive-object blindness (<i>B<sub>z</sub> = 0</i> prior to grasp); (7) reward-free random-play object blindness and holonomic ego-shadow illusions; (8) slow-distractor macro hijacking and dead-end U-pocket barrier trapping in hierarchical planners (<code>H-JEPA</code>); (9) out-of-distribution collapse of unweighted multi-camera concatenation under lens occlusion or USB webcam dropout; and (10) primary-camera optical-axis depth foreshortening, cross-camera differential glare amplification, and scalar-precision shrinkage bias in multi-view 3D spatial control.
  <br/><br/>
  We present <code>jepa-gramreg v1.4.0</code> and the Hugging Face <code>LeRobot</code> plugin <code>lerobot_policy_jepa_gramreg v0.4.0</code>, unifying <strong>16 machine-checked Lean 4.36.0 theorems</strong> (<code>0 sorry</code>, <code>0 native_decide</code>, <code>0</code> custom axioms) with modular MIT-licensed PyTorch layers. Across 5 random seeds (<code>11, 23, 37, 53, 71</code>) on an NVIDIA RTX 3090: <code>SupplyCoupledBalancedGramReg</code> escapes the 10,000-background persistence trap (<code>{b04a["mean_shifted_bg_acc_pct"]["gramreg_v04_supply_idm"]:.1f}%</code> vs <code>{b04a["mean_shifted_bg_acc_pct"]["lewm_sigreg"]:.2f}%</code> <code>LeWM</code>) and achieves <code>100.0%</code> <code>5/5</code>-seed 180-degree RGB swing-up; <code>DINOv2ControlAdapter</code> lifts 3D MuJoCo <code>reacher-easy</code> shifted-background reach <code>5.0x</code> over <code>SIGReg</code>; <code>GramianSubspaceFlowPredictor</code> resolves bimodal <code>PushT</code> docking (<code>{b06b["mean_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]:.1f}%</code> vs <code>{b06b["mean_dual_dock_iou_pct"]["det_l2_gramreg_v05"]:.1f}%</code> L2 IoU, <code>0.00000</code> nullspace noise); <code>GramianCuriosityExplorer</code> reaches <code>{b07b["mean_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}% &plusmn; {b07b["std_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}%</code> shifted-background visual arena goals vs <code>{b07b["mean_downstream_visual_reach_pct"]["ambient_curiosity"]:.1f}%</code> ambient curiosity; <code>ContactTransitiveGramReg</code> (<code>CTC-JEPA</code>, Theorem 13) beats 8 contemporary JEPA families on 100% reward-free random play (<code>{b11a["mean_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}% &plusmn; {b11a["std_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}%</code> vs <code>0.0%-0.6%</code>); <code>HierarchicalGramianPlanner</code> (Theorem 14) lifts 16D U-pocket detour escape under <code>25x</code> slow drift from <code>0.00%-0.94%</code> to <code>{b12a["u_trap_escape_success_pct"]["h_gramreg_v12"]["mean"]:.2f}% &plusmn; {b12a["u_trap_escape_success_pct"]["h_gramreg_v12"]["std"]:.2f}%</code> (<code>99.82%</code> physical purity); and complementary 3D stereo belief fusion (<code>infer_complementary_stereo_subspace</code> + anisotropic directional <code>KalmanWorldBeliefFilter</code> + <code>LocalRetinaContrastNorm</code>, Theorems 15 and 16) validates on real physical <code>LeRobot</code> <code>SO-101</code> 6-DoF dual-webcam hardware (<code>lerobot/svla_so101_pickplace</code>, <code>11,939</code> AV1 frames), reaching <code>{so14_reg["clean_real_dualcam"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code> Clean sub-<code>8 deg</code> precision while winning <code>#1</code> in sub-<code>8 deg</code> precision on all <code>5/5</code> seeds across Room Lighting/Glare/Clutter Shift (<code>{so14_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code> vs <code>{so14_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"]["diffusion_official"]["mean"]:.2f}%</code> <code>DiffusionPolicy</code> and <code>{so14_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"]["act_official"]["mean"]:.2f}%</code> <code>ACTPolicy</code>), Overhead Webcam Blackout (<code>{so14_reg["real_up_cam_blackout"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code>, <code>{so14_reg["real_up_cam_blackout"]["joint_mae_deg"]["jepa_gramreg_v04_stereo"]["mean"]:.2f} deg</code> mean MAE), Side Webcam Blackout (<code>{so14_reg["real_side_cam_blackout"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code>), and Simultaneous Dual-Webcam Blackout (<code>{so14_reg["real_intermittent_dual_blackout"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code>, <code>{v14_so["blackout_latent_nuisance_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code> mean blackout nuisance, <code>4/5</code> seeds), alongside 3D <code>MuJoCo 4.2.0</code> 6-DoF complementary stereo spatial docking (<code>{mj14_reg["clean_3d_stereo"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code> Clean, <code>{mj14_reg["robowild_3d_shift"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code> Full 3D <code>RoboWild</code>, <code>{mj14_reg["robowild_top_blackout"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code> Overhead Blackout, and <code>{mj14_reg["robowild_dual_blackout"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code> Dual Blackout).
</div>

<h2>1. Introduction and scope separation</h2>
<p>
Self-supervised world models learn compact state representations directly from high-dimensional observations by predicting future latent embeddings rather than reconstructing raw camera pixels (Assran et al., 2023; Zhou et al., 2024; Sobal et al., 2025; Terver et al., 2026; Maes et al., 2026). While isotropic variance-covariance regularization (Balestriero and LeCun, 2025) and recent non-isotropic, sparse, slowness, displacement, or pure inverse-dynamics formulations (Ivashkov et al., 2026; Kuang et al., 2026; Karmann et al., 2026; Zoabi et al., 2026; Byrd et al., 2026; Das and Chaudhari, 2026; Ren et al., 2026) mitigate constant collapse, closed-loop robotic control under visual clutter, passive multi-object contact, ego-motion cast shadows, non-convex barrier detours, and multi-camera occlusions imposes strict system-theoretic identifiability constraints.
</p>
<p>
Following strict epistemic separation between formal verification and non-convex empirical deep learning, Section 2 summarizes all 16 kernel-checked Lean 4.36.0 theorems (compiled across 73 Lake jobs under <code>-DwarningAsError=true</code> with zero external Mathlib dependencies, zero <code>sorry</code> tokens, zero <code>native_decide</code> calls, and only core <code>propext</code> and <code>Quot.sound</code> axioms). Sections 3 through 10 report deterministic 5-seed empirical benchmarks (seeds <code>11, 23, 37, 53, 71</code>, population standard deviation <code>ddof=0</code>) across PyTorch 2.x, Meta <code>DINOv2-S/14</code> (<code>Apache-2.0</code>), 3D <code>MuJoCo 4.2.0</code>, <code>pymunk</code> contact physics, and official Hugging Face <code>LeRobot</code> datasets including real physical <code>SO-101</code> 6-DoF dual-webcam recordings. Section 11 documents residual limitations.
</p>

<h2>2. Machine-checked formal foundations (Lean 4.36.0, Theorems 1 to 16)</h2>
<p>
Table 1 lists the 14 verified top-level Lean proof declarations covering Theorems 1 through 16 in <code>lean/declarations.tsv</code>, audited automatically in continuous integration by <code>scripts/verify_lean_zero_sorry.py</code>.
</p>

<table>
  <thead>
    <tr>
      <th>Theorem &amp; Mechanism</th>
      <th>Lean Proof File</th>
      <th>Kernel Declaration</th>
      <th>Kernel Axioms</th>
    </tr>
  </thead>
  <tbody>
    {lean_tr_html}
  </tbody>
</table>

<h3>Key algebraic results added since v0.1.0 (Theorems 4 through 16)</h3>
<ul>
  <li><strong>Identifiable block-sum drift diagnosis during hierarchical waypoint tracking (Theorems 4 and 5, <code>v0.2.0</code>):</strong> Inside any open dead-end pocket prior to wall contact, 1-step forward-inverse gates vanish and per-step inverse dynamics is unidentifiable under zero-sum perturbations <i>(a<sub>1</sub> + &delta;, a<sub>2</sub> - &delta;)</i>, whereas <i>k</i>-step action block-sums isolate physical force drift from visual OOD shifts.</li>
  <li><strong>Closed-manifold global cancellation (Theorem 6, <code>v0.3.0</code>):</strong> Around any periodic rotary cycle <i>h<sub>N</sub> = h<sub>0</sub></i> on <i>S<sup>1</sup></i>, global linear control Jacobians sum identically to zero, motivating multi-chart <code>AtlasGramReg</code>.</li>
  <li><strong>Persistent-background escape &amp; multi-dimensional clutter dominance (Theorems 7 and 8, <code>v0.4.0</code>):</strong> Whenever background persistence exceeds controllable state persistence (<i>r<sub>A</sub> &lt; r<sub>D</sub></i>, <code>arXiv:2612.26987</code>), action-blind JEPAs prefer the background, and keeping isotropic <code>SIGReg</code> with an IDM (<code>A2-JEPA</code>, <code>arXiv:2612.28528</code>) populates the remaining <i>K<sub>null</sub></i> channels with unit-variance clutter, whereas <code>Balanced-GramReg</code> nullspace quenching restores controllable dominance.</li>
  <li><strong>Symmetric bifurcation L2 collapse &amp; subspace flow isolation (Theorem 9, <code>v0.6.0</code>):</strong> Across any symmetric contact split <i>{{z<sub>0</sub> + &Delta;, z<sub>0</sub> - &Delta;}}</i> (<i>&Delta; &ne; 0</i>), L2 risk decomposes as <i>2(&zcirc; - z<sub>0</sub>)<sup>2</sup> + 2&Delta;<sup>2</sup></i>, forcing deterministic predictors onto the midpoint <i>z<sub>0</sub></i>, whereas Rectified Flow Matching inside Procrustes-anchored <i>U<sub>ctrl</sub></i> eliminates midpoint bias and <i>K<sub>null</sub></i> ambient diffusion error.</li>
  <li><strong>Noisy-TV curiosity hijack, Marchenko-Pastur auto-rank, and ambient visitation invariance (Theorems 10 and 11, <code>v0.7.0</code> and <code>v0.8.0</code>):</strong> Projecting surprise onto <i>U<sub>ctrl</sub></i> assigns exact zero reward to <i>ker W<sub>H</sub></i>, studentized <i>W<sub>SNR</sub> = M W<sub>H</sub> M</i> thresholding above the Marchenko-Pastur Wishart edge recovers exact discrete rank without hints, and raw ambient visitation storage preserves isometric distances under orthogonal basis rotations.</li>
  <li><strong>Kalman minimal-realization controllability-observability duality (Theorem 12, <code>v1.0.0</code> / <code>v1.0.1</code>):</strong> Prior to gripper contact, resting objects satisfy <i>w<sub>obj</sub> &le; &tau;<sub>w</sub></i> and are erased by pure <i>W<sub>H</sub></i> masking; unifying <i>W<sub>H</sub></i> with Wachter/Marchenko-Pastur causal observability <i>O<sub>H</sub></i> rescues pre-contact task manipulands while quenching <i>ker W<sub>H</sub> &cap; ker O<sub>H</sub></i>.</li>
  <li><strong>Contact-transitive controllability &amp; holonomic ego-shadow immunity (Theorem 13, <code>v1.1.0</code>):</strong> Under reward-free random play (<i>o<sub>obj</sub> &le; &tau;<sub>o</sub></i>), Contact-Transitive Controllability prunes memoryless holonomic ego-shadows (<i>h<sub>sh</sub> &le; &tau;<sub>h</sub></i>), rescues sparse-contact passive objects (<i>f<sub>obj</sub> &gt; &tau;<sub>f</sub>, p<sub>obj</sub> &gt; &tau;<sub>p</sub></i>), rejects bursty Noisy-TVs and slow wallpaper, and generalizes Theorem 12.</li>
  <li><strong>Hierarchical Voronoi-witnessed subgoal planning &amp; slow-distractor macro immunity (Theorem 14, <code>v1.2.0</code>):</strong> Whenever uncontrollable background drift exceeds physical state persistence above the slow-feature threshold (<i>p<sub>bg</sub> &gt; p<sub>world</sub> &gt; &tau;<sub>slow</sub></i>), ambient slow-feature <code>H-JEPA</code> selects background drift whereas <i>U<sub>world</sub></i>-projected macro selection assigns <code>0</code> to <i>ker W<sub>H</sub></i> and selects the physical mode; across any barrier cut where no observed transition crosses (<code>NoTransitionCrossesBarrier</code>), no Voronoi-witnessed edge tunnels through the barrier; two-hop geodesic cost-to-go strictly descends at dead-end walls where greedy Euclidean distance stalls; and <i>U<sub>ctc</sub></i> goal projection eliminates goal ego-pose mismatch regret.</li>
  <li><strong>Multi-camera occlusion belief filtering &amp; object permanence in <i>U<sub>world</sub></i> (Theorem 15, <code>v1.3.0</code>):</strong> With dynamics prior precision <i>&tau;<sub>dyn</sub> &gt; 0</i> and auxiliary camera precision <i>&tau;<sub>2</sub> &gt; 0</i>: (1) unweighted two-camera summation incurs squared error <i>&ge; M<sup>2</sup> &gt; 0</i> under single-camera corruption <i>|&xi;<sub>1</sub>| &ge; M</i>; (2) gating <i>&tau;<sub>1</sub> = 0</i> makes the posterior numerator identically invariant to arbitrary <i>&xi;<sub>1</sub></i>; (3) active unoccluded camera 2 strictly contracts posterior error below open-loop drift <i>&varepsilon;<sub>dyn</sub> &ne; 0</i>; (4) under simultaneous dual blackout (<i>&tau;<sub>1</sub> = &tau;<sub>2</sub> = 0</i>) with <i>&varepsilon;<sub>dyn</sub><sup>2</sup> &lt; &xi;<sub>1</sub><sup>2</sup></i>, dynamics prior coasting strictly beats corrupted observation passthrough; and (5) <i>U<sub>world</sub></i>-projected velocity eliminates ambient background-change error <i>(b<sub>t</sub> - b<sub>prev</sub>)<sup>2</sup> &gt; 0</i>.</li>
  <li><strong>Complementary 3D stereo observability &amp; anisotropic directional-precision fusion (Theorem 16, <code>v1.4.0</code>):</strong> Across shared horizontal axis <i>w<sub>s</sub></i>, Camera-0 exclusive axis <i>w<sub>x</sub></i>, and Camera-0 foreshortened vertical depth/elevation axis <i>w<sub>z</sub></i> (<i>|w<sub>z</sub>| &ge; H<sub>z</sub> &gt; 0</i>): (1) slaving Camera 1 to Camera 0 (<code>v0.3.0</code>) incurs squared 3D depth error <i>w<sub>z</sub><sup>2</sup> &ge; H<sub>z</sub><sup>2</sup> &gt; 0</i>; (2) along shared <i>w<sub>s</sub></i> with training shading offset <i>&varepsilon; &gt; 0</i>, differential test glare <i>|L<sub>shift</sub>| &ge; K &varepsilon;</i> amplifies antisymmetric cross-camera mode energy by <i>&ge; K<sup>2</sup></i>, whereas action-controlled innovation on <i>(I - P<sub>h0</sub>) h<sub>1</sub></i> separates controlled elevation <i>(b<sub>z</sub> u)<sup>2</sup> &gt; 0</i> from static lighting offset innovation <i>(L<sub>shift</sub> - L<sub>shift</sub>)<sup>2</sup> = 0</i>; (3) isotropic scalar camera precision <i>&tau;<sub>0</sub> &gt; 0</i> induces strictly positive vertical shrinkage bias on foreshortened <i>y<sub>0,z</sub> = 0</i>, whereas anisotropic directional precision (<i>&tau;<sub>0,z</sub> = 0, &tau;<sub>1,x</sub> = 0</i>) achieves exact <code>0</code> clean 3D residual across <i>(w<sub>s</sub>, w<sub>x</sub>, w<sub>z</sub>)</i>; and (4) under Camera-0 blackout (<i>g<sub>0</sub> = 0</i>), arbitrary <i>(&xi;<sub>0,s</sub>, &xi;<sub>0,x</sub>, &xi;<sub>0,z</sub>)</i> vanishes identically across all 3 subspaces <i>(w<sub>s</sub>, w<sub>z</sub>, w<sub>x</sub>)</i>, Camera 1 contracts <i>w<sub>z</sub></i> below open-loop drift <i>&varepsilon;<sub>z</sub> &ne; 0</i>, causal prior <i>&tau;<sub>dyn</sub> &gt; 0</i> preserves exclusive <i>w<sub>x</sub></i> better than zero-collapse whenever <i>&varepsilon;<sub>x</sub><sup>2</sup> &lt; w<sub>x</sub><sup>2</sup></i>, and dual blackout (<i>g<sub>0</sub> = g<sub>1</sub> = 0</i>) preserves full 3D object permanence.</li>
</ul>

<h2>3. Persistent-background escape and pretrained ViT adaptation (v0.4.0 &amp; v0.5.0)</h2>
<p>
Coupling BatchNorm-free pre-projector log-determinant supply <i>k(H) = (D log(1+&alpha;))<sup>-1</sup> log det(I + &alpha; &Sigma;<sub>LW</sub>(H))</i> strictly to controllable Gramian demand eliminates seed collapse on 180-degree RGB swing-up (lifting <code>v0.3.0</code>'s <code>{b04b["v03_atlas_mean_pct"]:.1f}%</code> across 5 seeds to <code>{b04b["v04_supply_atlas_mean_pct"]:.1f}%</code> across all <code>5/5</code> seeds, <code>cos(&theta;) R2 = {b04b["v04_cos_theta_r2_mean"]:.3f}</code>) while escaping the 10,000-background persistence trap at <i>D = 16</i> (<code>{b04a["mean_shifted_bg_acc_pct"]["gramreg_v04_supply_idm"]:.1f}% &plusmn; {b04a["std_shifted_bg_acc_pct"]["gramreg_v04_supply_idm"]:.2f}%</code> shifted-background stabilization and <code>{b04a["mean_nuisance_variance_pct"]["gramreg_v04_supply_idm"]:.1f}%</code> nuisance variance vs <code>{b04a["mean_nuisance_variance_pct"]["a2_jepa_sigreg_idm"]:.1f}%</code> <code>A2-JEPA</code> and <code>{b04a["mean_nuisance_variance_pct"]["lewm_sigreg"]:.1f}%</code> <code>LeWM</code>). On a 256-token Patch-ViT, replacing <code>1x1 AvgPool</code> (<code>R2 = {b04c["frozen_avgpool_angle_r2_mean"]:.3f}</code>, <code>{b04c["frozen_avgpool_control_pct_mean"]:.1f}%</code> control) with <code>SpatialSoftmaxPool2d</code> + visible-patch anchoring reaches <code>R2 = {b04c["v04_vit_adapter_angle_r2_mean"]:.3f}</code>, <code>{b04c["v04_vit_adapter_control_nominal_pct_mean"]:.1f}%</code> nominal control, and <code>{b04c["v04_vit_adapter_control_ood_lighting_pct_mean"]:.1f}%</code> OOD shifted-lighting control.
</p>

<div class="fig">
  <img src="{img_c7}" alt="v0.4.0 5-seed benchmarks" />
  <div class="fig-cap"><strong>Figure 1 (<code>v0.4.0</code>, <i>n = 5</i> seeds):</strong> (A) 10,000-background persistence escape at <i>D = 16</i>; (B) <code>5/5</code>-seed <code>100.0%</code> 180-degree RGB swing-up via BN-free controllable supply coupling; (C) 256-token Patch-ViT micro-adapter breaking the <code>1x1 AvgPool</code> Data Processing Inequality ceiling.</div>
</div>

<p>
On real pretrained Meta <code>vit_small_patch14_dinov2.lvd142m</code> (<code>140x140</code> RGB, <code>&gt;90%</code> moving video clutter, unseen shifted goal scenes), <code>DINOv2ControlAdapter</code> pairs contrast-invariant keypoint coordinates with spotlight-attended sub-patch <code>DINOv2</code> value vectors. Across 5 seeds, it lifts 3D MuJoCo <code>cartpole-balance</code> normalized return from <code>{b05_cp["mean_norm_return_1000"]["sigreg"]:.1f} &plusmn; {b05_cp["std_norm_return_1000"]["sigreg"]:.1f}</code> (<code>SIGReg</code>, <code>{b05_cp["mean_nuisance_variance_pct"]["sigreg"]:.1f}%</code> nuisance) and <code>{b05_cp["mean_norm_return_1000"]["a2_jepa"]:.1f} &plusmn; {b05_cp["std_norm_return_1000"]["a2_jepa"]:.1f}</code> (<code>A2-JEPA</code>) to <code>{b05_cp["mean_norm_return_1000"]["v05_gramreg"]:.1f} &plusmn; {b05_cp["std_norm_return_1000"]["v05_gramreg"]:.1f}</code> (<code>{b05_cp["mean_nuisance_variance_pct"]["v05_gramreg"]:.1f}%</code> nuisance), lifts 3D MuJoCo <code>reacher-easy</code> shifted-background target reach <code>5.0x</code> over <code>SIGReg</code> (<code>{b05_rc["mean_target_reach_pct"]["v05_gramreg"]:.1f}%</code> vs <code>{b05_rc["mean_target_reach_pct"]["sigreg"]:.1f}%</code>), and lifts rigid-body <code>PushT</code> block pose decoding from <code>R2 = {b05_pt["mean_block_pose_r2"]["sigreg"]:.3f}</code> to <code>{b05_pt["mean_block_pose_r2"]["v05_gramreg"]:.3f}</code>.
</p>

<div class="fig">
  <img src="{img_c8}" alt="v0.5.0 DINOv2 community benchmarks" />
  <div class="fig-cap"><strong>Figure 2 (<code>v0.5.0</code>, <i>n = 5</i> seeds, pretrained Meta <code>DINOv2-S/14</code>):</strong> Closed-loop 3D MuJoCo <code>cartpole-balance</code>, shifted-background <code>reacher-easy</code>, and 2D rigid-body <code>pymunk</code> <code>PushT</code> under <code>&gt;90%</code> dynamic video background clutter.</div>
</div>

<h2>4. Multimodal subspace flow and Noisy-TV-immune online exploration (v0.6.0 to v0.8.0)</h2>
<p>
<code>GramianSubspaceFlowPredictor</code> anchors <i>U<sub>ctrl</sub></i> across SGD updates via orthogonal Procrustes alignment (<i>R* = P Q<sup>T</sup> &isin; O(d)</i>) and integrates a 12-step Heun Rectified Flow ODE strictly inside <i>U<sub>ctrl</sub></i>. Across 5 seeds, it lifts 16D bifurcation-corridor safe goal reach <code>8.0x</code> over deterministic L2 (<code>{b06a["mean_safe_goal_pct"]["subspace_flow_gramreg_v06"]:.1f}% &plusmn; {b06a["std_safe_goal_pct"]["subspace_flow_gramreg_v06"]:.1f}%</code> vs <code>{b06a["mean_safe_goal_pct"]["det_l2_gramreg_v05"]:.1f}%</code>, exact <code>{b06a["mean_nullspace_generative_spread"]["subspace_flow_gramreg_v06"]:.5f}</code> nullspace spread) and lifts <code>DINOv2-S/14</code> symmetric Dual-Dock <code>PushT</code> Shapely IoU <code>2.91x</code> over deterministic L2 (<code>{b06b["mean_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]:.1f}% &plusmn; {b06b["std_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]:.1f}%</code> vs <code>{b06b["mean_dual_dock_iou_pct"]["det_l2_gramreg_v05"]:.1f}%</code>).
</p>

<div class="fig">
  <img src="{img_c10}" alt="v0.6.0 Subspace Flow benchmarks" />
  <div class="fig-cap"><strong>Figure 3 (<code>v0.6.0</code>, <i>n = 5</i> seeds):</strong> Procrustes-anchored <code>GramianSubspaceFlowPredictor</code> resolving symmetric contact bifurcations on the 16D wedge corridor and <code>DINOv2-S/14</code> Dual-Dock <code>PushT</code>.</div>
</div>

<p>
For autonomous online data collection, <code>GramianCuriosityExplorer</code> projects ensemble heteroscedastic Shannon information gain and kinetic-gated Mahalanobis + RBF novelty strictly onto <i>U<sub>ctrl</sub></i>, reaching <code>92.2%</code> vs <code>1.7%</code> matched Ambient on the 16D Noisy-TV plant in <code>v0.8.0</code> with zero-hint Marchenko-Pastur auto-rank (<code>subspace_dim=None</code>, recovering exact ranks <code>[2, 2, 2, 2, 2]</code>) and <code>{b07b["mean_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}% &plusmn; {b07b["std_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}%</code> zero-shot shifted-background outer-room visual goals on the <code>DINOv2-S/14</code> 4-quadrant visual arena vs <code>{b07b["mean_downstream_visual_reach_pct"]["ambient_curiosity"]:.1f}%</code> ambient curiosity.
</p>

<div class="fig">
  <img src="{img_c11}" alt="v0.7.0 Gramian Curiosity benchmarks" />
  <div class="fig-cap"><strong>Figure 4 (<code>v0.7.0</code>, <i>n = 5</i> seeds):</strong> Autonomous online exploration escaping the Noisy-TV trap on the 16D two-regime plant and pretrained <code>DINOv2-S/14</code> 4-quadrant visual arena.</div>
</div>

<h2>5. Real recorded Hugging Face LeRobot camera benchmarks (v0.9.0)</h2>
<p>
<code>jepa_gramreg.lerobot</code> introduces <code>extract_lerobot_transition_batch</code>, persisted <code>LeRobotActionNormalizer</code> buffers, and per-DoF controllable trace scaling (<code>min_var_per_ctrl_dim = 0.85</code>). Table 2 and Figure 5 report 5-seed evaluations on official <code>MIT</code>-licensed human-teleoperated Parquet datasets held out strictly by <code>episode_index</code>.
</p>

<table>
  <thead>
    <tr>
      <th>Real <code>LeRobot</code> Dataset (<i>n = 5</i> seeds)</th>
      <th>Metric</th>
      <th><code>AvgPool + SIGReg</code> (<code>LeWM</code>)</th>
      <th><code>AvgPool + A2-JEPA</code></th>
      <th><code>Spotlight + SIGReg + IDM</code></th>
      <th><strong><code>v0.9.0</code> (<code>subspace_dim=None</code>)</strong></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3"><strong><code>lerobot/pusht_image</code></strong><br/>(160 train / 45 held-out eps)</td>
      <td>Shifted-BG Latent-MPC Top-1 (%)</td>
      <td><code>{b09a["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_avgpool_sigreg"]:.1f}%</code></td>
      <td><code>{b09a["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_avgpool_a2jepa"]:.1f}%</code></td>
      <td><code>{b09a["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}%</code></td>
      <td><strong><code>{b09a["mean_shifted_bg_latent_mpc_top1_pct"]["lerobot_gramreg_v09"]:.1f}%</code></strong> (<code>17.7x</code> LeWM)</td>
    </tr>
    <tr>
      <td>Shifted-BG Latent-MPC Action <i>R<sup>2</sup></i></td>
      <td><code>{b09a["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_sigreg"]:+.3f}</code></td>
      <td><code>{b09a["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_a2jepa"]:+.3f}</code></td>
      <td><code>{b09a["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_spotlight_sigreg_ablation"]:+.3f}</code></td>
      <td><strong><code>{b09a["mean_shifted_bg_latent_mpc_action_r2"]["lerobot_gramreg_v09"]:+.3f}</code></strong></td>
    </tr>
    <tr>
      <td>Paired-Frame Background Nuisance (%)</td>
      <td><code>{b09a["mean_paired_background_nuisance_pct"]["dinov2_avgpool_sigreg"]:.1f}%</code></td>
      <td><code>{b09a["mean_paired_background_nuisance_pct"]["dinov2_avgpool_a2jepa"]:.1f}%</code></td>
      <td><code>{b09a["mean_paired_background_nuisance_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}%</code></td>
      <td><strong><code>{b09a["mean_paired_background_nuisance_pct"]["lerobot_gramreg_v09"]:.1f}%</code></strong> (<code>12.2x</code> below ablation)</td>
    </tr>
    <tr>
      <td rowspan="3"><strong><code>lerobot/aloha_sim_insertion_human_image</code></strong><br/>(14-DoF bimanual ViperX 300s)</td>
      <td>14-DoF Latent-MPC Top-1 (%)</td>
      <td><code>{b09b["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_avgpool_sigreg"]:.1f}%</code></td>
      <td><code>{b09b["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_avgpool_a2jepa"]:.1f}%</code></td>
      <td><code>{b09b["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}%</code></td>
      <td><strong><code>{b09b["mean_shifted_bg_latent_mpc_top1_pct"]["lerobot_gramreg_v09"]:.1f}%</code></strong> (<code>3.74x</code> LeWM)</td>
    </tr>
    <tr>
      <td>14-DoF Latent-MPC Action <i>R<sup>2</sup></i></td>
      <td><code>{b09b["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_sigreg"]:+.3f}</code></td>
      <td><code>{b09b["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_a2jepa"]:+.3f}</code></td>
      <td><code>{b09b["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_spotlight_sigreg_ablation"]:+.3f}</code></td>
      <td><strong><code>{b09b["mean_shifted_bg_latent_mpc_action_r2"]["lerobot_gramreg_v09"]:+.3f}</code></strong></td>
    </tr>
    <tr>
      <td>Paired-Frame Background Nuisance (%)</td>
      <td><code>{b09b["mean_paired_background_nuisance_pct"]["dinov2_avgpool_sigreg"]:.1f}%</code></td>
      <td><code>{b09b["mean_paired_background_nuisance_pct"]["dinov2_avgpool_a2jepa"]:.1f}%</code></td>
      <td><code>{b09b["mean_paired_background_nuisance_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}%</code></td>
      <td><strong><code>{b09b["mean_paired_background_nuisance_pct"]["lerobot_gramreg_v09"]:.1f}%</code></strong> (lowest overall)</td>
    </tr>
  </tbody>
</table>

<div class="fig">
  <img src="{img_c12}" alt="v0.9.0 LeRobot real dataset benchmarks" />
  <div class="fig-cap"><strong>Figure 5 (<code>v0.9.0</code>, <i>n = 5</i> seeds):</strong> 4-way ablation decoupling <code>DINOv2</code> spotlight pooling from <code>GramReg</code> covariance shaping on <code>lerobot/pusht_image</code> and 14-DoF bimanual <code>ALOHA</code>.</div>
</div>

<h2>6. Kalman minimal-realization duality and closed-loop LeRobot execution (v1.0.0 &amp; v1.0.1)</h2>
<p>
Prior to gripper contact, resting tabletop objects satisfy <i>B<sub>z</sub> = 0</i> and are discarded by pure Controllability-Gramian masking. <code>KalmanMinimalGramReg</code> (Theorem 12) augments <i>U<sub>ctrl</sub></i> with orthogonal directions in <i>U<sub>ctrl</sub><sup>&perp;</sup></i> exceeding the Wachter/Marchenko-Pastur canonical observability edge, recovering exact <code>2 + 4 = 6</code> task rank across all 5 seeds on 16D 2-stage pre-contact Pick-and-Insert (<code>{b10a["mean_2stage_pick_insert_success_pct"]["v10_kalman_minimal_realization"]:.1f}% &plusmn; {b10a["std_2stage_pick_insert_success_pct"]["v10_kalman_minimal_realization"]:.1f}%</code> vs <code>{b10a["mean_2stage_pick_insert_success_pct"]["v09_pure_controllability"]:.1f}%</code> pure <i>W<sub>H</sub></i> and <code>{b10a["mean_2stage_pick_insert_success_pct"]["isotropic_sigreg_idm"]:.1f}%</code> <code>SIGReg + IDM</code>, <code>1.2%</code> vs <code>91.8%</code> nuisance) and reaching <code>{b10b["mean_closedloop_goal_iou_pct"]["v10_lerobot_kalman_minimal"]:.1f}% &plusmn; {b10b["std_closedloop_goal_iou_pct"]["v10_lerobot_kalman_minimal"]:.1f}%</code> closed-loop <code>DINOv2-S/14</code> <code>PushT</code> IoU (<code>4.8%</code> vs <code>42.8%</code> and <code>99.4%</code> shifted-room nuisance).
</p>

<div class="fig">
  <img src="{img_c13}" alt="v1.0.1 Kalman Minimal-Realization benchmarks" />
  <div class="fig-cap"><strong>Figure 6 (<code>v1.0.1</code>, <i>n = 5</i> seeds):</strong> (A) <code>16D</code> 2-stage pre-contact Pick-and-Insert recovering exact <code>2 + 4 = 6</code> task rank; (B) live 22-step closed-loop <code>DINOv2-S/14</code> <code>PushT</code> rollouts; (C) paired-frame background nuisance share.</div>
</div>

<h2>7. Contact-transitive controllability and 9-way random-play evaluation (v1.1.0)</h2>
<p>
During 100% reward-free random play (<i>a<sub>t</sub> &sim; Uniform</i>, zero goal policy), passive objects bumped on 5-17% of transitions have <i>O<sub>H</sub> = 0</i> while nonlinear holonomic ego-shadows reverse under shifted room illumination. <code>ContactTransitiveGramReg</code> (<code>CTC-JEPA</code>, Theorem 13) prunes holonomic shadows via <i>H</i>-step Hankel residuals and rescues sparse-contact passive objects above the Fisher-Wachter contact-to-free innovation edge with precision-dual oblique normal-equation preconditioning. Table 3 and Figure 7 summarize the 5-seed 9-method head-to-head comparison.
</p>

<table>
  <thead>
    <tr>
      <th>Method (<i>n = 5</i> seeds: <code>11..71</code>)</th>
      <th>Bench A: 2-Obj Reach (%)</th>
      <th>Bench A: Obj <i>R<sup>2</sup></i></th>
      <th>Bench A: Shadow <i>R<sup>2</sup></i> (&darr;)</th>
      <th>Bench A: Nuisance (&darr;)</th>
      <th>Bench B: <code>PushT</code> IoU (%)</th>
      <th>Bench B: Block <i>R<sup>2</sup></i></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>LeWM</code> (<code>SIGReg</code>, Maes et al. 2026)</td>
      <td><code>{b11a["mean_2obj_shifted_room_success_pct"]["lewm_sigreg"]:.1f}% &plusmn; {b11a["std_2obj_shifted_room_success_pct"]["lewm_sigreg"]:.1f}%</code></td>
      <td><code>{b11a["mean_passive_objects_r2"]["lewm_sigreg"]:.3f}</code></td>
      <td><code>{b11a["mean_nonlinear_shadow_leak_r2"]["lewm_sigreg"]:.3f}</code></td>
      <td><code>{b11a["mean_shifted_room_and_lamp_nuisance_pct"]["lewm_sigreg"]:.1f}%</code></td>
      <td><code>{b11b["mean_closedloop_goal_iou_pct"]["lewm_sigreg"]:.1f}% &plusmn; {b11b["std_closedloop_goal_iou_pct"]["lewm_sigreg"]:.1f}%</code></td>
      <td><code>{b11b["mean_subspace_resting_block_r2"]["lewm_sigreg"]:.3f}</code></td>
    </tr>
    <tr>
      <td><code>SADL</code> (Sun et al., ICLR 2027)</td>
      <td><code>{b11a["mean_2obj_shifted_room_success_pct"]["sadl"]:.1f}% &plusmn; {b11a["std_2obj_shifted_room_success_pct"]["sadl"]:.1f}%</code></td>
      <td><code>{b11a["mean_passive_objects_r2"]["sadl"]:.3f}</code></td>
      <td><code>{b11a["mean_nonlinear_shadow_leak_r2"]["sadl"]:.3f}</code></td>
      <td><code>{b11a["mean_shifted_room_and_lamp_nuisance_pct"]["sadl"]:.1f}%</code></td>
      <td><code>{b11b["mean_closedloop_goal_iou_pct"]["sadl"]:.1f}% &plusmn; {b11b["std_closedloop_goal_iou_pct"]["sadl"]:.1f}%</code></td>
      <td><code>{b11b["mean_subspace_resting_block_r2"]["sadl"]:.3f}</code></td>
    </tr>
    <tr>
      <td><code>MotionJEPA</code> (<code>DISReg</code>, ICLR 2027)</td>
      <td><code>{b11a["mean_2obj_shifted_room_success_pct"]["motion_jepa_disreg"]:.1f}% &plusmn; {b11a["std_2obj_shifted_room_success_pct"]["motion_jepa_disreg"]:.1f}%</code></td>
      <td><code>{b11a["mean_passive_objects_r2"]["motion_jepa_disreg"]:.3f}</code></td>
      <td><code>{b11a["mean_nonlinear_shadow_leak_r2"]["motion_jepa_disreg"]:.3f}</code></td>
      <td><code>{b11a["mean_shifted_room_and_lamp_nuisance_pct"]["motion_jepa_disreg"]:.1f}%</code></td>
      <td><code>{b11b["mean_closedloop_goal_iou_pct"]["motion_jepa_disreg"]:.1f}% &plusmn; {b11b["std_closedloop_goal_iou_pct"]["motion_jepa_disreg"]:.1f}%</code></td>
      <td><code>{b11b["mean_subspace_resting_block_r2"]["motion_jepa_disreg"]:.3f}</code></td>
    </tr>
    <tr>
      <td><code>LpWM</code> (<code>RDMReg</code>, Kuang et al. 2026)</td>
      <td><code>{b11a["mean_2obj_shifted_room_success_pct"]["lpwm_rdmreg"]:.1f}% &plusmn; {b11a["std_2obj_shifted_room_success_pct"]["lpwm_rdmreg"]:.1f}%</code></td>
      <td><code>{b11a["mean_passive_objects_r2"]["lpwm_rdmreg"]:.3f}</code></td>
      <td><code>{b11a["mean_nonlinear_shadow_leak_r2"]["lpwm_rdmreg"]:.3f}</code></td>
      <td><code>{b11a["mean_shifted_room_and_lamp_nuisance_pct"]["lpwm_rdmreg"]:.1f}%</code></td>
      <td><code>{b11b["mean_closedloop_goal_iou_pct"]["lpwm_rdmreg"]:.1f}% &plusmn; {b11b["std_closedloop_goal_iou_pct"]["lpwm_rdmreg"]:.1f}%</code></td>
      <td><code>{b11b["mean_subspace_resting_block_r2"]["lpwm_rdmreg"]:.3f}</code></td>
    </tr>
    <tr>
      <td><code>Slow SVReg</code> (Ren et al. 2026)</td>
      <td><code>{b11a["mean_2obj_shifted_room_success_pct"]["slow_svreg"]:.1f}% &plusmn; {b11a["std_2obj_shifted_room_success_pct"]["slow_svreg"]:.1f}%</code></td>
      <td><code>{b11a["mean_passive_objects_r2"]["slow_svreg"]:.3f}</code></td>
      <td><code>{b11a["mean_nonlinear_shadow_leak_r2"]["slow_svreg"]:.3f}</code></td>
      <td><code>{b11a["mean_shifted_room_and_lamp_nuisance_pct"]["slow_svreg"]:.1f}%</code></td>
      <td><code>{b11b["mean_closedloop_goal_iou_pct"]["slow_svreg"]:.1f}% &plusmn; {b11b["std_closedloop_goal_iou_pct"]["slow_svreg"]:.1f}%</code></td>
      <td><code>{b11b["mean_subspace_resting_block_r2"]["slow_svreg"]:.3f}</code></td>
    </tr>
    <tr>
      <td><code>SMWM</code> (Pure IDM, Ivashkov et al. 2026)</td>
      <td><code>{b11a["mean_2obj_shifted_room_success_pct"]["smwm_pure_idm"]:.1f}% &plusmn; {b11a["std_2obj_shifted_room_success_pct"]["smwm_pure_idm"]:.1f}%</code></td>
      <td><code>{b11a["mean_passive_objects_r2"]["smwm_pure_idm"]:.3f}</code></td>
      <td><code>{b11a["mean_nonlinear_shadow_leak_r2"]["smwm_pure_idm"]:.3f}</code></td>
      <td><code>{b11a["mean_shifted_room_and_lamp_nuisance_pct"]["smwm_pure_idm"]:.1f}%</code></td>
      <td><code>{b11b["mean_closedloop_goal_iou_pct"]["smwm_pure_idm"]:.1f}% &plusmn; {b11b["std_closedloop_goal_iou_pct"]["smwm_pure_idm"]:.1f}%</code></td>
      <td><code>{b11b["mean_subspace_resting_block_r2"]["smwm_pure_idm"]:.3f}</code></td>
    </tr>
    <tr>
      <td><code>CF-JEPA</code> (IDM+GRL, Byrd et al. 2026)</td>
      <td><code>{b11a["mean_2obj_shifted_room_success_pct"]["cf_jepa"]:.1f}% &plusmn; {b11a["std_2obj_shifted_room_success_pct"]["cf_jepa"]:.1f}%</code></td>
      <td><code>{b11a["mean_passive_objects_r2"]["cf_jepa"]:.3f}</code></td>
      <td><code>{b11a["mean_nonlinear_shadow_leak_r2"]["cf_jepa"]:.3f}</code></td>
      <td><code>{b11a["mean_shifted_room_and_lamp_nuisance_pct"]["cf_jepa"]:.1f}%</code></td>
      <td><code>{b11b["mean_closedloop_goal_iou_pct"]["cf_jepa"]:.1f}% &plusmn; {b11b["std_closedloop_goal_iou_pct"]["cf_jepa"]:.1f}%</code></td>
      <td><code>{b11b["mean_subspace_resting_block_r2"]["cf_jepa"]:.3f}</code></td>
    </tr>
    <tr>
      <td><code>v1.0.1</code> Kalman (<i>W<sub>H</sub> + O<sub>H</sub></i>)</td>
      <td><code>{b11a["mean_2obj_shifted_room_success_pct"]["v101_kalman_minimal"]:.1f}% &plusmn; {b11a["std_2obj_shifted_room_success_pct"]["v101_kalman_minimal"]:.1f}%</code></td>
      <td><code>{b11a["mean_passive_objects_r2"]["v101_kalman_minimal"]:.3f}</code></td>
      <td><code>{b11a["mean_nonlinear_shadow_leak_r2"]["v101_kalman_minimal"]:.3f}</code></td>
      <td><code>{b11a["mean_shifted_room_and_lamp_nuisance_pct"]["v101_kalman_minimal"]:.1f}%</code></td>
      <td><code>{b11b["mean_closedloop_goal_iou_pct"]["v101_kalman_minimal"]:.1f}% &plusmn; {b11b["std_closedloop_goal_iou_pct"]["v101_kalman_minimal"]:.1f}%</code></td>
      <td><code>{b11b["mean_subspace_resting_block_r2"]["v101_kalman_minimal"]:.3f}</code></td>
    </tr>
    <tr>
      <td><strong><code>v1.1.0</code> <code>CTC-JEPA</code> (Ours, Thm 13)</strong></td>
      <td><strong><code>{b11a["mean_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}% &plusmn; {b11a["std_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}%</code></strong></td>
      <td><strong><code>{b11a["mean_passive_objects_r2"]["v110_contact_transitive"]:.3f}</code></strong></td>
      <td><strong><code>{b11a["mean_nonlinear_shadow_leak_r2"]["v110_contact_transitive"]:.3f}</code></strong></td>
      <td><strong><code>{b11a["mean_shifted_room_and_lamp_nuisance_pct"]["v110_contact_transitive"]:.1f}%</code></strong></td>
      <td><strong><code>{b11b["mean_closedloop_goal_iou_pct"]["v110_contact_transitive"]:.1f}% &plusmn; {b11b["std_closedloop_goal_iou_pct"]["v110_contact_transitive"]:.1f}%</code></strong></td>
      <td><strong><code>{b11b["mean_subspace_resting_block_r2"]["v110_contact_transitive"]:.3f}</code></strong></td>
    </tr>
  </tbody>
</table>

<div class="fig">
  <img src="{img_c14}" alt="v1.1.0 9-Way Contact-Transitive Random-Play benchmarks" />
  <div class="fig-cap"><strong>Figure 7 (<code>v1.1.0</code>, <i>n = 5</i> seeds, 9-method head-to-head):</strong> (A) <code>16D&rarr;8D</code> <i>O(16)</i> reward-free random-play 2-object sequential reach; (B) shifted-room clutter and nonlinear cast-shadow contamination; (C) pretrained <code>DINOv2-S/14</code> off-axis random-play closed-loop <code>PushT</code>.</div>
</div>

<h2>8. Hierarchical Voronoi-witnessed subgoal detours under 25x slow drift (v1.2.0, Theorem 14)</h2>
<p>
Short-horizon reactive policies stall inside non-convex U-pockets because backing out temporarily increases Euclidean goal distance, while ambient slow-feature hierarchies (<code>H-JEPA</code>, Zhang et al. 2026) select uncontrollable slow drift whenever background persistence exceeds physical robot persistence (<i>R<sup>2</sup><sub>bg</sub> = 0.998 &gt; R<sup>2</sup><sub>world</sub></i>). <code>HierarchicalGramianPlanner</code> restricts macro landmark clustering strictly to <i>U<sub>world</sub> = U<sub>ctrl</sub> &oplus; U<sub>ctc</sub></i>, verifies k-NN midpoint sample density to prevent Voronoi shortcut tunneling across unvisited barriers, solves all-pairs tropical min-plus Bellman shortest paths in <i>O(&lceil;log<sub>2</sub> V&rceil;)</i> GPU matrix squarings with IEEE <code>inf</code> disconnected-component safety, and selects Chew (1989) Delaunay-consistent (<code>1.38 &gt; 4/&pi;</code>) lookahead subgoals while unifying contact-free tasks via <code>min_contact_event_fraction = 0.015</code>.
</p>
<p>
Across 5 seeds on a <code>16D</code> <i>O(16)</i>-mixed Dead-End U-Pocket under <code>25x</code> <code>0.998</code> slow AR(1) drift and flipped quadratic glare (<code>0</code> demonstrations, Figure 8), <code>HierarchicalGramianPlanner</code> lifts U-pocket escape from <code>{b12a["u_trap_escape_success_pct"]["greedy_subspace_mpc"]["mean"]:.2f}%</code> (<code>Greedy Subspace MPC</code>, <code>Subspace Flow</code>, and <code>Ambient SFA H-JEPA</code>) and <code>{b12a["u_trap_escape_success_pct"]["lewm_sigreg_hjepa"]["mean"]:.2f}% &plusmn; {b12a["u_trap_escape_success_pct"]["lewm_sigreg_hjepa"]["std"]:.2f}%</code> (<code>LeWM-SIGReg + H-Planner</code>, <code>{b12a["macro_subspace_true_xy_r2_pct"]["lewm_sigreg_hjepa"]["mean"]:.1f}%</code> macro physical purity) to <strong><code>{b12a["u_trap_escape_success_pct"]["h_gramreg_v12"]["mean"]:.2f}% &plusmn; {b12a["u_trap_escape_success_pct"]["h_gramreg_v12"]["std"]:.2f}%</code></strong> (<strong><code>{b12a["macro_subspace_true_xy_r2_pct"]["h_gramreg_v12"]["mean"]:.2f}%</code></strong> macro physical purity vs <code>{b12a["macro_subspace_true_xy_r2_pct"]["ambient_sfa_hjepa"]["mean"]:.2f}%</code> <code>Ambient SFA</code>, terminal error <code>{b12a["terminal_goal_error"]["h_gramreg_v12"]["mean"]:.2f}</code> vs <code>0.43-1.02</code>, exact <code>2+0=2</code> zero-contact auto-rank on <code>5/5</code> seeds). On <code>64x64</code> visual rigid-barrier non-prehensile puck-detour under <code>Full RoboWild</code> (trained only on local unobstructed straight pushes), <code>v1.2.0</code> ranks first in completion (<code>{b12b["full_robowild_barrier_detour_success_pct"]["jepa_gramreg_v02_h_gramreg"]["mean"]:.2f}% &plusmn; {b12b["full_robowild_barrier_detour_success_pct"]["jepa_gramreg_v02_h_gramreg"]["std"]:.2f}%</code>, up to <code>29.17%</code> on Seed 11 vs <code>0.00%</code> <code>ACTPolicy</code>, <code>DiffusionPolicy</code>, and <code>LeWM-HJEPA</code>), while highlighting multi-leg open-loop re-flanking variance across seeds 23..71.
</p>

<div class="fig">
  <img src="{img_c15}" alt="v1.2.0 Hierarchical Gramian Subgoal Detour benchmarks" />
  <div class="fig-cap"><strong>Figure 8 (<code>v1.2.0</code>, <i>n = 5</i> seeds, Theorem 14):</strong> (A) <code>16D</code> <i>O(16)</i> Dead-End U-Pocket escape under <code>25x</code> <code>0.998</code> slow drift; (B) <code>64x64</code> visual rigid-barrier puck-detour under <code>Full RoboWild</code>; (C) macro subspace physical state purity; (D) terminal goal error.</div>
</div>

<h2>9. Multi-camera occlusion belief filtering and object permanence (v1.3.0, Theorem 15)</h2>
<p>
Unweighted multi-camera concatenation <code>[feat_top, feat_side]</code> breaks down under single-camera blackout or forearm self-occlusion because dead camera channels inject out-of-distribution jumps while variance-equalizing regularizers amplify small <code>2%</code> inter-camera shading offsets. In <code>v1.3.0</code> (<code>lerobot_policy_jepa_gramreg v0.3.0</code>, Theorem 15), <code>compute_spatial_softmax_precision</code> gates dead, uniform, or <code>NaN</code> camera frames to exact <code>0.00</code> precision, and <code>KalmanWorldBeliefFilter</code> fuses active views with the 1-step causal <i>U<sub>world</sub></i> predictor prior.
</p>
<p>
Across 5 seeds on 3D <code>MuJoCo 4.2.0</code> 6-DoF dual-camera tabletop manipulation (Figure 9), <code>v0.3.0</code> cuts Overhead-Blackout + <code>RoboWild</code> representation shift <strong><code>36.9x</code></strong> below <code>v0.2.0 Concat</code> and <code>ACTPolicy</code> (<code>{v13_mj["top_blackout_latent_nuisance_pct"]["jepa_gramreg_v03_belief"]["mean"]:.2f}% &plusmn; {v13_mj["top_blackout_latent_nuisance_pct"]["jepa_gramreg_v03_belief"]["std"]:.2f}%</code> vs <code>100.00%</code>, and <code>{v13_mj["top_blackout_latent_nuisance_pct"]["diffusion_official"]["mean"]:.2f}%</code> <code>DiffusionPolicy</code>) while lifting Overhead Camera Blackout docking to <code>{v13_mj["robowild_top_blackout_success_pct"]["jepa_gramreg_v03_belief"]["mean"]:.2f}% &plusmn; {v13_mj["robowild_top_blackout_success_pct"]["jepa_gramreg_v03_belief"]["std"]:.2f}%</code> (vs <code>{v13_mj["robowild_top_blackout_success_pct"]["act_official"]["mean"]:.2f}%</code> <code>ACTPolicy</code>, <code>{v13_mj["robowild_top_blackout_success_pct"]["jepa_gramreg_v02_concat"]["mean"]:.2f}%</code> <code>v0.2.0</code>, and <code>{v13_mj["robowild_top_blackout_success_pct"]["diffusion_official"]["mean"]:.2f}%</code> <code>DiffusionPolicy</code>). On real physical <code>LeRobot</code> <code>SO-101</code> 6-DoF dual-webcam recordings (<code>lerobot/svla_so101_pickplace</code>, Figure 10), <code>v0.3.0</code> lifts Overhead Webcam Blackout sub-<code>8.0 deg</code> precision <code>6.90x</code> over <code>v0.2.0 Concat</code> (<code>{v13_so["precision_pct"]["real_up_cam_blackout"]["jepa_gramreg_v03_belief"]["mean"]:.2f}% &plusmn; {v13_so["precision_pct"]["real_up_cam_blackout"]["jepa_gramreg_v03_belief"]["std"]:.2f}%</code> vs <code>{v13_so["precision_pct"]["real_up_cam_blackout"]["jepa_gramreg_v02_concat"]["mean"]:.2f}%</code>), while exposing a clean-camera foreshortening ceiling (<code>67.78%</code> Clean vs <code>77.39%</code> <code>v0.2.0 Concat</code>) because slaving the side camera strictly to predict the overhead camera's 2D subspace discards vertical elevation <i>w<sub>z</sub></i>.
</p>

<div class="fig">
  <img src="{img_c16}" alt="v1.3.0 3D MuJoCo dual-camera occlusion benchmark" />
  <div class="fig-cap"><strong>Figure 9 (<code>v1.3.0</code>, <i>n = 5</i> seeds, Theorem 15):</strong> 3D <code>MuJoCo 4.2.0</code> 6-DoF dual-camera tabletop manipulation under Full 3D <code>RoboWild</code>, Overhead Camera Blackout, and Intermittent Dual-Camera Pillar Blackout.</div>
</div>

<div class="fig">
  <img src="{img_c17}" alt="v1.3.0 Real SO-101 dual-webcam blackout benchmark" />
  <div class="fig-cap"><strong>Figure 10 (<code>v1.3.0</code>, <i>n = 5</i> seeds, Theorem 15):</strong> Baseline primary-camera belief filtering on real physical <code>SO-101</code> 6-DoF dual-webcam recordings (<code>lerobot/svla_so101_pickplace</code>), motivating Theorem 16's complementary 3D stereo expansion.</div>
</div>

<h2>10. Complementary 3D stereo observability and physical SO-101 / 3D MuJoCo validation (v1.4.0, Theorem 16)</h2>
<p>
To eliminate <code>v1.3.0</code>'s primary-camera foreshortening ceiling without re-introducing <code>v0.2.0</code>'s cross-camera illumination blow-up, <code>jepa-gramreg v1.4.0</code> (<code>lerobot_policy_jepa_gramreg v0.4.0</code>, Theorem 16) introduces three coupled mechanisms: (1) <strong><code>LocalRetinaContrastNorm</code></strong> applies spatially local <code>7x7</code> mean-and-RMS normalization (with a <code>1e-6</code> float32 deadzone preserving exact dead-frame detection) to cancel smooth room illumination domes prior to keypoint extraction; (2) <strong><code>infer_complementary_stereo_subspace</code></strong> constructs the orthogonal direct sum <i>U<sub>world</sub> = U<sub>0</sub> &oplus; U<sub>1 &#92; 0</sub></i> by projecting auxiliary camera features onto the linear and radial-quadratic orthogonal complement of Camera 0 and extracting both complementary multi-step Controllability-Gramian modes (<i>W<sub>H</sub></i>, capturing foreshortened vertical effector motion <i>ee<sub>z</sub></i>) and ego-holonomy-cleaned Wachter/Marchenko-Pastur Kalman Observability modes (<i>O<sub>H</sub></i>, capturing static pre-contact target elevation <i>tgt<sub>z</sub></i> where <i>B<sub>tgt</sub> = 0</i>) while rejecting nonlinear pose-coupled specular glare; and (3) <strong><code>KalmanWorldBeliefFilter(anisotropic_precision=True)</code></strong> replaces scalar per-camera weights with directional <code>[C, D]</code> observability precisions so Camera 0 carries zero shrinkage weight on Camera 1's exclusive vertical stereo slots (<i>&tau;<sub>0,z</sub> = 0</i>) while both cameras fuse on shared workspace coordinates.
</p>

<h3>10.1 Real physical SO-101 6-DoF dual-webcam hardware validation (lerobot/svla_so101_pickplace)</h3>
<p>
Table 4 and Figure 11 report 5-seed evaluations on <code>lerobot/svla_so101_pickplace</code> (<code>50</code> physical <code>so100_follower</code> episodes, <code>11,939</code> AV1 dual-webcam frames, <code>40</code> episode-disjoint training episodes and <code>10</code> held-out test episodes per seed, predicting 8-step 6-DoF physical motor targets in degrees from pure dual-webcam RGB with a constant 1D task token for <code>observation.state</code>; <code>v0.4.0</code> pairs <code>LocalRetinaContrastNorm</code> with unsupervised training-split stem warm-start white-balance <code>[0.62, 1.38]</code>, radial vignette, Gaussian glare dome, and upper-backdrop jitter plus <code>belief_include_velocity=True</code> and <code>belief_camera_dropout_prob=0.30</code> vs <code>False</code>/<code>0.35</code> on <code>v0.3.0</code>). <code>JEPAGramRegPolicy v0.4.0</code> auto-discovers stereo world ranks <code>{v14_so["v04_discovered_stereo_ranks"]}</code>, eliminates <code>v0.3.0</code>'s clean-camera trade-off (lifting Clean sub-<code>8 deg</code> precision by <code>+8.95 pp</code> from <code>68.08%</code> to <code>77.03%</code>, beating <code>v0.2.0 Concat</code> <code>75.75%</code> and <code>DiffusionPolicy</code> <code>46.47%</code>), and ranks <strong><code>#1</code> in sub-<code>8 deg</code> joint precision across all <code>5/5</code> seeds</strong> on every out-of-distribution shift and hardware blackout regime: doubling non-blackout Room Lighting/Glare/Clutter precision over <code>DiffusionPolicy</code> (<code>69.93%</code> vs <code>35.81%</code>, <code>8.19 deg</code> MAE; non-blackout room-shift latent nuisance <code>{v14_so["room_shift_latent_nuisance_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}% &plusmn; {v14_so["room_shift_latent_nuisance_pct"]["jepa_gramreg_v04_stereo"]["std"]:.2f}%</code> vs <code>{v14_so["room_shift_latent_nuisance_pct"]["diffusion_official"]["mean"]:.2f}% &plusmn; {v14_so["room_shift_latent_nuisance_pct"]["diffusion_official"]["std"]:.2f}%</code> <code>DiffusionPolicy</code>, <code>{v14_so["room_shift_latent_nuisance_pct"]["jepa_gramreg_v03_belief"]["mean"]:.2f}%</code> <code>v0.3.0</code>, and <code>100.00%</code> <code>ACTPolicy</code>/<code>v0.2.0</code>), achieving <code>#1</code> 5-seed mean precision and <code>#1</code> 5-seed mean degree MAE under Overhead Blackout (<code>56.48%</code>, <code>12.50 deg</code> mean MAE, strict lowest MAE on <code>4/5</code> seeds with Seed 11 <code>ACTPolicy</code> at <code>12.94 deg</code> vs <code>13.07 deg</code>), Side Blackout (<code>57.40%</code>, <code>10.54 deg</code>), and Simultaneous Dual-Webcam Blackout (<code>65.06%</code>, <code>9.24 deg</code>), and achieving <code>#1</code> lowest 5-seed mean blackout nuisance (<code>20.09%</code>, strict lowest on <code>4/5</code> seeds with Seed 37 <code>v0.3.0</code> at <code>33.24%</code> vs <code>35.09%</code>).
</p>

<table>
  <thead>
    <tr>
      <th>Real Physical <code>SO-101</code> Policy (<i>n = 5</i> seeds)</th>
      <th>Clean Dual-Cam<br/>(<code>&lt;8d</code> / MAE)</th>
      <th>Room Light + Glare<br/>Shift (<code>&lt;8d</code> / MAE)</th>
      <th>Overhead Webcam<br/>Blackout (<code>&lt;8d</code> / MAE)</th>
      <th>Side Webcam<br/>Blackout (<code>&lt;8d</code> / MAE)</th>
      <th>Dual-Webcam<br/>Blackout (<code>&lt;8d</code> / MAE)</th>
      <th>Blackout<br/>Nuisance (&darr;)</th>
    </tr>
  </thead>
  <tbody>
    {so14_table_html}
  </tbody>
</table>

<div class="fig">
  <img src="{img_c18}" alt="v1.4.0 Real physical SO-101 6-DoF complementary 3D stereo benchmark" />
  <div class="fig-cap"><strong>Figure 11 (<code>v1.4.0</code> / <code>lerobot_policy_jepa_gramreg v0.4.0</code>, <i>n = 5</i> seeds, Theorem 16):</strong> Real physical <code>SO-101</code> 6-DoF dual-webcam hardware validation on <code>lerobot/svla_so101_pickplace</code> across Clean, OOD Room Shift, Overhead Blackout, Side Blackout, and Simultaneous Dual-Webcam Blackout.</div>
</div>

<h3>10.2 Closed-loop 3D MuJoCo 4.2.0 6-DoF complementary stereo spatial manipulation</h3>
<p>
To test true 3D spatial triangulation where no single camera can solve the task even when clean, Table 5 and Figure 12 evaluate closed-loop 3D spherical docking (<code>&lt; 4.0 cm</code> Euclidean 3D distance across 24 episodes per regime per seed) on a 6-DoF articulated arm in <code>MuJoCo 4.2.0</code> equipped with an orthographic-like overhead camera (observing horizontal <i>(x, y)</i> while foreshortening vertical height <i>z</i>) and an oblique side camera (observing vertical elevation <i>(y, z)</i> while foreshortening lateral depth <i>x</i>), trained strictly on 96 Clean Lab 3D demonstrations (<code>1,536</code> transitions) and tested zero-shot under 180-degree flipped 3D spotlight, sign-inverted 3D specular glare, moving 3D clutter, Overhead Blackout, Side Blackout, and Simultaneous Dual-Camera Blackout (with <code>primary_clean_keypoint_filter=True</code> extending keypoint holonomy glare pruning symmetrically to Camera 0 alongside Camera 1, and <code>LocalRetinaContrastNorm</code> warm-started under <code>[0.65, 1.35]</code> white-balance + synthetic Gaussian glare dome jitter vs <code>[0.80, 1.20]</code> on non-retina stems).
</p>

<table>
  <thead>
    <tr>
      <th>3D <code>MuJoCo 4.2.0</code> 6-DoF Stereo Policy (<i>n = 5</i> seeds)</th>
      <th>Clean 3D Stereo<br/>(<code>&lt;4cm</code> / Err)</th>
      <th>Full 3D <code>RoboWild</code><br/>(<code>&lt;4cm</code> / Err)</th>
      <th>Overhead Blackout<br/>+ <code>RoboWild</code> (<code>&lt;4cm</code> / Err)</th>
      <th>Side Blackout<br/>+ <code>RoboWild</code> (<code>&lt;4cm</code>)</th>
      <th>Dual Blackout<br/>+ <code>RoboWild</code> (<code>&lt;4cm</code>)</th>
      <th>Top-Blackout<br/>Nuisance (&darr;)</th>
    </tr>
  </thead>
  <tbody>
    {mj14_table_html}
  </tbody>
</table>

<div class="fig">
  <img src="{img_c19}" alt="v1.4.0 3D MuJoCo 4.2.0 6-DoF complementary stereo benchmark" />
  <div class="fig-cap"><strong>Figure 12 (<code>v1.4.0</code> / <code>lerobot_policy_jepa_gramreg v0.4.0</code>, <i>n = 5</i> seeds, Theorem 16):</strong> Closed-loop 3D <code>MuJoCo 4.2.0</code> 6-DoF articulated-arm spatial reach across Clean 3D Stereo, Full 3D <code>RoboWild</code>, Single-Camera Blackouts, and Simultaneous Dual-Camera Blackout.</div>
</div>

<h2>11. Limitations and residual scope</h2>
<ol>
  <li><strong>Small-sample 14-DoF bimanual <code>ALOHA</code> covariance variance:</strong> On 10-episode <code>lerobot/aloha_sim_insertion_human_image</code>, empirical <code>24x24</code> covariance noise leaves <code>v0.9.0</code> <code>2.6 pp</code> behind unquenched <code>Spotlight + SIGReg + IDM</code> on 1-step Top-1 retrieval (<code>22.8%</code> vs <code>25.4%</code>) while achieving lower background nuisance (<code>7.6%</code> vs <code>9.4%</code>); live closed-loop bimanual <code>gym-aloha</code> / ViperX hardware execution remains future work beyond our single-arm 6-DoF physical <code>SO-101</code> and live 3D <code>MuJoCo 4.2.0</code> 6-DoF evaluations.</li>
  <li><strong>Open-loop action chunks vs multi-step contact MPC on multi-leg detours:</strong> In <code>v1.1.0</code> Benchmark B (off-axis random-play <code>PushT</code>) and <code>v1.2.0</code> Benchmark 2B (4-leg non-prehensile visual barrier puck-detour), reactive action-chunk execution without online multi-step contact trajectory optimization accumulates lateral re-flanking drift across sequential contact legs.</li>
  <li><strong>Held-out real hardware video trajectories vs live physical servo grasping &amp; formal-empirical boundary:</strong> Section 10.1 evaluates episode-disjoint real physical <code>SO-101</code> dual-webcam recordings (<code>lerobot/svla_so101_pickplace</code>) under Clean, OOD Room-Shift, and USB Webcam Blackout perturbations alongside a live dual-USB-webcam dry-run inference script; measuring end-to-end physical grasp completion rates on live actuated servos across varied objects requires physical benchtop trials. Finally, our 16 Lean 4.36.0 theorems verify exact algebraic, spectral, graph-cut, and posterior-precision properties rather than global convergence of non-convex neural network training under AdamW.</li>
</ol>

<h2>References</h2>
<ul style="font-size: 8.0pt; line-height: 1.35;">
  <li>Arbel, M., Terver, B., &amp; Ponce, J. (2026). PEIRA: Learning Predictive Encoders through Inter-View Regressor Alignment. <i>NeurIPS 2026</i> (arXiv:2605.17671).</li>
  <li>Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., &amp; Ballas, N. (2023). Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA). <i>CVPR 2023</i> (arXiv:2301.08243).</li>
  <li>Balestriero, R., &amp; LeCun, Y. (2025). LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics. Preprint, arXiv:2511.08544.</li>
  <li>Boissiere, M. (2026). Balanced-GramReg: Reconciling Collapse Prevention and Unstable Continuous Control in Joint-Embedding Predictive Architectures. Zenodo Preprint, DOI: <code>10.5281/zenodo.25316851</code>.</li>
  <li>Burda, Y., Edwards, H., Storkey, A., &amp; Klimov, O. (2019). Exploration by Random Network Distillation (RND). <i>ICLR 2019</i> (arXiv:1810.12894).</li>
  <li>Byrd, M., Wright, R., &amp; Ha, S. (2026). CF-JEPA: Improving Robustness of JEPA World Models via Controllability Factorization. Preprint, arXiv:2610.00727.</li>
  <li>Cadene, R., Alibert, S., Soare, A., Gallouedec, Q., Zouitine, A., Palma, S., Kooijmans, P., Aractingi, M., Shukor, M., et al., &amp; Wolf, T. (2024-2026). LeRobot: State-of-the-art Machine Learning for Real-World Robotics in PyTorch. Hugging Face Open-Source Repository, <code>github.com/huggingface/lerobot</code>.</li>
  <li>Chen, T. (2026). Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical Impossibility Result for Predictive Representation Learning. Preprint (December 2026), arXiv:2612.26987.</li>
  <li>Chew, L. P. (1989). There are planar graphs almost as good as the complete graph. <i>Journal of Computer and System Sciences</i>, 39(2), 205-219.</li>
  <li>Chi, C., Xu, Z., Feng, S., Cousineau, E., Du, Y., Burchfiel, B., Tedrake, R., &amp; Song, S. (2023). Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. <i>RSS 2023</i> (arXiv:2303.04137).</li>
  <li>Das, R., &amp; Chaudhari, P. (2026). LeJEPA Features Are Not Isotropic, and Should Not Be (PolarReg). Preprint, arXiv:2611.31216.</li>
  <li>Fu, M., Siebert, T., Halicki, E., &amp; Balestriero, R. (2026). LeWAM: End-to-End World and Action Modeling with JEPAs. Preprint, arXiv:2610.12818.</li>
  <li>He, Y.-P., Wang, P.-Q., Li, F., et al., &amp; Chen, Y.-P. (2026). QCG: Calibrated Directed Geometry for Planning with Visual World Models. Preprint, arXiv:2612.09709.</li>
  <li>Ivashkov, P., Balestriero, R., &amp; Scholkopf, B. (2026). Sensorimotor World Models: Perception for Action via Inverse Dynamics (SMWM). Preprint, arXiv:2606.20104.</li>
  <li>Jin, Z., Li, S., Qin, Y., Cao, D., &amp; Zhao, Y. (2026). Preplay: Global Reachability Graph Planning in Latent World Models. Preprint, arXiv:2612.21260.</li>
  <li>Jin, Z., Zhang, Y., Liu, Y., et al., &amp; Pavone, M. (2026). DeepJEPA: Scaling World Models from Within. Preprint, arXiv:2610.00368.</li>
  <li>Kalman, R. E. (1960). On the General Theory of Control Systems. <i>Proceedings of the 1st IFAC World Congress</i>, 1, 481-492.</li>
  <li>Karmann, M., Li, S., Interno, C., Andreis, B., Klindt, D. A., Balestriero, R., Gu, J., Torr, P. H. S., et al. (2026). MotionJEPA: Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space (DISReg). <i>ICLR 2027</i> (arXiv:2609.23881).</li>
  <li>Klindt, D., LeCun, Y., &amp; Balestriero, R. (2026). When Does LeJEPA Learn a World Model? (<i>NeurIPS 2026</i>, arXiv:2605.26379); and Patel, N., &amp; Balestriero, R. (2025). Task Priors (arXiv:2507.09871; OpenReview:NhYAjAAdQT).</li>
  <li>Kobanda, A., &amp; Radji, W. (2026). Intrinsic-Energy Joint Embedding Predictive Architectures Induce Quasimetric Spaces (IE-JEPA). Preprint, arXiv:2602.12245.</li>
  <li>Kuang, Y.-L., Dagade, Y., Le Lidec, Q., Maes, L., Balestriero, R., &amp; LeCun, Y. (2026). LpWM: A Case for Sparse Representations in World Models (RDMReg). Preprint, arXiv:2608.22764.</li>
  <li>Li, J., &amp; Song, Z.-Y. (2026). Invariance Is Not Enough: Action-Grounding for Distractor-Robust Planning with JEPA World Models (CALI). Preprint, arXiv:2612.07779.</li>
  <li>Li, J., Shen, Y., Huang, M., Yang, B., Ma, J., Yu, Z., Cui, S., &amp; Zhang, C. (2026). A2-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models. Preprint (December 2026), arXiv:2612.28528.</li>
  <li>Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., &amp; Le, M. (2023). Flow Matching for Generative Modeling. <i>ICLR 2023</i> (arXiv:2210.02747).</li>
  <li>Liu, X., Gong, C., &amp; Liu, Q. (2023). Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. <i>ICLR 2023</i> (arXiv:2209.03003).</li>
  <li>Lv, K., Fan, H., &amp; Dong, X.-P. (2026). LeShell: Planning on the Gaussian Shell of LeWorldModel. Preprint, arXiv:2612.27309.</li>
  <li>Ma, J.-H., Hu, Q.-B., Qin, Y.-R., et al., &amp; Zhang, R.-M. (2026). Decoupled Latent Dynamics for Reconstruction-Free World Models (DeWM). Preprint, arXiv:2612.28582.</li>
  <li>Maes, L., Le Lidec, Q., Scieur, D., LeCun, Y., &amp; Balestriero, R. (2026). LeWorldModel &amp; stable-worldmodel. Preprints, arXiv:2603.19312 &amp; arXiv:2605.21800.</li>
  <li>Marchenko, V. A., &amp; Pastur, L. A. (1967). Distribution of Eigenvalues for Some Sets of Random Matrices. <i>Matematicheskii Sbornik</i>, 72(4), 507-536.</li>
  <li>Nam, H., Le Lidec, Q., Maes, L., LeCun, Y., &amp; Balestriero, R. (2026). Causal-JEPA: Learning World Models through Object-Level Latent Masking. Preprint, arXiv:2602.11389.</li>
  <li>Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., et al., &amp; Bojanowski, P. (2024). DINOv2: Learning Robust Visual Features without Supervision. <i>TMLR 2024</i> (arXiv:2304.07193).</li>
  <li>Oved, T., &amp; Wolf, L. (2026). Short Hops, Long Plans: Training-Free Long-Horizon Planning with JEPA World Models. Preprint, arXiv:2612.11606.</li>
  <li>Pathak, D., Agrawal, P., Efros, A. A., &amp; Darrell, T. (2017). Curiosity-driven Exploration by Self-supervised Prediction. <i>ICML 2017</i> (arXiv:1705.05363).</li>
  <li>Ren, M., Wang, Y., Hoang, C., Kuang, Y., &amp; LeCun, Y. (2026). The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps (Slow SVReg). Preprint, arXiv:2611.35007.</li>
  <li>Schonemann, P. H. (1966). A Generalized Solution of the Orthogonal Procrustes Problem. <i>Psychometrika</i>, 31(1), 1-10.</li>
  <li>Shen, H., Liu, X., Jiang, Y., et al., &amp; Tao, Q. (2026). LiND-JEPA: Structured Linear-Nonlinear Dynamics for Latent World Models. Preprint, arXiv:2611.40543.</li>
  <li>Sobal, V., LeCun, Y., Ballas, N., et al. (2025). PLDM: Planning with Latent Dynamics Models (arXiv:2502.14819); and Terver, B., Yang, T.-Y., Ponce, J., Bardes, A., &amp; LeCun, Y. (2025). jepa-wms (arXiv:2512.24497).</li>
  <li>Sun, J., Feng, Y., Liu, M., Xu, H., Ye, L., Han, Z., Bai, H., Zhang, Y., Zhao, H., &amp; Zhang, G. (2026). SADL: On the Demand-Supply Geometry of Representation Collapse. <i>ICLR 2027</i> (arXiv:2611.21596).</li>
  <li>Tassa, Y., Doron, Y., Muldal, A., Erez, T., Li, Y., et al., &amp; Riedmiller, M. (2018). DeepMind Control Suite. Technical Report, arXiv:1801.00690.</li>
  <li>Terver, B., Balestriero, R., Dervishi, M., Fan, D., Garrido, Q., et al., LeCun, Y., &amp; Bar, A. (2026). EB-JEPA: A Lightweight Library for Energy-Based JEPAs. Preprint, arXiv:2602.03604.</li>
  <li>Tian, H., Wen, C.-Y., &amp; Li, S. (2026). Round-Trip Check for Latent World Models. Preprint, arXiv:2611.27124.</li>
  <li>Toso, L. F., LeCun, Y., Anderson, J., &amp; Bounou, O. (2026). Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models. Preprint, arXiv:2610.07540.</li>
  <li>Wachter, K. W. (1980). The Limiting Empirical Measure of Multiple Discriminant Ratios. <i>Annals of Statistics</i>, 8(5), 937-957.</li>
  <li>Wen, X., Ma, J.-H., Liu, W.-X., &amp; Zhang, R.-M. (2026). CoWM: Budget-Adaptive Latent Planning with Action-Coherent World Model. Preprint, arXiv:2612.28519.</li>
  <li>Xu, T.-C., Zhong, Y., Zhao, W.-B., &amp; Wang, Z.-C. (2026). Inertial-JEPA: Efficient Object-Centric World Modeling Based on Inertial Residuals. Preprint, arXiv:2612.26477.</li>
  <li>Zhang, W., Terver, B., Rabbat, M. G., LeCun, Y., &amp; Balestriero, R. (2026). H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning. Preprint, arXiv:2610.06805.</li>
  <li>Zhang, Y., Lian, S., Yu, B., Liu, H., Wu, C., et al., &amp; Chen, K. (2026). 360-JEPA: Latent Prediction Is All You Need. Preprint (December 2026), arXiv:2612.22573.</li>
  <li>Zhao, T. Z., Kumar, V., Levine, S., &amp; Finn, C. (2023). Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (Action Chunking with Transformers / ALOHA). <i>RSS 2023</i> (arXiv:2304.13705).</li>
  <li>Zhao, Y., Sun, W., He, J.-H., Dai, Y.-Y., &amp; Wang, Q. (2026). Zero-Shot Control from Latent World Models via Compiled Transition Memory (JEPA-CTS). Preprint, arXiv:2612.09657.</li>
  <li>Zhao, K., Nie, D., Lin, Y., Luo, Z., Gu, Y., Fan, D.-P., &amp; Zeng, D. (2026). Sub-JEPA: Subspace Gaussian Regularization for Stable End-to-End World Models. Preprint, arXiv:2605.09241.</li>
  <li>Zhou, G., Pan, H., LeCun, Y., &amp; Pinto, L. (2024). DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning. Preprint, arXiv:2411.04983.</li>
  <li>Zoabi, T., Ali, A., &amp; Wolf, L. (2026). Hamiltonian JEPA: Action-Conditioned World Models with an Inherited Control State. Preprint, arXiv:2609.33497.</li>
</ul>

</body>
</html>
"""
    if "\u2014" in html or "\u2013" in html:
        raise ValueError("Manuscript HTML contains disallowed em-dash or en-dash characters.")
    return html


def compile_pdf(out_pdf: Path = OUT_PDF) -> dict[str, object]:
    html = build_html_manuscript()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    browser = _find_browser()

    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "paper2_v14.html"
        html_path.write_text(html, encoding="utf-8")
        file_uri = html_path.resolve().as_uri()
        subprocess.run(
            [
                browser,
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={out_pdf}",
                file_uri,
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    if not out_pdf.exists() or out_pdf.stat().st_size < 50_000:
        raise RuntimeError(f"Failed to generate valid PDF at {out_pdf}")

    import fitz

    doc = fitz.open(str(out_pdf))
    num_pages = len(doc)
    doc.close()
    return {
        "pdf_path": str(out_pdf),
        "size_bytes": out_pdf.stat().st_size,
        "num_pages": num_pages,
    }


if __name__ == "__main__":
    info = compile_pdf()
    print(json.dumps(info, indent=2))
