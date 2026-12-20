"""Deterministic Paper #2 (`jepa-gramreg v1.1.0`) Academic Preprint PDF Compiler.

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

    img_c7 = _b64_png("card7_v04_chen_escape_and_5seed_atlas.png")
    img_c8 = _b64_png("card8_v05_community_benchmarks.png")
    img_c10 = _b64_png("card10_v06_subspace_flow.png")
    img_c11 = _b64_png("card11_v07_gramian_curiosity.png")
    img_c12 = _b64_png("card12_v09_lerobot_benchmarks.png")
    img_c13 = _b64_png("card13_v10_kalman_minimal_realization.png")
    img_c14 = _b64_png("card14_v11_contact_transitive_9way.png")

    lean_tr_html = "\n".join(
        f"<tr><td><code>{t}</code></td><td><code>lean/{f}</code></td><td><code>{d}</code></td><td><code>{a}</code></td></tr>"
        for t, f, d, a in decl_rows
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Contact-Transitive and Kalman Minimal-Realization World Models: Escaping Background Collapse, Symmetric Bifurcations, Noisy-TV Traps, Pre-Contact Blindness, and Ego-Shadow Illusions in JEPAs</title>
<style>
  @page {{
    size: A4;
    margin: 16mm 15mm 16mm 15mm;
  }}
  body {{
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 9.8pt;
    line-height: 1.44;
    color: #111827;
    margin: 0;
    padding: 0;
  }}
  h1 {{
    font-size: 16.5pt;
    line-height: 1.22;
    text-align: center;
    margin: 0 0 8pt 0;
    color: #0f172a;
  }}
  .authors {{
    text-align: center;
    font-size: 10.2pt;
    margin-bottom: 10pt;
    color: #1f2937;
  }}
  .meta-links {{
    text-align: center;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.2pt;
    color: #334155;
    margin-bottom: 12pt;
  }}
  .abstract-box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 4pt;
    padding: 9pt 12pt;
    margin-bottom: 12pt;
    font-size: 9.2pt;
  }}
  .abstract-title {{
    font-weight: bold;
    text-transform: uppercase;
    font-size: 8.5pt;
    letter-spacing: 0.04em;
    margin-bottom: 4pt;
    color: #0f172a;
  }}
  h2 {{
    font-size: 12pt;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 2pt;
    margin: 13pt 0 6pt 0;
    color: #0f172a;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.3pt;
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
    font-size: 8.2pt;
    page-break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 3.5pt 5pt;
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
    font-size: 8.0pt;
    background: #f1f5f9;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
  }}
  .eq {{
    font-family: "Cambria Math", "Georgia", serif;
    background: #f8fafc;
    border-left: 2.5pt solid #16a34a;
    padding: 4pt 8pt;
    margin: 5pt 0 7pt 0;
    font-size: 9.2pt;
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
    font-size: 8.2pt;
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

<h1>Contact-Transitive and Kalman Minimal-Realization World Models: Escaping Background Collapse, Symmetric Bifurcations, Noisy-TV Traps, Pre-Contact Blindness, and Ego-Shadow Illusions in JEPAs</h1>

<div class="authors">
  <strong>Manuel Boissiere</strong> (Independent Researcher, United Kingdom · ORCID: 0009-0002-8942-9091)<br/>
  Preprint Technical Report for <code>jepa-gramreg v1.1.0</code> · December 20, 2026
</div>

<div class="meta-links">
  Code &amp; Lean 4.36.0 Proofs: https://github.com/TPFLegionaire/jepa-gramre &middot;
  Live Space: https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg<br/>
  Visual Colab Quickstart: https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb &middot;
  Paper #1 DOI: 10.5281/zenodo.25316851
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  Joint-Embedding Predictive Architectures (JEPAs) prevent representation collapse via isotropic covariance penalties (<code>VICReg</code>, <code>SIGReg</code>) that force unit variance across all <i>D</i> latent axes. In Paper #1 (<code>v0.1.0</code>, Zenodo <code>10.5281/zenodo.25316851</code>), we proved that isotropic whitening attenuates unstable controllable modes exponentially with horizon <i>H</i> and introduced <code>Balanced-GramReg</code>. However, scaling self-supervised world models to multi-room exploration, contact-rich manipulation, pretrained Vision Transformers (<code>DINOv2</code>/<code>DINOv3</code>), Hugging Face <code>LeRobot</code> datasets, and reward-free random play exposes seven additional failure modes: (1) slow-background global optima (<code>arXiv:2612.26987</code>) and multi-dimensional background dominance in <code>SIGReg + IDM</code> models; (2) spatial dilution of thin manipulators under <code>1x1 AvgPool</code> readouts; (3) deterministic L2 midpoint collapse across symmetric contact bifurcations; (4) Noisy-TV addiction during online curiosity-driven data collection; (5) dependence on oracle controllable rank hints; (6) pre-contact passive-object blindness (<i>B<sub>z</sub> = 0</i> prior to grasp); and (7) reward-free random-play object blindness and holonomic ego-shadow illusions, where passive objects bumped on only 5-17% of undirected play steps lack policy observability (<i>O<sub>H</sub> = 0</i>) while curved overhead-lamp cast shadows move on 100% of motor steps and reverse under shifted illumination.
  <br/><br/>
  We present <code>jepa-gramreg v1.1.0</code>, unifying 13 machine-checked Lean 4.36.0 theorems (<code>0 sorry</code>, <code>0</code> custom axioms) with modular PyTorch layers that resolve each failure mode. Across 5 random seeds (<code>11, 23, 37, 53, 71</code>) on an NVIDIA RTX 3090: <code>SupplyCoupledBalancedGramReg</code> escapes the 10,000-background persistence trap (<code>{b04a["mean_shifted_bg_acc_pct"]["gramreg_v04_supply_idm"]:.1f}%</code> vs <code>{b04a["mean_shifted_bg_acc_pct"]["lewm_sigreg"]:.2f}%</code> <code>LeWM</code> and <code>{b04a["mean_shifted_bg_acc_pct"]["a2_jepa_sigreg_idm"]:.2f}%</code> <code>A2-JEPA</code>) and achieves <code>100.0%</code> <code>5/5</code>-seed 180-degree RGB swing-up; <code>DINOv2ControlAdapter</code> lifts 3D MuJoCo <code>reacher-easy</code> shifted-background reach <code>5.0x</code> over <code>SIGReg</code> (<code>{b05_rc["mean_target_reach_pct"]["v05_gramreg"]:.1f}%</code> vs <code>{b05_rc["mean_target_reach_pct"]["sigreg"]:.1f}%</code>); <code>GramianSubspaceFlowPredictor</code> resolves bimodal <code>PushT</code> docking (<code>{b06b["mean_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]:.1f}%</code> vs <code>{b06b["mean_dual_dock_iou_pct"]["det_l2_gramreg_v05"]:.1f}%</code> deterministic L2 IoU, <code>0.00000</code> nullspace noise); <code>GramianCuriosityExplorer</code> reaches <code>{b07b["mean_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}% &plusmn; {b07b["std_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}%</code> shifted-background visual arena goals vs <code>{b07b["mean_downstream_visual_reach_pct"]["ambient_curiosity"]:.1f}%</code> ambient curiosity; <code>LeRobotGramRegWorldModel</code> cuts background nuisance <code>12.2x</code> below a matched <code>Spotlight + SIGReg</code> ablation on <code>lerobot/pusht_image</code> (<code>{b09a["mean_paired_background_nuisance_pct"]["lerobot_gramreg_v09"]:.1f}%</code> vs <code>{b09a["mean_paired_background_nuisance_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}%</code>, <code>{b09a["mean_shifted_bg_latent_mpc_top1_pct"]["lerobot_gramreg_v09"]:.1f}%</code> vs <code>{b09a["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_avgpool_sigreg"]:.1f}%</code> <code>LeWM</code> Top-1); <code>KalmanMinimalGramReg</code> recovers exact <code>2 + 4 = 6</code> task rank on goal-directed pre-contact Pick-and-Insert (<code>{b10a["mean_2stage_pick_insert_success_pct"]["v10_kalman_minimal_realization"]:.1f}%</code> vs <code>{b10a["mean_2stage_pick_insert_success_pct"]["v09_pure_controllability"]:.1f}%</code> pure <code>W<sub>H</sub></code>); and <code>ContactTransitiveGramReg</code> (<code>CTC-JEPA</code>, Theorem 13) beats 8 contemporary JEPA families (<code>LeWM</code>, <code>SADL</code>, <code>MotionJEPA</code>, <code>LpWM</code>, <code>Slow SVReg</code>, <code>SMWM</code>, <code>CF-JEPA</code>, and <code>v1.0.1</code>) on 100% reward-free random play, reaching <code>{b11a["mean_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}% &plusmn; {b11a["std_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}%</code> 2-object sequential reach under flipped lighting (vs <code>0.0%-0.6%</code> across all 8 baselines, passive-object <i>R<sup>2</sup></i> = <code>{b11a["mean_passive_objects_r2"]["v110_contact_transitive"]:.3f}</code>, <code>{b11a["mean_shifted_room_and_lamp_nuisance_pct"]["v110_contact_transitive"]:.1f}%</code> nuisance) and leading off-axis <code>DINOv2-S/14</code> random-play closed-loop <code>PushT</code> (<code>{b11b["mean_closedloop_goal_iou_pct"]["v110_contact_transitive"]:.1f}% &plusmn; {b11b["std_closedloop_goal_iou_pct"]["v110_contact_transitive"]:.1f}%</code> IoU, resting T-block <i>R<sup>2</sup></i> = <code>{b11b["mean_subspace_resting_block_r2"]["v110_contact_transitive"]:.3f}</code>).
</div>

<h2>1. Introduction and scope separation</h2>
<p>
Self-supervised world models learn compact state representations directly from high-dimensional observations by predicting future latent embeddings rather than reconstructing raw camera pixels (Assran et al., 2023; Zhou et al., 2024; Sobal et al., 2025; Terver et al., 2026; Maes et al., 2026). While isotropic variance-covariance regularization (Balestriero and LeCun, 2025) and recent non-isotropic, sparse, slowness, displacement, or pure inverse-dynamics formulations (Ivashkov et al., 2026; Kuang et al., 2026; Karmann et al., 2026; Zoabi et al., 2026; Byrd et al., 2026; Das and Chaudhari, 2026; Ren et al., 2026) mitigate constant collapse, closed-loop robotic control under visual clutter, passive multi-object contact, and ego-motion cast shadows imposes strict system-theoretic identifiability constraints.
</p>
<p>
Following strict epistemic separation between formal verification and non-convex empirical deep learning, Section 2 summarizes all 13 kernel-checked Lean 4.36.0 theorems (compiled under <code>-DwarningAsError=true</code> with zero external Mathlib dependencies, zero <code>sorry</code> tokens, zero <code>native_decide</code> calls, and only core <code>propext</code> and <code>Quot.sound</code> axioms). Sections 3 through 7 report deterministic 5-seed empirical benchmarks (seeds <code>11, 23, 37, 53, 71</code>) on PyTorch 2.x, Meta <code>DINOv2-S/14</code> (<code>Apache-2.0</code>), MuJoCo <code>dm_control</code>, <code>pymunk</code> contact physics, and official Hugging Face <code>LeRobot</code> Parquet datasets. Section 8 documents residual limitations.
</p>

<h2>2. Machine-checked formal foundations (Lean 4.36.0, Theorems 1 to 13)</h2>
<p>
Table 1 lists the 11 verified top-level Lean proof declarations covering Theorems 1 through 13 in <code>lean/declarations.tsv</code>, audited automatically in continuous integration by <code>scripts/verify_lean_zero_sorry.py</code>.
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

<h3>Key algebraic results added since v0.1.0 (Theorems 4 through 13)</h3>
<ul>
  <li><strong>Identifiable block-sum drift diagnosis during hierarchical waypoint tracking (Theorems 4 and 5, <code>v0.2.0</code>):</strong> While hierarchical JEPA subgoal and graph planning is established in prior literature (<code>H-JEPA</code> <code>arXiv:2610.06805</code>; <code>JEPA-CTS</code> <code>arXiv:2612.09657</code>; <code>Short Hops, Long Plans</code> <code>arXiv:2612.11606</code>; <code>LeShell</code> <code>arXiv:2612.27309</code>; <code>Preplay</code> <code>arXiv:2612.21260</code>), Theorems 4 and 5 prove that 1-step forward-inverse gates vanish inside open dead-end pockets prior to wall contact and per-step inverse dynamics is unidentifiable under zero-sum perturbations <i>(a<sub>1</sub> + &delta;, a<sub>2</sub> - &delta;)</i>, whereas <i>k</i>-step action block-sums isolate physical force drift from visual OOD shifts.</li>
  <li><strong>Closed-manifold global cancellation (Theorem 6, <code>v0.3.0</code>):</strong> Around any periodic rotary cycle <i>h<sub>N</sub> = h<sub>0</sub></i> on <i>S<sup>1</sup></i>, global linear control Jacobians sum identically to zero, motivating multi-chart <code>AtlasGramReg</code>.</li>
  <li><strong>Persistent-background escape &amp; multi-dimensional clutter dominance (Theorems 7 and 8, <code>v0.4.0</code>):</strong> Motivated by Chen's December 2026 impossibility preprint (<code>arXiv:2612.26987</code>), whenever background persistence exceeds controllable state persistence (<i>r<sub>A</sub> &lt; r<sub>D</sub></i>), every action-blind marginal JEPA prefers the uncontrollable background. Adding an IDM while retaining isotropic <code>SIGReg</code> (<code>A2-JEPA</code>, <code>arXiv:2612.28528</code>) still populates the remaining <i>K<sub>null</sub></i> channels with unit-variance background clutter (<i>K<sub>null</sub> &middot; bg_shift &gt; ctrl_signal</i>), whereas <code>Balanced-GramReg</code> nullspace quenching restores controllable signal dominance.</li>
  <li><strong>Symmetric bifurcation L2 collapse &amp; subspace flow isolation (Theorem 9, <code>v0.6.0</code>):</strong> Across any symmetric contact split <i>{{z<sub>0</sub> + &Delta;, z<sub>0</sub> - &Delta;}}</i> (<i>&Delta; &ne; 0</i>), L2 risk decomposes as <i>2(&zcirc; - z<sub>0</sub>)<sup>2</sup> + 2&Delta;<sup>2</sup></i>, forcing deterministic predictors into the unbranched dead-zone midpoint <i>z<sub>0</sub></i>, whereas conditional Rectified Flow Matching inside Procrustes-anchored <i>U<sub>ctrl</sub></i> achieves zero branch bias and eliminates <i>K<sub>null</sub></i> ambient diffusion error.</li>
  <li><strong>Noisy-TV curiosity hijack, Marchenko-Pastur auto-rank, and ambient visitation invariance (Theorems 10 and 11, <code>v0.7.0</code> and <code>v0.8.0</code>):</strong> Ambient prediction-error curiosity is strictly hijacked whenever <i>K<sub>null</sub> &middot; tv_noise &gt; &delta;<sub>frontier</sub></i>, whereas projecting surprise onto <i>U<sub>ctrl</sub></i> assigns exact zero reward to <i>ker W<sub>H</sub></i>. Studentizing <i>W<sub>SNR</sub> = M W<sub>H</sub> M</i> against residual innovation precision separates controllable modes above the Marchenko-Pastur Wishart upper edge without an oracle <code>subspace_dim</code> hint, and storing visitation memory in raw ambient coordinates preserves exact isometric distances under orthogonal basis rotations.</li>
  <li><strong>Kalman minimal-realization controllability-observability duality (Theorem 12, <code>v1.0.0</code> / <code>v1.0.1</code>):</strong> Prior to gripper contact, resting tabletop objects satisfy <i>w<sub>obj</sub> &le; &tau;<sub>w</sub></i> in <i>W<sub>H</sub></i> and are discarded by pure controllability masking (incurring grasping regret <i>c<sub>obj</sub><sup>2</sup> v<sub>obj</sub> &gt; 0</i>). Unifying controllable modes with Wachter/Marchenko-Pastur canonical causal observability modes (<i>(w &gt; &tau;<sub>w</sub>) &or; (o &gt; &tau;<sub>o</sub>)</i>) retains actuated joints, rescues pre-contact task manipulands, and quenches true <i>ker W<sub>H</sub> &cap; ker O<sub>H</sub></i> clutter.</li>
  <li><strong>Contact-transitive controllability &amp; holonomic ego-shadow immunity (Theorem 13, <code>v1.1.0</code>):</strong> During reward-free random play (<i>o<sub>obj</sub> &le; &tau;<sub>o</sub></i>), passive physical objects bumped on sparse collisions (<i>w<sub>obj</sub> &le; &tau;<sub>w</sub></i>, Fisher contact-to-free innovation ratio <i>f<sub>obj</sub> &gt; &tau;<sub>f</sub></i>, causal impulse alignment <i>p<sub>obj</sub> &gt; &tau;<sub>p</sub></i>) are erased by both pure 1-step IDM/controllability (<code>SMWM</code>, <code>CF-JEPA</code>) and pre-contact Kalman (<code>v1.0.1</code>), while memoryless holonomic ego-shadows (<i>w<sub>sh</sub> &gt; &tau;<sub>w</sub></i>, independent Hankel memory <i>h<sub>sh</sub> &le; &tau;<sub>h</sub></i>) inject positive flipped-lighting regret <i>c<sub>sh</sub><sup>2</sup> &delta;<sub>light</sub> &gt; 0</i>; Contact-Transitive Controllability retains true ego states, prunes holonomic shadows, rescues sparse-contact objects, rejects bursty Noisy-TVs and slow wallpaper, and strictly generalizes Theorem 12.</li>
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
On real pretrained Meta <code>vit_small_patch14_dinov2.lvd142m</code> (<code>140x140</code> RGB, <code>&gt;90%</code> moving video clutter, unseen shifted goal scenes), <code>DINOv2ControlAdapter</code> pairs contrast-invariant keypoint coordinates with spotlight-attended sub-patch <code>DINOv2</code> value vectors. Across 5 seeds, it lifts 3D MuJoCo <code>cartpole-balance</code> normalized return from <code>{b05_cp["mean_norm_return_1000"]["sigreg"]:.1f} &plusmn; {b05_cp["std_norm_return_1000"]["sigreg"]:.1f}</code> (<code>SIGReg</code>, <code>{b05_cp["mean_nuisance_variance_pct"]["sigreg"]:.1f}%</code> nuisance) and <code>{b05_cp["mean_norm_return_1000"]["a2_jepa"]:.1f} &plusmn; {b05_cp["std_norm_return_1000"]["a2_jepa"]:.1f}</code> (<code>A2-JEPA</code>, <code>{b05_cp["mean_nuisance_variance_pct"]["a2_jepa"]:.1f}%</code> nuisance) to <code>{b05_cp["mean_norm_return_1000"]["v05_gramreg"]:.1f} &plusmn; {b05_cp["std_norm_return_1000"]["v05_gramreg"]:.1f}</code> (<code>{b05_cp["mean_nuisance_variance_pct"]["v05_gramreg"]:.1f}%</code> nuisance), lifts 3D MuJoCo <code>reacher-easy</code> shifted-background target reach <code>5.0x</code> over <code>SIGReg</code> (<code>{b05_rc["mean_target_reach_pct"]["v05_gramreg"]:.1f}%</code> vs <code>{b05_rc["mean_target_reach_pct"]["sigreg"]:.1f}%</code>, fingertip distance <code>{b05_rc["mean_final_dist_cm"]["v05_gramreg"]:.2f} cm</code> vs <code>{b05_rc["mean_final_dist_cm"]["sigreg"]:.2f} cm</code>), and lifts rigid-body <code>PushT</code> block pose decoding from <code>R2 = {b05_pt["mean_block_pose_r2"]["sigreg"]:.3f}</code> to <code>{b05_pt["mean_block_pose_r2"]["v05_gramreg"]:.3f}</code>.
</p>

<div class="fig">
  <img src="{img_c8}" alt="v0.5.0 DINOv2 community benchmarks" />
  <div class="fig-cap"><strong>Figure 2 (<code>v0.5.0</code>, <i>n = 5</i> seeds, pretrained Meta <code>DINOv2-S/14</code>):</strong> Closed-loop 3D MuJoCo <code>cartpole-balance</code>, shifted-background <code>reacher-easy</code>, and 2D rigid-body <code>pymunk</code> <code>PushT</code> under <code>&gt;90%</code> dynamic video background clutter.</div>
</div>

<h2>4. Multimodal subspace flow and Noisy-TV-immune online exploration (v0.6.0 to v0.8.0)</h2>
<p>
To resolve symmetric contact bifurcations without diffusing across uncontrollable background channels, <code>GramianSubspaceFlowPredictor</code> anchors <i>U<sub>ctrl</sub></i> across SGD updates via orthogonal Procrustes alignment (<i>R* = P Q<sup>T</sup> &isin; O(d)</i>) and integrates a 12-step Heun Rectified Flow ODE strictly inside <i>U<sub>ctrl</sub></i>. Across 5 seeds, it lifts 16D bifurcation-corridor safe goal reach <code>8.0x</code> over deterministic L2 (<code>{b06a["mean_safe_goal_pct"]["subspace_flow_gramreg_v06"]:.1f}% &plusmn; {b06a["std_safe_goal_pct"]["subspace_flow_gramreg_v06"]:.1f}%</code> vs <code>{b06a["mean_safe_goal_pct"]["det_l2_gramreg_v05"]:.1f}% &plusmn; {b06a["std_safe_goal_pct"]["det_l2_gramreg_v05"]:.1f}%</code>, cutting collision crashes from <code>{b06a["mean_crash_pct"]["det_l2_gramreg_v05"]:.1f}%</code> to <code>{b06a["mean_crash_pct"]["subspace_flow_gramreg_v06"]:.1f}%</code> with exact <code>{b06a["mean_nullspace_generative_spread"]["subspace_flow_gramreg_v06"]:.5f}</code> nullspace spread) and lifts <code>DINOv2-S/14</code> symmetric Dual-Dock <code>PushT</code> Shapely IoU <code>2.91x</code> over deterministic L2 (<code>{b06b["mean_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]:.1f}% &plusmn; {b06b["std_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]:.1f}%</code> vs <code>{b06b["mean_dual_dock_iou_pct"]["det_l2_gramreg_v05"]:.1f}%</code>, cutting bimodal Chamfer error from <code>{b06b["mean_bimodal_chamfer_error"]["det_l2_gramreg_v05"]:.3f}</code> to <code>{b06b["mean_bimodal_chamfer_error"]["subspace_flow_gramreg_v06"]:.3f}</code>).
</p>

<div class="fig">
  <img src="{img_c10}" alt="v0.6.0 Subspace Flow benchmarks" />
  <div class="fig-cap"><strong>Figure 3 (<code>v0.6.0</code>, <i>n = 5</i> seeds):</strong> Procrustes-anchored <code>GramianSubspaceFlowPredictor</code> resolving symmetric contact bifurcations on the 16D wedge corridor and <code>DINOv2-S/14</code> Dual-Dock <code>PushT</code>.</div>
</div>

<p>
For autonomous online data collection, <code>GramianCuriosityExplorer</code> projects ensemble heteroscedastic Shannon information gain and kinetic-gated Mahalanobis + RBF novelty strictly onto <i>U<sub>ctrl</sub></i>. On the 16D Noisy-TV plant, it lifts zero-shot outer-room goal reach from <code>0.0%</code> (<code>Random</code> and <code>Ambient</code>) to <code>{b07a["mean_downstream_goal_reach_pct"]["gramian_curiosity_v07"]:.1f}%</code> with oracle <i>d = 2</i> and further to <strong><code>92.2%</code> vs <code>1.7%</code> matched Ambient</strong> in <code>v0.8.0</code> with zero-hint Marchenko-Pastur auto-rank (<code>subspace_dim=None</code>, recovering exact ranks <code>[2, 2, 2, 2, 2]</code> and cutting Noisy-TV dwell <code>6.3x</code> from <code>72.1%</code> to <code>11.5%</code>). On the <code>DINOv2-S/14</code> 4-quadrant visual arena with a <code>21.0x</code>-entropy broadcast Noisy-TV corner, it cuts TV addiction steps from <code>{b07b["mean_noisy_tv_addiction_pct"]["ambient_curiosity"]:.1f}%</code> to <code>{b07b["mean_noisy_tv_addiction_pct"]["gramian_curiosity_v07"]:.1f}%</code> and reaches <code>{b07b["mean_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}% &plusmn; {b07b["std_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}%</code> zero-shot shifted-background outer-room visual goals vs <code>{b07b["mean_downstream_visual_reach_pct"]["ambient_curiosity"]:.1f}% &plusmn; {b07b["std_downstream_visual_reach_pct"]["ambient_curiosity"]:.1f}%</code> ambient curiosity.
</p>

<div class="fig">
  <img src="{img_c11}" alt="v0.7.0 Gramian Curiosity benchmarks" />
  <div class="fig-cap"><strong>Figure 4 (<code>v0.7.0</code>, <i>n = 5</i> seeds):</strong> Autonomous online exploration escaping the Noisy-TV trap on the 16D two-regime plant and pretrained <code>DINOv2-S/14</code> 4-quadrant visual arena.</div>
</div>

<h2>5. Real recorded Hugging Face LeRobot camera benchmarks (v0.9.0)</h2>
<p>
<code>jepa_gramreg.lerobot</code> introduces <code>extract_lerobot_transition_batch</code> (filtering cross-episode <code>episode_index</code> and <code>next.done</code> reset boundaries), persisted <code>LeRobotActionNormalizer</code> buffers across pixel and radian units, and per-DoF controllable trace scaling (<code>min_var_per_ctrl_dim = 0.85</code>, <code>ctrl_threshold_rel = 1e-4</code>) to prevent small-amplitude wrist and gripper pinches from being starved on high-DoF manipulators. Table 2 and Figure 5 report 5-seed evaluations on official <code>MIT</code>-licensed human-teleoperated Parquet datasets held out strictly by <code>episode_index</code> under unseen shifted goal backgrounds.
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
      <td rowspan="4"><strong><code>lerobot/pusht_image</code></strong><br/>(160 train / 45 held-out eps,<br/><code>{b09a["mean_background_clutter_pixels_pct"]:.1f}%</code> video clutter)</td>
      <td>Shifted-BG Latent-MPC Top-1 (%)</td>
      <td><code>{b09a["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_avgpool_sigreg"]:.1f}%</code></td>
      <td><code>{b09a["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_avgpool_a2jepa"]:.1f}%</code></td>
      <td><code>{b09a["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}%</code></td>
      <td><strong><code>{b09a["mean_shifted_bg_latent_mpc_top1_pct"]["lerobot_gramreg_v09"]:.1f}%</code></strong> (<code>17.7x</code> LeWM)</td>
    </tr>
    <tr>
      <td>Shifted-BG Latent-MPC Action <i>R<sup>2</sup></i></td>
      <td><code>{b09a["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_sigreg"]:+.3f} &plusmn; {b09a["std_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_sigreg"]:.3f}</code></td>
      <td><code>{b09a["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_a2jepa"]:+.3f} &plusmn; {b09a["std_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_a2jepa"]:.3f}</code></td>
      <td><code>{b09a["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_spotlight_sigreg_ablation"]:+.3f} &plusmn; {b09a["std_shifted_bg_latent_mpc_action_r2"]["dinov2_spotlight_sigreg_ablation"]:.3f}</code></td>
      <td><strong><code>{b09a["mean_shifted_bg_latent_mpc_action_r2"]["lerobot_gramreg_v09"]:+.3f} &plusmn; {b09a["std_shifted_bg_latent_mpc_action_r2"]["lerobot_gramreg_v09"]:.3f}</code></strong></td>
    </tr>
    <tr>
      <td>Paired-Frame Background Nuisance (%)</td>
      <td><code>{b09a["mean_paired_background_nuisance_pct"]["dinov2_avgpool_sigreg"]:.1f}%</code></td>
      <td><code>{b09a["mean_paired_background_nuisance_pct"]["dinov2_avgpool_a2jepa"]:.1f}%</code></td>
      <td><code>{b09a["mean_paired_background_nuisance_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}%</code></td>
      <td><strong><code>{b09a["mean_paired_background_nuisance_pct"]["lerobot_gramreg_v09"]:.1f}%</code></strong> (<code>12.2x</code> below ablation)</td>
    </tr>
    <tr>
      <td>Auto-Inferred Controllable Ranks</td>
      <td>n/a (24D)</td>
      <td>n/a (24D)</td>
      <td>n/a (24D)</td>
      <td><strong><code>{b09a["v09_auto_inferred_ranks_per_seed"]}</code></strong></td>
    </tr>
    <tr>
      <td rowspan="4"><strong><code>lerobot/aloha_sim_insertion_human_image</code></strong><br/>(14-DoF bimanual ViperX 300s,<br/>10 train / 4 held-out eps)</td>
      <td>14-DoF Latent-MPC Top-1 (%)</td>
      <td><code>{b09b["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_avgpool_sigreg"]:.1f}%</code></td>
      <td><code>{b09b["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_avgpool_a2jepa"]:.1f}%</code></td>
      <td><code>{b09b["mean_shifted_bg_latent_mpc_top1_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}%</code></td>
      <td><strong><code>{b09b["mean_shifted_bg_latent_mpc_top1_pct"]["lerobot_gramreg_v09"]:.1f}%</code></strong> (<code>3.74x</code> LeWM)</td>
    </tr>
    <tr>
      <td>14-DoF Latent-MPC Action <i>R<sup>2</sup></i></td>
      <td><code>{b09b["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_sigreg"]:+.3f} &plusmn; {b09b["std_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_sigreg"]:.3f}</code></td>
      <td><code>{b09b["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_a2jepa"]:+.3f} &plusmn; {b09b["std_shifted_bg_latent_mpc_action_r2"]["dinov2_avgpool_a2jepa"]:.3f}</code></td>
      <td><code>{b09b["mean_shifted_bg_latent_mpc_action_r2"]["dinov2_spotlight_sigreg_ablation"]:+.3f} &plusmn; {b09b["std_shifted_bg_latent_mpc_action_r2"]["dinov2_spotlight_sigreg_ablation"]:.3f}</code></td>
      <td><strong><code>{b09b["mean_shifted_bg_latent_mpc_action_r2"]["lerobot_gramreg_v09"]:+.3f} &plusmn; {b09b["std_shifted_bg_latent_mpc_action_r2"]["lerobot_gramreg_v09"]:.3f}</code></strong></td>
    </tr>
    <tr>
      <td>Paired-Frame Background Nuisance (%)</td>
      <td><code>{b09b["mean_paired_background_nuisance_pct"]["dinov2_avgpool_sigreg"]:.1f}%</code></td>
      <td><code>{b09b["mean_paired_background_nuisance_pct"]["dinov2_avgpool_a2jepa"]:.1f}%</code></td>
      <td><code>{b09b["mean_paired_background_nuisance_pct"]["dinov2_spotlight_sigreg_ablation"]:.1f}%</code></td>
      <td><strong><code>{b09b["mean_paired_background_nuisance_pct"]["lerobot_gramreg_v09"]:.1f}%</code></strong> (lowest overall)</td>
    </tr>
    <tr>
      <td>Auto-Inferred Controllable Ranks</td>
      <td>n/a (24D)</td>
      <td>n/a (24D)</td>
      <td>n/a (24D)</td>
      <td><strong><code>{b09b["v09_auto_inferred_ranks_per_seed"]}</code></strong></td>
    </tr>
  </tbody>
</table>

<div class="fig">
  <img src="{img_c12}" alt="v0.9.0 LeRobot real dataset benchmarks" />
  <div class="fig-cap"><strong>Figure 5 (<code>v0.9.0</code>, <i>n = 5</i> seeds, official Hugging Face <code>LeRobot</code> Parquet shards):</strong> 4-way ablation decoupling <code>DINOv2</code> spotlight pooling from <code>GramReg</code> covariance shaping across <code>lerobot/pusht_image</code> and 14-DoF bimanual <code>ALOHA</code> peg insertion.</div>
</div>

<h2>6. Kalman minimal-realization duality and closed-loop LeRobot execution (v1.0.0 &amp; v1.0.1)</h2>
<p>
Our <code>v0.9.0</code> ablation revealed a fundamental control-theoretic boundary: prior to gripper contact, resting tabletop objects (such as a peg and socket on a table) have zero immediate linear motor derivative (<i>B<sub>z</sub> = 0</i>), causing pure Controllability-Gramian masking to quench passive task targets. Drawing on Kalman's (1960) minimal-realization duality, <code>KalmanMinimalGramReg</code> and <code>infer_kalman_task_subspace</code> augment <i>U<sub>ctrl</sub></i> with orthogonal directions in <i>U<sub>ctrl</sub><sup>&perp;</sup></i> whose canonical squared correlation with residualized policy/contact innovations (including optional stage-signed auxiliary targets <code>obs_targets = a_t * (2 * stage - 1)</code> in multi-stage tasks such as Benchmark A, paired fairly against stage-conditioned <code>obs_h</code> baselines) exceeds the Wachter/Marchenko-Pastur extreme-value null edge:
</p>
<div class="eq">
  <i>&tau;<sub>O, MP</sub> = c<sub>TW</sub> &middot; N<sub>eff</sub><sup>-1</sup> (&radic;d<sub>rem</sub> + &radic;p<sub>eff</sub>)<sup>2</sup></i>, &nbsp;&nbsp; <i>U<sub>task</sub> = span(U<sub>ctrl</sub> &cup; U<sub>obs</sub>)</i>, &nbsp;&nbsp; <i>ker<sub>quench</sub> = ker W<sub>H</sub> &cap; ker O<sub>H</sub></i>.
</div>

<table>
  <thead>
    <tr>
      <th><code>v1.0.1</code> Benchmark (<i>n = 5</i> seeds)</th>
      <th>Metric</th>
      <th><code>LeWM</code> (<code>SIGReg</code>)</th>
      <th><code>SIGReg + IDM</code> (Ablation)</th>
      <th><code>v0.9.0</code> Pure <i>W<sub>H</sub></i></th>
      <th><strong><code>v1.0.1</code> Kalman <i>W<sub>H</sub> + O<sub>H</sub></i></strong></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="4"><strong>A. <code>16D</code> <i>O(16)</i> 2-Stage Pre-Contact Pick &amp; Insert</strong><br/>(2D arm + 4D resting Peg &amp; Socket, <i>B<sub>obj</sub> = 0</i>, <i>K = 26</i> few-shot)</td>
      <td>Shifted-BG 2-Stage Reach (%)</td>
      <td><code>{b10a["mean_2stage_pick_insert_success_pct"]["lewm_sigreg"]:.1f}% &plusmn; {b10a["std_2stage_pick_insert_success_pct"]["lewm_sigreg"]:.1f}%</code></td>
      <td><code>{b10a["mean_2stage_pick_insert_success_pct"]["isotropic_sigreg_idm"]:.1f}% &plusmn; {b10a["std_2stage_pick_insert_success_pct"]["isotropic_sigreg_idm"]:.1f}%</code></td>
      <td><code>{b10a["mean_2stage_pick_insert_success_pct"]["v09_pure_controllability"]:.1f}% &plusmn; {b10a["std_2stage_pick_insert_success_pct"]["v09_pure_controllability"]:.1f}%</code></td>
      <td><strong><code>{b10a["mean_2stage_pick_insert_success_pct"]["v10_kalman_minimal_realization"]:.1f}% &plusmn; {b10a["std_2stage_pick_insert_success_pct"]["v10_kalman_minimal_realization"]:.1f}%</code></strong></td>
    </tr>
    <tr>
      <td>Resting Peg + Socket 4D Probe <i>R<sup>2</sup></i></td>
      <td><code>{b10a["mean_resting_peg_socket_r2"]["lewm_sigreg"]:+.3f}</code></td>
      <td><code>{b10a["mean_resting_peg_socket_r2"]["isotropic_sigreg_idm"]:+.3f}</code></td>
      <td><code>{b10a["mean_resting_peg_socket_r2"]["v09_pure_controllability"]:+.3f}</code></td>
      <td><strong><code>{b10a["mean_resting_peg_socket_r2"]["v10_kalman_minimal_realization"]:+.3f}</code></strong></td>
    </tr>
    <tr>
      <td>Paired-Frame Background Nuisance (%)</td>
      <td><code>{b10a["mean_paired_background_nuisance_pct"]["lewm_sigreg"]:.1f}%</code></td>
      <td><code>{b10a["mean_paired_background_nuisance_pct"]["isotropic_sigreg_idm"]:.1f}%</code></td>
      <td><code>{b10a["mean_paired_background_nuisance_pct"]["v09_pure_controllability"]:.1f}%</code></td>
      <td><strong><code>{b10a["mean_paired_background_nuisance_pct"]["v10_kalman_minimal_realization"]:.1f}%</code></strong></td>
    </tr>
    <tr>
      <td>Inferred Subspace Ranks (5 seeds)</td>
      <td>n/a (16D)</td>
      <td>n/a (16D)</td>
      <td><code>{b10a["v09_pure_ctrl_ranks"]}</code></td>
      <td><strong><code>ctrl={b10a["v10_kalman_ctrl_ranks"]}, obs={b10a["v10_kalman_obs_ranks"]} -> {b10a["v10_kalman_task_ranks"]}</code></strong></td>
    </tr>
    <tr>
      <td rowspan="4"><strong>B. Closed-Loop <code>DINOv2-S/14</code> Turnkey <code>LeRobot</code> <code>PushT</code></strong><br/>(22-step live <code>pymunk</code> CEM rollouts, shifted-room goal)</td>
      <td>Closed-Loop Shapely T-Goal IoU (%)</td>
      <td><code>{b10b["mean_closedloop_goal_iou_pct"]["lewm_avgpool_sigreg"]:.1f}% &plusmn; {b10b["std_closedloop_goal_iou_pct"]["lewm_avgpool_sigreg"]:.1f}%</code></td>
      <td><code>{b10b["mean_closedloop_goal_iou_pct"]["spotlight_sigreg_idm"]:.1f}% &plusmn; {b10b["std_closedloop_goal_iou_pct"]["spotlight_sigreg_idm"]:.1f}%</code></td>
      <td><code>{b10b["mean_closedloop_goal_iou_pct"]["v09_lerobot_pure_ctrl"]:.1f}% &plusmn; {b10b["std_closedloop_goal_iou_pct"]["v09_lerobot_pure_ctrl"]:.1f}%</code></td>
      <td><strong><code>{b10b["mean_closedloop_goal_iou_pct"]["v10_lerobot_kalman_minimal"]:.1f}% &plusmn; {b10b["std_closedloop_goal_iou_pct"]["v10_lerobot_kalman_minimal"]:.1f}%</code></strong></td>
    </tr>
    <tr>
      <td>Final T-Block Center Error (px)</td>
      <td><code>{b10b["mean_final_block_center_error_px"]["lewm_avgpool_sigreg"]:.2f} px</code></td>
      <td><code>{b10b["mean_final_block_center_error_px"]["spotlight_sigreg_idm"]:.2f} px</code></td>
      <td><code>{b10b["mean_final_block_center_error_px"]["v09_lerobot_pure_ctrl"]:.2f} px</code></td>
      <td><strong><code>{b10b["mean_final_block_center_error_px"]["v10_lerobot_kalman_minimal"]:.2f} px</code></strong></td>
    </tr>
    <tr>
      <td>Shifted-Room Resting T-Block Subspace <i>R<sup>2</sup></i></td>
      <td><code>{b10b["mean_subspace_resting_block_r2"]["lewm_avgpool_sigreg"]:+.3f}</code></td>
      <td><code>{b10b["mean_subspace_resting_block_r2"]["spotlight_sigreg_idm"]:+.3f}</code></td>
      <td><code>{b10b["mean_subspace_resting_block_r2"]["v09_lerobot_pure_ctrl"]:+.3f}</code></td>
      <td><strong><code>{b10b["mean_subspace_resting_block_r2"]["v10_lerobot_kalman_minimal"]:+.3f}</code></strong> (up to <code>{max(b10b["v10_per_seed_subspace_resting_block_r2"]):+.3f}</code>)</td>
    </tr>
    <tr>
      <td>Paired-Frame Shifted-Room BG Nuisance (%)</td>
      <td><code>{b10b["mean_paired_background_nuisance_pct"]["lewm_avgpool_sigreg"]:.1f}%</code></td>
      <td><code>{b10b["mean_paired_background_nuisance_pct"]["spotlight_sigreg_idm"]:.1f}%</code></td>
      <td><code>{b10b["mean_paired_background_nuisance_pct"]["v09_lerobot_pure_ctrl"]:.1f}%</code></td>
      <td><strong><code>{b10b["mean_paired_background_nuisance_pct"]["v10_lerobot_kalman_minimal"]:.1f}%</code></strong></td>
    </tr>
  </tbody>
</table>

<p>
Comparing <code>use_kalman_minimum_realization=False</code> (<code>v0.9.0</code> pure <i>W<sub>H</sub></i>) against <code>True</code> (<code>v1.0.1</code> Kalman <i>W<sub>H</sub> + O<sub>H</sub></i>) exposes the exact covariance budget between motor actuation and passive-object perception. When downstream control must locate resting pre-contact targets (<i>B<sub>obj</sub> = 0</i>, Benchmark A), pure <i>W<sub>H</sub></i> collapses to <code>0.4%</code> (<code>R2 = -0.006</code>), whereas <code>KalmanMinimalGramReg</code> recovers exact <code>2 + 4 = 6</code> task rank across all 5 seeds and reaches <code>76.0% &plusmn; 22.6%</code> (<code>R2 = +0.972</code>, <code>1.2%</code> nuisance vs <code>91.8%</code> <code>SIGReg + IDM</code>). Conversely, on collinear 1-step goal-image CEM (<code>horizon = 1</code> in Benchmark B, where matching the actuated <code>2D</code> pusher suffices), reserving 100% of the covariance budget for <i>U<sub>ctrl</sub></i> yields <code>+4.9 pp</code> higher 1-step pusher CEM IoU (<code>46.1%</code> vs <code>41.2%</code>) at the cost of zero resting-block pose retention inside the active subspace (<code>R2 = -0.030</code> vs <code>+0.258</code>, up to <code>+0.687</code> on <code>v1.0.1</code>), while both <code>GramReg</code> modes beat <code>Spotlight + SIGReg + IDM</code> (<code>31.3%</code> IoU, <code>42.8%</code> nuisance) and <code>LeWM</code> (<code>20.5%</code> IoU, <code>99.4%</code> nuisance) across all 5 seeds.
</p>

<p>
<strong>Numerical and distributed-training hardening (<code>v1.0.1</code>):</strong> When the action-horizon product is smaller than ambient dimension (<i>m &middot; H &lt; D</i>), rank-revealing factorizations of <i>W<sub>H</sub></i> span at most <i>m &middot; H</i> columns; <code>v1.0.1</code> computes the full <i>(D - d<sub>ctrl</sub>)</i> orthogonal complement via complete SVD of <i>U<sub>ctrl</sub></i> alongside continuous Lyapunov dead-zone whitening, single-pass CPU-guarded <code>float64</code> symmetric eigendecomposition, and DistributedDataParallel-safe conditional registration of <code>obs_action_head</code> with backward-compatible <code>v0.9.0</code> checkpoint buffer loading. Interactive browser and notebook reproductions are provided via the live Hugging Face Space and pre-rendered Google Colab quickstart linked in the header.
</p>

<div class="fig">
  <img src="{img_c13}" alt="v1.0.1 Kalman Minimal-Realization and Closed-Loop PushT benchmarks" />
  <div class="fig-cap"><strong>Figure 6 (<code>v1.0.1</code>, <i>n = 5</i> seeds):</strong> (A) <code>16D</code> <i>O(16)</i>-mixed 2-stage pre-contact Pick-and-Insert where pure <i>W<sub>H</sub></i> collapses to <code>rank = 2</code> and <code>KalmanMinimalGramReg</code> recovers exact <code>2 + 4 = 6</code> task rank; (B) live 22-step closed-loop <code>DINOv2-S/14</code> <code>PushT</code> physics rollouts driving turnkey <code>LeRobotGramRegWorldModel</code>; (C) paired-frame background nuisance variance share.</div>
</div>

<h2>7. Contact-transitive controllability and 9-way random-play evaluation (v1.1.0)</h2>
<p>
While <code>KalmanMinimalGramReg</code> resolves pre-contact passive-object perception whenever demonstrations carry policy observability (<i>O<sub>H</sub> &gt; &tau;<sub>o</sub></i>), two deeper identifiability walls arise during <strong>100% reward-free undirected random play</strong> (<i>a<sub>t</sub> &sim; Uniform</i>, zero goal policy): (1) passive tabletop manipulands bumped on only 5-17% of transitions exhibit vanishing global linear motor derivatives and zero pre-contact policy correlation (<i>O<sub>H</sub> = 0</i>), causing pure IDM and controllable-factorization methods (<code>SMWM</code> <code>arXiv:2606.20104</code>; <code>CF-JEPA</code> <code>arXiv:2610.00727</code>; and <code>v1.0.1</code>) to discard them while variance-floor and slowness methods (<code>LeWM</code>; <code>SADL</code> <code>arXiv:2611.21596</code>; <code>Slow SVReg</code> <code>arXiv:2611.35007</code>; <code>LpWM</code> <code>arXiv:2608.22764</code>) fill bottleneck capacity with higher-variance slow wallpaper; and (2) nonlinear holonomic ego-shadows <i>sh<sub>t</sub> = &psi;(s<sub>ego,t</sub>)</i> (overhead-lamp cast shadows or wrist-camera background shifts) respond on 100% of motor steps yet reverse sign when room illumination changes.
</p>
<p>
<code>infer_contact_transitive_subspace</code> and <code>ContactTransitiveGramReg</code> (<code>CTC-JEPA</code>, Theorem 13) unmix memoryless holonomic shadows from true multi-step Hankel ego-states using <i>O(d<sub>ego</sub>)</i>-equivariant radial-quadratic regressions, partition transitions via 3-pass IRLS trimmed Mahalanobis free-space masking, extract contact-transitive passive objects exceeding the Fisher-Wachter extreme-value ratio <i>F<sub>CTC</sub> = M<sub>F</sub> Cov<sub>E</sub>(&Delta;q<sub>&perp;</sub>) M<sub>F</sub> &gt; &tau;<sub>F</sub></i> alongside canonical actuator-impulse alignment (rejecting action-independent bursty Noisy-TV cuts), and align bottleneck projectors via precision-dual oblique normal-equation preconditioning <i>|| n<sup>-1</sup> &Sigma;<sub>h</sub><sup>-1</sup> H<sup>T</sup> (Z - Z<sub>target</sub>) ||<sub>F</sub><sup>2</sup></i>. Table 4 and Figure 7 compare all 9 contemporary JEPA families head-to-head across 5 seeds.
</p>

<table>
  <thead>
    <tr>
      <th>Method (<i>n = 5</i> seeds: <code>11..71</code>)</th>
      <th>Bench A: 2-Obj Reach (%)<br/>(16D&rarr;8D, Flipped Lamp)</th>
      <th>Bench A: Passive<br/>2-Obj Probe <i>R<sup>2</sup></i></th>
      <th>Bench A: Cast-Shadow<br/>Leak <i>R<sup>2</sup></i> (&darr;)</th>
      <th>Bench A: Shifted-Room<br/>Nuisance (%) (&darr;)</th>
      <th>Bench B: <code>DINOv2</code><br/><code>PushT</code> IoU (%)</th>
      <th>Bench B: Resting<br/>T-Block <i>R<sup>2</sup></i></th>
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
      <td><code>v1.0.1</code> Kalman (<i>W<sub>H</sub> + O<sub>H</sub></i> self-ablation)</td>
      <td><code>{b11a["mean_2obj_shifted_room_success_pct"]["v101_kalman_minimal"]:.1f}% &plusmn; {b11a["std_2obj_shifted_room_success_pct"]["v101_kalman_minimal"]:.1f}%</code></td>
      <td><code>{b11a["mean_passive_objects_r2"]["v101_kalman_minimal"]:.3f}</code></td>
      <td><code>{b11a["mean_nonlinear_shadow_leak_r2"]["v101_kalman_minimal"]:.3f}</code></td>
      <td><code>{b11a["mean_shifted_room_and_lamp_nuisance_pct"]["v101_kalman_minimal"]:.1f}%</code></td>
      <td><code>{b11b["mean_closedloop_goal_iou_pct"]["v101_kalman_minimal"]:.1f}% &plusmn; {b11b["std_closedloop_goal_iou_pct"]["v101_kalman_minimal"]:.1f}%</code></td>
      <td><code>{b11b["mean_subspace_resting_block_r2"]["v101_kalman_minimal"]:.3f}</code></td>
    </tr>
    <tr>
      <td><strong><code>v1.1.0</code> <code>CTC-JEPA</code> (Ours, Theorem 13)</strong></td>
      <td><strong><code>{b11a["mean_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}% &plusmn; {b11a["std_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}%</code></strong></td>
      <td><strong><code>{b11a["mean_passive_objects_r2"]["v110_contact_transitive"]:.3f}</code></strong></td>
      <td><strong><code>{b11a["mean_nonlinear_shadow_leak_r2"]["v110_contact_transitive"]:.3f}</code></strong></td>
      <td><strong><code>{b11a["mean_shifted_room_and_lamp_nuisance_pct"]["v110_contact_transitive"]:.1f}%</code></strong></td>
      <td><strong><code>{b11b["mean_closedloop_goal_iou_pct"]["v110_contact_transitive"]:.1f}% &plusmn; {b11b["std_closedloop_goal_iou_pct"]["v110_contact_transitive"]:.1f}%</code></strong></td>
      <td><strong><code>{b11b["mean_subspace_resting_block_r2"]["v110_contact_transitive"]:.3f}</code></strong></td>
    </tr>
  </tbody>
</table>

<p>
In Benchmark A, <code>CTC-JEPA</code> recovers exact world rank <code>ctrl = [2, 2, 2, 2, 2]</code> + <code>ctc = [4, 4, 4, 4, 4]</code> = <code>[6, 6, 6, 6, 6]</code> and prunes exact <code>holonomic_pruned = [2, 2, 2, 2, 2]</code> shadow dimensions across all 5 seeds, lifting flipped-lamp actuated-arm probe <i>R<sup>2</sup></i> to <code>{b11a["mean_actuated_arm_r2"]["v110_contact_transitive"]:.3f}</code> (vs <code>0.000-0.201</code> across all 8 baselines). In Benchmark B (off-axis random-play <code>DINOv2-S/14</code> <code>PushT</code>, <code>{b11b["mean_random_play_contact_pct"]:.1f}%</code> random contacts), <code>CTC-JEPA</code> ranks first among all 9 methods in Shapely T-goal IoU (<code>{b11b["mean_closedloop_goal_iou_pct"]["v110_contact_transitive"]:.1f}% &plusmn; {b11b["std_closedloop_goal_iou_pct"]["v110_contact_transitive"]:.1f}%</code>), shifted-room resting T-block subspace <i>R<sup>2</sup></i> (<code>{b11b["mean_subspace_resting_block_r2"]["v110_contact_transitive"]:.3f}</code>, <code>7.2x</code> <code>v1.0.1</code> <code>{b11b["mean_subspace_resting_block_r2"]["v101_kalman_minimal"]:.3f}</code>), and lowest shifted-room + flipped-lamp nuisance (<code>{b11b["mean_shifted_room_and_lamp_nuisance_pct"]["v110_contact_transitive"]:.1f}%</code> vs <code>72.1%-99.4%</code>), while final T-block center-of-mass error across all 9 off-axis methods remains in a narrow <code>21.72-25.60 px</code> band (<code>{b11b["mean_final_block_center_error_px"]["v110_contact_transitive"]:.2f} px</code> on <code>CTC-JEPA</code>) because a memoryless quadratic stage probe without multi-step contact trajectory optimization only partially corrects lateral push angles.
</p>

<div class="fig">
  <img src="{img_c14}" alt="v1.1.0 9-Way Contact-Transitive Random-Play and Cast-Shadow Immunity benchmarks" />
  <div class="fig-cap"><strong>Figure 7 (<code>v1.1.0</code>, <i>n = 5</i> seeds, 9-method head-to-head):</strong> (A) <code>16D&rarr;8D</code> <i>O(16)</i> reward-free random-play 2-object sequential reach (~5% contact, flipped overhead lamp); (B) shifted-room clutter and nonlinear cast-shadow contamination; (C) pretrained <code>DINOv2-S/14</code> off-axis random-play closed-loop <code>PushT</code> (~{b11b["mean_random_play_contact_pct"]:.1f}% random contacts).</div>
</div>

<h2>8. Limitations and residual scope</h2>
<ol>
  <li><strong>Small-sample high-DoF covariance variance on 10-episode <code>ALOHA</code>:</strong> On <code>lerobot/aloha_sim_insertion_human_image</code> (only 10 human training demonstrations across 14 bimanual joints, where both peg and socket are held in-gripper for ~85% of frames), empirical <code>24x24</code> covariance estimation noise leaves <code>v0.9.0</code> <code>2.6 pp</code> behind the unquenched <code>Spotlight + SIGReg + IDM</code> ablation on 1-step Top-1 retrieval (<code>22.8%</code> vs <code>25.4%</code>) while achieving lower background nuisance (<code>7.6%</code> vs <code>9.4%</code>, and <code>2.0%</code> vs <code>24.3%</code> on 160-episode <code>lerobot/pusht_image</code>).</li>
  <li><strong>3D bimanual closed-loop simulation &amp; physical hardware validation:</strong> While <code>v1.1.0</code> executes live multi-step closed-loop physics rollouts on 3D MuJoCo <code>dm_control</code> and 2D <code>pymunk</code> <code>PushT</code>, our 14-DoF bimanual <code>ALOHA</code> evaluation uses offline held-out human Parquet trajectories composited over dynamic video backgrounds rather than live <code>gym-aloha</code> or physical ViperX hardware execution.</li>
  <li><strong>Minimum random-play collision sample floor &amp; formal vs. non-convex SGD boundary:</strong> Contact-transitive discovery requires a minimum of ~10-15 physical object collisions inside the rolling transition window (<i>N &ge; 256</i> at ~5% contact rate) to clear the finite-sample Fisher-Wachter noise edge, and our 13 Lean 4.36.0 theorems verify exact algebraic and spectral properties rather than global convergence of non-convex neural network training under AdamW.</li>
</ol>

<h2>References</h2>
<ul style="font-size: 8.1pt; line-height: 1.36;">
  <li>Arbel, M., Terver, B., &amp; Ponce, J. (2026). PEIRA: Learning Predictive Encoders through Inter-View Regressor Alignment. <i>NeurIPS 2026</i> (arXiv:2605.17671).</li>
  <li>Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., &amp; Ballas, N. (2023). Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA). <i>CVPR 2023</i> (arXiv:2301.08243).</li>
  <li>Balestriero, R., &amp; LeCun, Y. (2025). LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics. Preprint, arXiv:2511.08544.</li>
  <li>Boissiere, M. (2026). Balanced-GramReg: Reconciling Collapse Prevention and Unstable Continuous Control in Joint-Embedding Predictive Architectures. Zenodo Preprint, DOI: <code>10.5281/zenodo.25316851</code>.</li>
  <li>Burda, Y., Edwards, H., Storkey, A., &amp; Klimov, O. (2019). Exploration by Random Network Distillation (RND). <i>ICLR 2019</i> (arXiv:1810.12894).</li>
  <li>Byrd, M., Wright, R., &amp; Ha, S. (2026). CF-JEPA: Improving Robustness of JEPA World Models via Controllability Factorization. Preprint, arXiv:2610.00727.</li>
  <li>Cadene, R., Alibert, S., Soare, A., Gallouedec, Q., Zouitine, A., Palma, S., Kooijmans, P., Aractingi, M., Shukor, M., et al., &amp; Wolf, T. (2024-2026). LeRobot: State-of-the-art Machine Learning for Real-World Robotics in PyTorch. Hugging Face Open-Source Repository, <code>github.com/huggingface/lerobot</code>.</li>
  <li>Chen, T. (2026). Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical Impossibility Result for Predictive Representation Learning. Preprint (December 2026), arXiv:2612.26987.</li>
  <li>Chi, C., Xu, Z., Feng, S., Cousineau, E., Du, Y., Burchfiel, B., Tedrake, R., &amp; Song, S. (2023). Diffusion Policy: Visuomotor Policy Learning via Action Diffusion (Push-T). <i>RSS 2023</i> (arXiv:2303.04137).</li>
  <li>Das, R., &amp; Chaudhari, P. (2026). LeJEPA Features Are Not Isotropic, and Should Not Be (PolarReg). Preprint, arXiv:2611.31216.</li>
  <li>Fu, M., Siebert, T., Halicki, E., &amp; Balestriero, R. (2026). LeWAM: End-to-End World and Action Modeling with JEPAs. Preprint, arXiv:2610.12818.</li>
  <li>He, Y.-P., Wang, P.-Q., Li, F., et al., &amp; Chen, Y.-P. (2026). QCG: Calibrated Directed Geometry for Planning with Visual World Models. Preprint, arXiv:2612.09709.</li>
  <li>Ivashkov, P., Balestriero, R., &amp; Scholkopf, B. (2026). Sensorimotor World Models: Perception for Action via Inverse Dynamics (SMWM). Preprint, arXiv:2606.20104.</li>
  <li>Jin, Z., Li, S., Qin, Y., Cao, D., &amp; Zhao, Y. (2026). Preplay: Global Reachability Graph Planning in Latent World Models. Preprint, arXiv:2612.21260.</li>
  <li>Jin, Z., Zhang, Y., Liu, Y., et al., &amp; Pavone, M. (2026). DeepJEPA: Scaling World Models from Within. Preprint, arXiv:2610.00368.</li>
  <li>Kalman, R. E. (1960). On the General Theory of Control Systems. <i>Proceedings of the 1st IFAC World Congress</i>, 1, 481-492.</li>
  <li>Karmann, M., Li, S., Interno, C., Andreis, B., Klindt, D. A., Balestriero, R., Gu, J., Torr, P. H. S., et al. (2026). MotionJEPA: Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space (DISReg). <i>ICLR 2027</i> (arXiv:2609.23881).</li>
  <li>Klindt, D., LeCun, Y., &amp; Balestriero, R. (2026). When Does LeJEPA Learn a World Model? (<i>NeurIPS 2026</i>, arXiv:2605.26379); and Patel, N., &amp; Balestriero, R. (2025). Task Priors: Enhancing Model Evaluation by Considering the Entire Space of Downstream Tasks (arXiv:2507.09871; OpenReview:NhYAjAAdQT).</li>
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
  <li>Sobal, V., LeCun, Y., Ballas, N., et al. (2025). PLDM: Planning with Latent Dynamics Models (arXiv:2502.14819); and Terver, B., Yang, T.-Y., Ponce, J., Bardes, A., &amp; LeCun, Y. (2025). What Drives Success in Physical Planning with Joint-Embedding Predictive World Models? (jepa-wms, arXiv:2512.24497).</li>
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
  <li>Zhao, T. Z., Kumar, V., Levine, S., &amp; Finn, C. (2023). Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ALOHA). <i>RSS 2023</i> (arXiv:2304.13705).</li>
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
        html_path = Path(td) / "paper2_v1.html"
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
