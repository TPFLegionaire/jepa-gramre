"""Deterministic Paper #2 (`jepa-gramreg v1.9.0`) Academic Preprint PDF Compiler.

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
    v15_s2r = _load_json("v15_sim2real_so101_results.json")
    v15_mt3 = _load_json("v15_multitask_3cam_sim2wild_results.json")
    v16 = _load_json("v16_live_flow_prag_and_surgery_results.json")
    v17 = _load_json("v17_ogbench_and_libero_results.json")
    v18 = _load_json("v18_unified_ogbench_and_libero_results.json")
    v19 = _load_json("v19_complete_column_sweep_results.json")
    v19_so = _load_json("v19_real_so101_complete_sweep_results.json")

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
    img_c20 = _b64_png("card20_v15_sim2real_so101.png")
    img_c21 = _b64_png("card21_v15_multitask_3cam_sim2wild.png")
    img_c22 = _b64_png("card22_v16_live_flow_prag_and_surgery.png")
    img_c23 = _b64_png("card23_v17_ogbench_and_libero.png")
    img_c24 = _b64_png("card24_v18_unified_ogbench_and_libero.png")
    img_c25 = _b64_png("card25_v19_complete_column_sweep.png")
    img_c25b = _b64_png("card25b_v19_real_so101_complete_sweep.png")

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

    methods_15_s2r = [
        ("act_official", "Official <code>LeRobot</code> <code>ACTPolicy</code> (3-Task Sim)"),
        ("diffusion_official", "Official <code>LeRobot</code> <code>DiffusionPolicy</code> (3-Task Sim)"),
        ("sadl_jepa", "<code>SADL-JEPA</code> + Flow Head (3-Task Sim, <code>arXiv:2611.21596</code>)"),
        ("jepa_gramreg_v04_single", "<code>JEPAGramRegPolicy v0.4.0</code> (1-Task Sim)"),
        ("jepa_gramreg_v05_sim2wild", "<strong><code>JEPAGramRegPolicy v0.5.0</code> (3-Task <code>Sim2Wild</code>, Thm 17)</strong>"),
    ]
    s2r_reg = v15_s2r["regimes"]
    s2r15_rows_html = []
    for mk, mlabel in methods_15_s2r:
        is_ours = mk == "jepa_gramreg_v05_sim2wild"
        b_o = "<strong>" if is_ours else ""
        b_c = "</strong>" if is_ours else ""
        cl_p = s2r_reg["clean_real_so101_zeroshot"]["precision_sub_18deg_pct"][mk]
        cl_m = s2r_reg["clean_real_so101_zeroshot"]["joint_mae_deg"][mk]
        sh_p = s2r_reg["real_wild_lighting_glare_shift"]["precision_sub_18deg_pct"][mk]
        sh_m = s2r_reg["real_wild_lighting_glare_shift"]["joint_mae_deg"][mk]
        up_p = s2r_reg["real_up_webcam_blackout"]["precision_sub_18deg_pct"][mk]
        up_m = s2r_reg["real_up_webcam_blackout"]["joint_mae_deg"][mk]
        sd_p = s2r_reg["real_side_webcam_blackout"]["precision_sub_18deg_pct"][mk]
        du_p = s2r_reg["real_dual_webcam_blackout"]["precision_sub_18deg_pct"][mk]
        nu_b = v15_s2r["real_blackout_latent_nuisance_pct"][mk]
        s2r15_rows_html.append(
            f"<tr><td>{mlabel}</td>"
            f"<td>{b_o}<code>{cl_p['mean']:.2f}% &plusmn; {cl_p['std']:.2f}%</code> (<code>{cl_m['mean']:.2f}d</code>){b_c}</td>"
            f"<td>{b_o}<code>{sh_p['mean']:.2f}% &plusmn; {sh_p['std']:.2f}%</code> (<code>{sh_m['mean']:.2f}d</code>){b_c}</td>"
            f"<td>{b_o}<code>{up_p['mean']:.2f}% &plusmn; {up_p['std']:.2f}%</code> (<code>{up_m['mean']:.2f}d</code>){b_c}</td>"
            f"<td>{b_o}<code>{sd_p['mean']:.2f}% &plusmn; {sd_p['std']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{du_p['mean']:.2f}% &plusmn; {du_p['std']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{nu_b['mean']:.2f}% &plusmn; {nu_b['std']:.2f}%</code>{b_c}</td></tr>"
        )
    s2r15_table_html = "\n".join(s2r15_rows_html)

    methods_15_mt3 = [
        ("act_cotrained", "Official <code>ACTPolicy</code> (Co-Trained, <code>1x</code>)"),
        ("diffusion_cotrained", "Official <code>DiffusionPolicy</code> (Co-Trained, <code>1x</code>)"),
        ("sadl_cotrained", "<code>SADL-JEPA</code> + Flow Head (Co-Trained, <code>1x</code>)"),
        ("jepa_gramreg_v04_singletask_3x", "<code>JEPAGramRegPolicy v0.4.0</code> (3 Separate Models, <code>3x</code>)"),
        ("jepa_gramreg_v05_cotrained", "<strong><code>JEPAGramRegPolicy v0.5.0</code> (Co-Trained <code>Sim2Wild</code>, <code>1x</code>)</strong>"),
    ]
    mt3_reg = v15_mt3["regimes"]
    mt3_rows_html = []
    for mk, mlabel in methods_15_mt3:
        is_ours = mk == "jepa_gramreg_v05_cotrained"
        b_o = "<strong>" if is_ours else ""
        b_c = "</strong>" if is_ours else ""
        cl_t = mt3_reg["clean_white_digital_twin"]["per_task_dock_success_pct"][mk]
        cl_c = mt3_reg["clean_white_digital_twin"]["uncut_3task_chain_success_pct"][mk]
        sw_t = mt3_reg["table_and_backdrop_color_swap"]["per_task_dock_success_pct"][mk]
        sw_c = mt3_reg["table_and_backdrop_color_swap"]["uncut_3task_chain_success_pct"][mk]
        fw_t = mt3_reg["full_sim_to_wild"]["per_task_dock_success_pct"][mk]
        fw_c = mt3_reg["full_sim_to_wild"]["uncut_3task_chain_success_pct"][mk]
        fw_e = mt3_reg["full_sim_to_wild"]["terminal_3d_error_cm"][mk]
        hb_t = mt3_reg["head_cam_blackout_sim2wild"]["per_task_dock_success_pct"][mk]
        mt3_rows_html.append(
            f"<tr><td>{mlabel}</td>"
            f"<td>{b_o}<code>{cl_t['mean']:.2f}%</code> / <code>{cl_c['mean']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{sw_t['mean']:.2f}%</code> / <code>{sw_c['mean']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{fw_t['mean']:.2f}% &plusmn; {fw_t['std']:.2f}%</code> / <code>{fw_c['mean']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{hb_t['mean']:.2f}% &plusmn; {hb_t['std']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{fw_e['mean']:.2f} &plusmn; {fw_e['std']:.2f} cm</code>{b_c}</td></tr>"
        )
    mt3_table_html = "\n".join(mt3_rows_html)

    ba16 = v16["bench_a_summary"]
    bb16 = v16["bench_b_summary"]
    v16_a_rows_html = []
    for mk, mlabel in (
        ("ambient_flow_stopgrad", "Ambient 16D Flow (Stop-Grad)"),
        ("sigreg_live_flow_jasper", "<code>SIGReg</code> + Live Flow (<code>JASPER</code>-style, Karnatak et al. 2026)"),
        ("gramreg_v15_detached_flow", "<code>GramReg v1.5</code> (Detached Flow, Labelled Only)"),
        ("gramreg_v15_detached_plus_video", "<code>GramReg v1.5</code> + Unlabelled Video (Detached Flow)"),
        ("gramreg_v16_live_flow_only", "<code>GramReg v1.6</code> (Live-Target Flow + Unlabelled Video)"),
        ("gramreg_v16_full_live_prag", "<strong><code>GramReg v1.6</code> (Live Flow + Video + <code>ORAG+PRAG</code>, Thm 18)</strong>"),
    ):
        is_ours = mk in ("gramreg_v16_live_flow_only", "gramreg_v16_full_live_prag")
        b_o = "<strong>" if is_ours else ""
        b_c = "</strong>" if is_ours else ""
        rec = ba16[mk]
        v16_a_rows_html.append(
            f"<tr><td>{mlabel}</td>"
            f"<td>{b_o}<code>{rec['clean_sr_mean']:.2f}% &plusmn; {rec['clean_sr_std']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{rec['sim2wild_sr_mean']:.2f}% &plusmn; {rec['sim2wild_sr_std']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{rec['prag_action_r2_mean']:.3f} &plusmn; {rec['prag_action_r2_std']:.3f}</code>{b_c}</td>"
            f"<td>{b_o}<code>{rec['nuisance_pct_mean']:.2f}% &plusmn; {rec['nuisance_pct_std']:.2f}%</code>{b_c}</td></tr>"
        )
    v16_a_table_html = "\n".join(v16_a_rows_html)

    v16_b_rows_html = []
    for mk, mlabel in (
        ("greedy_subspace_mpc", "Greedy <code>U_world</code> Subspace MPC (No Graph)"),
        ("online_sgd_finetune_10step", "Online 10-Step Adam Predictor Finetuning"),
        ("ambient_voronoi_surgery", "Ambient 16D <code>SIGReg</code> Voronoi Edge Surgery"),
        ("static_hjepa_v12", "Static <code>H-JEPA v1.2</code> Voronoi Graph (No Surgery)"),
        ("gramreg_v16_tropical_surgery", "<strong><code>GramReg v1.6</code> Tropical Edge Surgery (Thm 18.3)</strong>"),
    ):
        is_ours = mk == "gramreg_v16_tropical_surgery"
        b_o = "<strong>" if is_ours else ""
        b_c = "</strong>" if is_ours else ""
        rec = bb16[mk]
        v16_b_rows_html.append(
            f"<tr><td>{mlabel}</td>"
            f"<td>{b_o}<code>{rec['slammed_door_sr_mean']:.2f}% &plusmn; {rec['slammed_door_sr_std']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{rec['false_positive_flash_pct_mean']:.2f}% &plusmn; {rec['false_positive_flash_pct_std']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{rec['adapt_latency_ms_mean']:.2f} &plusmn; {rec['adapt_latency_ms_std']:.2f} ms</code>{b_c}</td>"
            f"<td>{b_o}<code>{rec['mean_grad_steps_per_ep_mean']:.1f}</code>{b_c}</td></tr>"
        )
    v16_b_table_html = "\n".join(v16_b_rows_html)

    og17 = v17["suite_b1_ogbench"]
    lb17 = v17["suite_b2_libero_core"]
    og_cb = og17["visual-cube-single-v0"]["methods"]
    og_sc = og17["visual-scene-v0"]["methods"]
    v17_og_rows_html = []
    for mk, mlabel in (
        ("lewm_sigreg", "<code>LeWM</code> (<code>SIGReg</code> + 6-Step Flow)"),
        ("delta_jepa_orag", "<code>Delta-JEPA</code> (<code>ORAG</code> Only, 6-Step &times; 4-Branch)"),
        ("res_jepa_zero_priv", "<code>Res-JEPA</code> (<code>ORAG+PRAG</code>, Zero-Priv, 6-Step &times; 4-Branch)"),
        ("res_jepa_privileged_oracle", "<i><code>Res-JEPA</code> (<code>+3D Privileged Oracle</code>, Upper Bound)</i>"),
        ("gramreg_v17_zero_priv", "<strong><code>GramReg v1.7</code> (Zero-Priv, 1-Step <code>PRAG</code>-Reflow, Thm 19)</strong>"),
    ):
        is_ours = mk == "gramreg_v17_zero_priv"
        b_o = "<strong>" if is_ours else ""
        b_c = "</strong>" if is_ours else ""
        cb = og_cb[mk]
        sc = og_sc[mk]
        v17_og_rows_html.append(
            f"<tr><td>{mlabel}</td>"
            f"<td>{b_o}<code>{cb['clean_sr_pct']['mean']:.2f}% &plusmn; {cb['clean_sr_pct']['std']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{cb['sim2wild_shift_sr_pct']['mean']:.2f}%</code> / <code>{cb['pip_distractor_sr_pct']['mean']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{cb['object_linear_probe_r2_pct']['mean']:.2f}%</code> / <code>{cb['step_latency_ms']['median']:.2f}ms</code>{b_c}</td>"
            f"<td>{b_o}<code>{sc['clean_sr_pct']['mean']:.2f}%</code> / <code>{sc['sim2wild_shift_sr_pct']['mean']:.2f}%</code> / <code>{sc['pip_distractor_sr_pct']['mean']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{sc['object_linear_probe_r2_pct']['mean']:.2f}%</code> / <code>{sc['step_latency_ms']['median']:.2f}ms</code>{b_c}</td></tr>"
        )
    v17_og_table_html = "\n".join(v17_og_rows_html)

    v17_lb_rows_html = []
    for mk, mlabel in (
        ("sphere_jepa_sadl", "<code>Sphere-WM</code> (<code>Global-Pool + SADL</code> MLP)"),
        ("dino_wm_dualcam", "<code>DINO-WM</code> (Pretrained <code>DINOv2-S/14</code> Concat)"),
        ("sigreg_flow_8step", "<code>SIGReg + 8-Step Flow</code> (<code>SpatialSoftmax</code> Concat)"),
        ("gramreg_v17_lerobot_v07", "<strong><code>JEPAGramRegPolicy v0.7.0</code> (1-Step <code>PRAG</code>-Reflow, Thm 19)</strong>"),
    ):
        is_ours = mk == "gramreg_v17_lerobot_v07"
        b_o = "<strong>" if is_ours else ""
        b_c = "</strong>" if is_ours else ""
        pp = lb17["libero_multi_object_pickplace"]["methods"][mk]
        dr = lb17["libero_causal_door"]["methods"][mk]
        st = lb17["libero_2stage_stack"]["methods"][mk]
        bo_avg = (pp["blackout_40pct_sr_pct"]["mean"] + dr["blackout_40pct_sr_pct"]["mean"] + st["blackout_40pct_sr_pct"]["mean"]) / 3.0
        lat_avg = (pp["step_latency_ms"]["median"] + dr["step_latency_ms"]["median"] + st["step_latency_ms"]["median"]) / 3.0
        v17_lb_rows_html.append(
            f"<tr><td>{mlabel}</td>"
            f"<td>{b_o}<code>{pp['clean_sr_pct']['mean']:.2f}%</code> / <code>{pp['libero_plus_shift_sr_pct']['mean']:.2f}%</code> / <code>{pp['blackout_40pct_sr_pct']['mean']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{dr['clean_sr_pct']['mean']:.2f}%</code> / <code>{dr['libero_plus_shift_sr_pct']['mean']:.2f}%</code> / <code>{dr['blackout_40pct_sr_pct']['mean']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{st['clean_sr_pct']['mean']:.2f}%</code> / <code>{st['libero_plus_shift_sr_pct']['mean']:.2f}%</code> / <code>{st['blackout_40pct_sr_pct']['mean']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{bo_avg:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{lat_avg:.2f} ms</code>{b_c}</td></tr>"
        )
    v17_lb_table_html = "\n".join(v17_lb_rows_html)

    og18 = v18["suite_b1_ogbench"]
    lb18 = v18["suite_b2_libero_core"]
    og18_cb = og18["visual-cube-single-v0"]["methods"]
    og18_sc = og18["visual-scene-v0"]["methods"]
    v18_og_rows_html = []
    for mk, mlabel in (
        ("lewm_sigreg", "<code>LeWM</code> (<code>SIGReg</code> + 6-Step Flow)"),
        ("delta_jepa_orag", "<code>Delta-JEPA</code> (<code>ORAG</code> Only, 6-Step &times; 4-Branch)"),
        ("res_jepa_zero_priv", "<code>Res-JEPA</code> (<code>ORAG+PRAG</code>, Zero-Priv, 6-Step &times; 4-Branch)"),
        ("res_jepa_privileged_oracle", "<i><code>Res-JEPA</code> (<code>+3D Privileged Oracle</code>, Upper Bound)</i>"),
        ("gramreg_v17_terminal_reflow", "<code>GramReg v1.7</code> (Terminal-Goal 1-Step Reflow)"),
        ("gramreg_v18_subgoal_reflow", "<strong><code>GramReg v1.8</code> (Voronoi-Subgoal 1-Step Reflow, Thm 20)</strong>"),
    ):
        is_ours = mk == "gramreg_v18_subgoal_reflow"
        b_o = "<strong>" if is_ours else ""
        b_c = "</strong>" if is_ours else ""
        cb = og18_cb[mk]
        sc = og18_sc[mk]
        v18_og_rows_html.append(
            f"<tr><td>{mlabel}</td>"
            f"<td>{b_o}<code>{cb['clean_sr_pct']['mean']:.2f}%</code> / <code>{cb['sim2wild_shift_sr_pct']['mean']:.2f}%</code> / <code>{cb['pip_distractor_sr_pct']['mean']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{cb['object_linear_probe_r2_pct']['mean']:.2f}%</code> / <code>{cb['step_latency_ms']['median']:.2f}ms</code>{b_c}</td>"
            f"<td>{b_o}<code>{sc['clean_sr_pct']['mean']:.2f}% &plusmn; {sc['clean_sr_pct']['std']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{sc['sim2wild_shift_sr_pct']['mean']:.2f}%</code> / <code>{sc['pip_distractor_sr_pct']['mean']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{sc['object_linear_probe_r2_pct']['mean']:.2f}%</code> / <code>{sc['step_latency_ms']['median']:.2f}ms</code>{b_c}</td></tr>"
        )
    v18_og_table_html = "\n".join(v18_og_rows_html)

    v18_lb_rows_html = []
    v18_lb_means: dict[str, tuple[float, float, float, float]] = {}
    for mk, mlabel in (
        ("sphere_jepa_sadl", "<code>Sphere-WM</code> (<code>Global-Pool + SADL</code> MLP)"),
        ("dino_wm_dualcam", "<code>DINO-WM</code> (Pretrained <code>DINOv2-S/14</code> Mean-Pool Concat)"),
        ("sigreg_flow_8step", "<code>SIGReg + 8-Step Flow</code> (<code>SpatialSoftmax</code> Concat)"),
        ("gramreg_v17_lerobot_v07", "<code>JEPAGramRegPolicy v0.7.0</code> (Template Conv + Belief)"),
        ("gramreg_v18_dinov2_lerobot_v08", "<strong><code>JEPAGramRegPolicy v0.8.0</code> (Task <code>DINOv2</code> + Belief, Thm 20)</strong>"),
    ):
        is_ours = mk == "gramreg_v18_dinov2_lerobot_v08"
        b_o = "<strong>" if is_ours else ""
        b_c = "</strong>" if is_ours else ""
        pp = lb18["libero_multi_object_pickplace"]["methods"][mk]
        dr = lb18["libero_causal_door"]["methods"][mk]
        st = lb18["libero_2stage_stack"]["methods"][mk]
        cl_avg = (pp["clean_sr_pct"]["mean"] + dr["clean_sr_pct"]["mean"] + st["clean_sr_pct"]["mean"]) / 3.0
        pl_avg = (pp["libero_plus_shift_sr_pct"]["mean"] + dr["libero_plus_shift_sr_pct"]["mean"] + st["libero_plus_shift_sr_pct"]["mean"]) / 3.0
        bo_avg = (pp["blackout_40pct_sr_pct"]["mean"] + dr["blackout_40pct_sr_pct"]["mean"] + st["blackout_40pct_sr_pct"]["mean"]) / 3.0
        lat_avg = (pp["step_latency_ms"]["median"] + dr["step_latency_ms"]["median"] + st["step_latency_ms"]["median"]) / 3.0
        v18_lb_means[mk] = (cl_avg, pl_avg, bo_avg, lat_avg)
        v18_lb_rows_html.append(
            f"<tr><td>{mlabel}</td>"
            f"<td>{b_o}<code>{pp['clean_sr_pct']['mean']:.1f}%</code>/<code>{pp['libero_plus_shift_sr_pct']['mean']:.1f}%</code>/<code>{pp['blackout_40pct_sr_pct']['mean']:.1f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{dr['clean_sr_pct']['mean']:.1f}%</code>/<code>{dr['libero_plus_shift_sr_pct']['mean']:.1f}%</code>/<code>{dr['blackout_40pct_sr_pct']['mean']:.1f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{st['clean_sr_pct']['mean']:.1f}%</code>/<code>{st['libero_plus_shift_sr_pct']['mean']:.1f}%</code>/<code>{st['blackout_40pct_sr_pct']['mean']:.1f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{pl_avg:.2f}%</code> / <code>{bo_avg:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{lat_avg:.2f} ms</code>{b_c}</td></tr>"
        )
    v18_lb_table_html = "\n".join(v18_lb_rows_html)
    v18_cb_rec = og18_cb["gramreg_v18_subgoal_reflow"]
    v18_sc_rec = og18_sc["gramreg_v18_subgoal_reflow"]
    v18_cl_m, v18_pl_m, v18_bo_m, v18_lat_m = v18_lb_means["gramreg_v18_dinov2_lerobot_v08"]
    dino_cl_m, dino_pl_m, dino_bo_m, dino_lat_m = v18_lb_means["dino_wm_dualcam"]

    og19 = v19["suite_b1_ogbench"]
    lb19 = v19["suite_b2_libero_core"]
    og19_cb = og19["visual-cube-single-v0"]["methods"]
    og19_sc = og19["visual-scene-v0"]["methods"]
    v19_og_rows_html = []
    for mk, mlabel in (
        ("lewm_sigreg", "<code>LeWM</code> (<code>SIGReg</code> + 6-Step Flow)"),
        ("delta_jepa_orag", "<code>Delta-JEPA</code> (<code>ORAG</code> Only, 6-Step &times; 4-Branch)"),
        ("res_jepa_zero_priv", "<code>Res-JEPA</code> (<code>ORAG+PRAG</code>, Zero-Priv, 6-Step &times; 4-Branch)"),
        ("res_jepa_privileged_oracle", "<i><code>Res-JEPA</code> (<code>+3D Privileged Oracle</code>, Upper Bound)</i>"),
        ("gramreg_v17_terminal_reflow", "<code>GramReg v1.7</code> (Terminal-Goal 1-Step Reflow)"),
        ("gramreg_v18_subgoal_reflow", "<code>GramReg v1.8</code> (Voronoi-Subgoal 1-Step Reflow)"),
        ("gramreg_v19_iqr_stoch_prag", "<strong><code>GramReg v1.9</code> (Causal Mask + <code>IQR</code> + 5-Step <code>PRAG</code>, Thm 21)</strong>"),
    ):
        is_ours = mk == "gramreg_v19_iqr_stoch_prag"
        b_o = "<strong>" if is_ours else ""
        b_c = "</strong>" if is_ours else ""
        cb = og19_cb[mk]
        sc = og19_sc[mk]
        v19_og_rows_html.append(
            f"<tr><td>{mlabel}</td>"
            f"<td>{b_o}<code>{cb['clean_sr_pct']['mean']:.2f}%</code> / <code>{cb['sim2wild_shift_sr_pct']['mean']:.2f}%</code> / <code>{cb['pip_distractor_sr_pct']['mean']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{cb['object_linear_probe_r2_pct']['mean']:.2f}%</code> / <code>{cb['step_latency_ms']['median']:.2f}ms</code>{b_c}</td>"
            f"<td>{b_o}<code>{sc['clean_sr_pct']['mean']:.2f}%</code> / <code>{sc['sim2wild_shift_sr_pct']['mean']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{sc['pip_distractor_sr_pct']['mean']:.2f}% &plusmn; {sc['pip_distractor_sr_pct']['std']:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{sc['object_linear_probe_r2_pct']['mean']:.2f}%</code> / <code>{sc['step_latency_ms']['median']:.2f}ms</code>{b_c}</td></tr>"
        )
    v19_og_table_html = "\n".join(v19_og_rows_html)

    v19_lb_rows_html = []
    v19_lb_means: dict[str, tuple[float, float, float, float]] = {}
    for mk, mlabel in (
        ("sphere_jepa_sadl", "<code>Sphere-WM</code> (<code>Global-Pool + SADL</code> MLP)"),
        ("dino_wm_dualcam", "<code>DINO-WM</code> (Pretrained <code>DINOv2-S/14</code> Mean-Pool Concat)"),
        ("sigreg_flow_8step", "<code>SIGReg + 8-Step Flow</code> (<code>SpatialSoftmax</code> Concat)"),
        ("gramreg_v17_lerobot_v07", "<code>JEPAGramRegPolicy v0.7.0</code> (Template Conv + Belief)"),
        ("gramreg_v18_dinov2_lerobot_v08", "<code>JEPAGramRegPolicy v0.8.0</code> (Task <code>DINOv2</code> + 1-Step Reflow)"),
        ("gramreg_v19_dinov2_lerobot_v09", "<strong><code>JEPAGramRegPolicy v0.9.0</code> (Orientation + Auto-Head, Thm 21)</strong>"),
    ):
        is_ours = mk == "gramreg_v19_dinov2_lerobot_v09"
        b_o = "<strong>" if is_ours else ""
        b_c = "</strong>" if is_ours else ""
        pp = lb19["libero_multi_object_pickplace"]["methods"][mk]
        dr = lb19["libero_causal_door"]["methods"][mk]
        st = lb19["libero_2stage_stack"]["methods"][mk]
        cl_avg = (pp["clean_sr_pct"]["mean"] + dr["clean_sr_pct"]["mean"] + st["clean_sr_pct"]["mean"]) / 3.0
        pl_avg = (pp["libero_plus_shift_sr_pct"]["mean"] + dr["libero_plus_shift_sr_pct"]["mean"] + st["libero_plus_shift_sr_pct"]["mean"]) / 3.0
        bo_avg = (pp["blackout_40pct_sr_pct"]["mean"] + dr["blackout_40pct_sr_pct"]["mean"] + st["blackout_40pct_sr_pct"]["mean"]) / 3.0
        lat_avg = (pp["step_latency_ms"]["median"] + dr["step_latency_ms"]["median"] + st["step_latency_ms"]["median"]) / 3.0
        v19_lb_means[mk] = (cl_avg, pl_avg, bo_avg, lat_avg)
        v19_lb_rows_html.append(
            f"<tr><td>{mlabel}</td>"
            f"<td>{b_o}<code>{pp['clean_sr_pct']['mean']:.1f}%</code>/<code>{pp['libero_plus_shift_sr_pct']['mean']:.1f}%</code>/<code>{pp['blackout_40pct_sr_pct']['mean']:.1f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{dr['clean_sr_pct']['mean']:.1f}%</code>/<code>{dr['libero_plus_shift_sr_pct']['mean']:.1f}%</code>/<code>{dr['blackout_40pct_sr_pct']['mean']:.1f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{st['clean_sr_pct']['mean']:.1f}%</code>/<code>{st['libero_plus_shift_sr_pct']['mean']:.1f}%</code>/<code>{st['blackout_40pct_sr_pct']['mean']:.1f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{cl_avg:.2f}%</code> / <code>{pl_avg:.2f}%</code> / <code>{bo_avg:.2f}%</code>{b_c}</td>"
            f"<td>{b_o}<code>{lat_avg:.2f} ms</code>{b_c}</td></tr>"
        )
    v19_lb_table_html = "\n".join(v19_lb_rows_html)

    so19_reg = v19_so["regimes"]
    v19_so_rows_html = []
    for mk, mlabel in (
        ("act_official", "Official <code>LeRobot ACTPolicy</code> (ResNet18, Re-run)"),
        ("diffusion_official", "Official <code>LeRobot DiffusionPolicy</code> (DDPM UNet)"),
        ("jepa_gramreg_v02_concat", "<code>JEPAGramRegPolicy v0.2.0</code> (<code>Concat</code>)"),
        ("jepa_gramreg_v03_belief", "<code>JEPAGramRegPolicy v0.3.0</code> (<code>Cam0 Belief</code>)"),
        ("jepa_gramreg_v04_stereo", "<code>JEPAGramRegPolicy v0.4.0</code> (<code>3D Stereo</code> MLP)"),
        ("jepa_gramreg_v09_spotlight_resnet", "<strong><code>JEPAGramRegPolicy v0.9.0</code> (<code>ResNet</code> Spotlight + Live Belief + Cross-Attn, Thm 21)</strong>"),
    ):
        is_ours = mk == "jepa_gramreg_v09_spotlight_resnet"
        b_o = "<strong>" if is_ours else ""
        b_c = "</strong>" if is_ours else ""
        cl_p = so19_reg["clean_real_dualcam"]["precision_sub_8deg_pct"][mk]
        cl_m = so19_reg["clean_real_dualcam"]["joint_mae_deg"][mk]
        sh_p = so19_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"][mk]
        sh_m = so19_reg["real_lighting_clutter_shift"]["joint_mae_deg"][mk]
        up_p = so19_reg["real_up_cam_blackout"]["precision_sub_8deg_pct"][mk]
        up_m = so19_reg["real_up_cam_blackout"]["joint_mae_deg"][mk]
        sd_p = so19_reg["real_side_cam_blackout"]["precision_sub_8deg_pct"][mk]
        sd_m = so19_reg["real_side_cam_blackout"]["joint_mae_deg"][mk]
        du_p = so19_reg["real_intermittent_dual_blackout"]["precision_sub_8deg_pct"][mk]
        du_m = so19_reg["real_intermittent_dual_blackout"]["joint_mae_deg"][mk]
        nu_b = v19_so["blackout_latent_nuisance_pct"][mk]
        v19_so_rows_html.append(
            f"<tr><td>{mlabel}</td>"
            f"<td>{b_o}<code>{cl_p['mean']:.2f}% &plusmn; {cl_p['std']:.2f}%</code> (<code>{cl_m['mean']:.2f}d</code>){b_c}</td>"
            f"<td>{b_o}<code>{sh_p['mean']:.2f}%</code> (<code>{sh_m['mean']:.2f}d</code>){b_c}</td>"
            f"<td>{b_o}<code>{up_p['mean']:.2f}%</code> (<code>{up_m['mean']:.2f}d</code>){b_c}</td>"
            f"<td>{b_o}<code>{sd_p['mean']:.2f}%</code> (<code>{sd_m['mean']:.2f}d</code>){b_c}</td>"
            f"<td>{b_o}<code>{du_p['mean']:.2f}%</code> (<code>{du_m['mean']:.2f}d</code>){b_c}</td>"
            f"<td>{b_o}<code>{nu_b['mean']:.2f}% &plusmn; {nu_b['std']:.2f}%</code>{b_c}</td></tr>"
        )
    v19_so_table_html = "\n".join(v19_so_rows_html)
    v19_cb_rec = og19_cb["gramreg_v19_iqr_stoch_prag"]
    v19_sc_rec = og19_sc["gramreg_v19_iqr_stoch_prag"]
    v19_dr_rec = lb19["libero_causal_door"]["methods"]["gramreg_v19_dinov2_lerobot_v09"]
    v19_cl_m, v19_pl_m, v19_bo_m, v19_lat_m = v19_lb_means["gramreg_v19_dinov2_lerobot_v09"]
    so19_cl_p = so19_reg["clean_real_dualcam"]["precision_sub_8deg_pct"]["jepa_gramreg_v09_spotlight_resnet"]
    so19_cl_m = so19_reg["clean_real_dualcam"]["joint_mae_deg"]["jepa_gramreg_v09_spotlight_resnet"]
    so19_sh_p = so19_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"]["jepa_gramreg_v09_spotlight_resnet"]
    so19_du_p = so19_reg["real_intermittent_dual_blackout"]["precision_sub_8deg_pct"]["jepa_gramreg_v09_spotlight_resnet"]
    so19_bo_n = v19_so["blackout_latent_nuisance_pct"]["jepa_gramreg_v09_spotlight_resnet"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Contact-Transitive, Multi-Camera Occlusion, Complementary 3D Stereo, and Multi-Task Sim-to-Wild Minimal-Realization World Models: Escaping Background Collapse, Symmetric Bifurcations, Noisy-TV Traps, Ego-Shadows, and Camera Blackouts in JEPAs</title>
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

<h1>Contact-Transitive, Multi-Camera Occlusion, Complementary 3D Stereo, and Multi-Task Sim-to-Wild Minimal-Realization World Models: Escaping Background Collapse, Symmetric Bifurcations, Noisy-TV Traps, Ego-Shadows, and Camera Blackouts in JEPAs</h1>

<div class="authors">
  <strong>Manuel Boissiere</strong> (Independent Researcher, United Kingdom &middot; ORCID: 0009-0002-8942-9091)<br/>
  Preprint Technical Report for <code>jepa-gramreg v1.9.0</code> and <code>lerobot_policy_jepa_gramreg v0.9.0</code> &middot; December 26, 2026
</div>

<div class="meta-links">
  Core Library &amp; Lean 4.36.0 Proofs: https://github.com/TPFLegionaire/jepa-gramre &middot;
  LeRobot Policy Plugin: https://github.com/TPFLegionaire/lerobot_policy_jepa_gramreg<br/>
  Live Space: https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg &middot;
  Visual Colab Quickstart: https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb<br/>
  Paper #2 Zenodo Concept DOI: 10.5281/zenodo.25464877 (v1.8.0 Record: 10.5281/zenodo.25653124; v1.9.0 PDF &amp; arXiv Bundle on GitHub Release v1.9.0) &middot; Paper #1 Zenodo DOI: 10.5281/zenodo.25316851
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  Joint-Embedding Predictive Architectures (JEPAs) prevent representation collapse via isotropic covariance penalties (<code>VICReg</code>, <code>SIGReg</code>) that force unit variance across all <i>D</i> latent axes. Building on <code>Balanced-GramReg</code> (<code>v0.1.0</code>, Zenodo <code>10.5281/zenodo.25316851</code>), we show that scaling self-supervised world models to multi-room exploration, non-convex barrier detours, pretrained Vision Transformers (<code>DINOv2</code>/<code>DINOv3</code>), reward-free random play, and physical multi-camera robot arms exposes ten distinct failure walls: (1) slow-background global optima (<code>arXiv:2612.26987</code>) and multi-dimensional background dominance in <code>SIGReg + IDM</code> models; (2) spatial dilution of thin manipulators under <code>1x1 AvgPool</code> readouts; (3) deterministic L2 midpoint collapse across symmetric contact bifurcations; (4) Noisy-TV addiction during online curiosity-driven data collection; (5) dependence on oracle controllable rank hints; (6) pre-contact passive-object blindness (<i>B<sub>z</sub> = 0</i> prior to grasp); (7) reward-free random-play object blindness and holonomic ego-shadow illusions; (8) slow-distractor macro hijacking and dead-end U-pocket barrier trapping in hierarchical planners (<code>H-JEPA</code>); (9) out-of-distribution collapse of unweighted multi-camera concatenation under lens occlusion or USB webcam dropout; and (10) primary-camera optical-axis depth foreshortening, cross-camera differential glare amplification, and scalar-precision shrinkage bias in multi-view 3D spatial control.
  <br/><br/>
  We present <code>jepa-gramreg v1.9.0</code> and the Hugging Face <code>LeRobot</code> plugin <code>lerobot_policy_jepa_gramreg v0.9.0</code>, unifying <strong>21 machine-checked Lean 4.36.0 theorems</strong> (<code>0 sorry</code>, <code>0 native_decide</code>, <code>0</code> custom axioms) with modular MIT-licensed PyTorch layers. Across 5 random seeds (<code>11, 23, 37, 53, 71</code>) on an NVIDIA RTX 3090: <code>SupplyCoupledBalancedGramReg</code> escapes the 10,000-background persistence trap (<code>{b04a["mean_shifted_bg_acc_pct"]["gramreg_v04_supply_idm"]:.1f}%</code> vs <code>{b04a["mean_shifted_bg_acc_pct"]["lewm_sigreg"]:.2f}%</code> <code>LeWM</code>) and achieves <code>100.0%</code> <code>5/5</code>-seed 180-degree RGB swing-up; <code>DINOv2ControlAdapter</code> lifts 3D MuJoCo <code>reacher-easy</code> shifted-background reach <code>5.0x</code> over <code>SIGReg</code>; <code>GramianSubspaceFlowPredictor</code> resolves bimodal <code>PushT</code> docking (<code>{b06b["mean_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]:.1f}%</code> vs <code>{b06b["mean_dual_dock_iou_pct"]["det_l2_gramreg_v05"]:.1f}%</code> L2 IoU, <code>0.00000</code> nullspace noise); <code>GramianCuriosityExplorer</code> reaches <code>{b07b["mean_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}% &plusmn; {b07b["std_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}%</code> shifted-background visual arena goals vs <code>{b07b["mean_downstream_visual_reach_pct"]["ambient_curiosity"]:.1f}%</code> ambient curiosity; <code>ContactTransitiveGramReg</code> (<code>CTC-JEPA</code>, Theorem 13) beats 8 contemporary JEPA families on 100% reward-free random play (<code>{b11a["mean_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}% &plusmn; {b11a["std_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}%</code> vs <code>0.0%-0.6%</code>); <code>HierarchicalGramianPlanner</code> (Theorem 14) lifts 16D U-pocket detour escape under <code>25x</code> slow drift from <code>0.00%-0.94%</code> to <code>{b12a["u_trap_escape_success_pct"]["h_gramreg_v12"]["mean"]:.2f}% &plusmn; {b12a["u_trap_escape_success_pct"]["h_gramreg_v12"]["std"]:.2f}%</code> (<code>99.82%</code> physical purity); and complementary 3D stereo belief fusion (<code>infer_complementary_stereo_subspace</code> + anisotropic directional <code>KalmanWorldBeliefFilter</code> + <code>LocalRetinaContrastNorm</code>, Theorems 15 and 16) validates on real physical <code>LeRobot</code> <code>SO-101</code> 6-DoF dual-webcam hardware (<code>lerobot/svla_so101_pickplace</code>, <code>11,939</code> AV1 frames), reaching <code>{so14_reg["clean_real_dualcam"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code> Clean sub-<code>8 deg</code> precision while winning <code>#1</code> in sub-<code>8 deg</code> precision on all <code>5/5</code> seeds across Room Lighting/Glare/Clutter Shift (<code>{so14_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code> vs <code>{so14_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"]["diffusion_official"]["mean"]:.2f}%</code> <code>DiffusionPolicy</code> and <code>{so14_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"]["act_official"]["mean"]:.2f}%</code> <code>ACTPolicy</code>), Overhead Webcam Blackout (<code>{so14_reg["real_up_cam_blackout"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code>, <code>{so14_reg["real_up_cam_blackout"]["joint_mae_deg"]["jepa_gramreg_v04_stereo"]["mean"]:.2f} deg</code> mean MAE), Side Webcam Blackout (<code>{so14_reg["real_side_cam_blackout"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code>), and Simultaneous Dual-Webcam Blackout (<code>{so14_reg["real_intermittent_dual_blackout"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code>, <code>{v14_so["blackout_latent_nuisance_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code> mean blackout nuisance, <code>4/5</code> seeds), alongside 3D <code>MuJoCo 4.2.0</code> 6-DoF complementary stereo spatial docking (<code>{mj14_reg["clean_3d_stereo"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code> Clean, <code>{mj14_reg["robowild_3d_shift"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code> Full 3D <code>RoboWild</code>, <code>{mj14_reg["robowild_top_blackout"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code> Overhead Blackout, and <code>{mj14_reg["robowild_dual_blackout"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}%</code> Dual Blackout). Finally, <code>MultiTaskSharedActuatorGramReg</code> and <code>infer_multitask_world_subspace</code> (Theorem 17) pool shared robot kinematics across <i>M &ge; 2</i> digital-twin tasks while quenching simulated table-colour and shader shortcuts where action-blind <code>SADL</code> (<code>arXiv:2611.21596</code>) overfits, achieving <code>{s2r_reg["real_wild_lighting_glare_shift"]["precision_sub_18deg_pct"]["jepa_gramreg_v05_sim2wild"]["mean"]:.2f}%</code> zero-shot <code>MuJoCo -&gt; Real SO-101</code> hardware transfer (<code>0</code> real training frames, vs <code>{s2r_reg["real_wild_lighting_glare_shift"]["precision_sub_18deg_pct"]["sadl_jepa"]["mean"]:.2f}%</code> <code>SADL-JEPA</code>) and <code>{mt3_reg["full_sim_to_wild"]["per_task_dock_success_pct"]["jepa_gramreg_v05_cotrained"]["mean"]:.2f}%</code> per-task / <code>{mt3_reg["full_sim_to_wild"]["uncut_3task_chain_success_pct"]["jepa_gramreg_v05_cotrained"]["mean"]:.2f}%</code> uncut 3-task chain docking on 3-camera (<code>Head + Dual Wrist</code>) Full <code>Sim-to-Wild</code> (vs <code>{mt3_reg["full_sim_to_wild"]["per_task_dock_success_pct"]["sadl_cotrained"]["mean"]:.2f}%</code> / <code>{mt3_reg["full_sim_to_wild"]["uncut_3task_chain_success_pct"]["sadl_cotrained"]["mean"]:.2f}%</code> <code>SADL-JEPA</code>). In <code>v1.6.0</code> (Theorem 18), live-target clean-latent subspace flow + unlabelled video co-training + zero-privilege <code>ORAG + PRAG</code> residual action grounding lifts semi-supervised Clean reach to <code>{ba16["gramreg_v16_live_flow_only"]["clean_sr_mean"]:.2f}%</code> / <code>{ba16["gramreg_v16_full_live_prag"]["clean_sr_mean"]:.2f}%</code> (vs <code>{ba16["gramreg_v15_detached_flow"]["clean_sr_mean"]:.2f}%</code> detached <code>v1.5</code> and <code>{ba16["sigreg_live_flow_jasper"]["clean_sr_mean"]:.2f}%</code> <code>SIGReg + Live Flow</code>, cutting table nuisance <code>1.80x</code> below <code>SIGReg</code>), while zero-gradient tropical Voronoi edge surgery reaches <code>{bb16["gramreg_v16_tropical_surgery"]["slammed_door_sr_mean"]:.2f}%</code> on post-training Slammed-Doorway adaptation in <code>{bb16["gramreg_v16_tropical_surgery"]["adapt_latency_ms_mean"]:.2f} ms</code> (<code>0</code> gradient steps vs <code>0.00%</code> static <code>v1.2</code> and <code>{bb16["online_sgd_finetune_10step"]["slammed_door_sr_mean"]:.2f}%</code> 10-step online SGD). In <code>v1.7.0</code> (Theorem 19), 1-step Markovian <code>PRAG</code>-Reflow distillation (<code>PRAGReflowActionDistiller</code>) and contact-guarded selective nullspace quenching (<code>selective_contact_nullspace_mask</code>) lift 10-task <code>LatentBench-Robo v2.0</code> Hard-tier SR from <code>31.7%</code> to <code>50.0%</code> (<code>#1</code> of 12, <code>52.7%</code> Clean SR <code>#1</code>, <code>7.00 ms</code> latency, <code>65.0</code> overall <code>#1</code>), win <code>#1</code> zero-privilege Clean (<code>62.22%</code>), PiP Distractor (<code>57.78%</code>), 3D/7D linear-probe <i>R<sup>2</sup></i> (<code>94.50%</code> / <code>95.67%</code>), and step latency (<code>2.80 ms</code> / <code>2.86 ms</code>) on official <code>OGBench</code>, and win <code>#1</code> across all 3 <code>LIBERO</code>-Core 3D dual-camera tasks under <code>40%</code> Camera Blackout (<code>30.00%</code>, <code>55.00%</code>, <code>50.00%</code> vs <code>0.00%</code> <code>DINO-WM</code>) and <code>#1</code> Clean 2-Stage Cube Stack (<code>55.00%</code>) at <code>3.85 ms</code> dual-camera latency. In <code>v1.8.0</code> (Theorem 20), connecting <code>HierarchicalGramianPlanner</code> Voronoi subgoal routing directly into 4-anchor 1-step <code>PRAGReflowActionDistiller</code> (<code>HierarchicalPRAGReflowPlanner</code>) with channel-wise affine-invariant center-surround contrast (<code>LocalRetinaContrastNorm(affine_invariant=True)</code>) lifts 6-chore <code>OGBench visual-scene-v0</code> Clean SR to <code>{v18_sc_rec['clean_sr_pct']['mean']:.2f}%</code> and <code>Sim-to-Wild</code> SR to <code>{v18_sc_rec['sim2wild_shift_sr_pct']['mean']:.2f}%</code> (at <code>{v18_sc_rec['step_latency_ms']['median']:.2f} ms</code> 1-step latency and <code>{v18_sc_rec['object_linear_probe_r2_pct']['mean']:.2f}%</code> 7D <i>R<sup>2</sup></i>) while lifting <code>visual-cube-single-v0</code> dark-pixel <code>Sim-to-Wild</code> SR to <code>{v18_cb_rec['sim2wild_shift_sr_pct']['mean']:.2f}%</code>, and plugging task-queried <code>PretrainedViTGramRegAdapter(task_cond_dim=2)</code> on frozen 142M-image <code>DINOv2</code> patch tokens plus template-free affine sub-pixel keypoints into <code>KalmanWorldBeliefFilter</code> lifts <code>LIBERO-Plus</code> camera-angle and lighting shift 3-task mean SR to <code>{v18_pl_m:.2f}%</code> (vs <code>{dino_pl_m:.2f}%</code> <code>DINO-WM</code> and <code>{v18_lb_means['gramreg_v17_lerobot_v07'][1]:.2f}%</code> <code>v0.7.0</code>) while retaining <code>{v18_bo_m:.2f}%</code> under <code>40%</code> Dual-Camera Blackout (vs <code>{dino_bo_m:.2f}%</code> <code>DINO-WM</code>). In <code>v1.9.0</code> and <code>lerobot_policy_jepa_gramreg v0.9.0</code> (Theorem 21), unsupervised Adjusted-<i>R<sup>2</sup></i> causal pixel-flicker pre-gating (<code>fit_unsupervised_causal_spatial_mask</code>) + <code>TrimmedIQRChannelNorm</code> + 5-step stochastic <code>PRAG</code> flow lift 6-chore <code>OGBench visual-scene-v0</code> Animated Corner-TV SR to <code>{v19_sc_rec['pip_distractor_sr_pct']['mean']:.2f}%</code> (<code>#1</code>, plus <code>{v19_sc_rec['clean_sr_pct']['mean']:.2f}%</code> Clean <code>#1</code> and <code>{v19_sc_rec['sim2wild_shift_sr_pct']['mean']:.2f}%</code> <code>Sim-to-Wild</code> <code>#1</code>, beating the 3D-privileged oracle across all 3 columns), second-order spatial orientation moments + constant-token spotlight routing + conditional action-dispersion head selection lift single-object <code>LIBERO Causal Door</code> to <code>{v19_dr_rec['clean_sr_pct']['mean']:.2f}%</code> Clean / <code>{v19_dr_rec['libero_plus_shift_sr_pct']['mean']:.2f}%</code> <code>LIBERO-Plus</code> / <code>{v19_dr_rec['blackout_40pct_sr_pct']['mean']:.2f}%</code> Blackout (<code>#1</code>, with <code>{v19_cl_m:.2f}%</code> / <code>{v19_pl_m:.2f}%</code> / <code>{v19_bo_m:.2f}%</code> <code>#1</code> 3-task averages), and live-passthrough precision-gated <code>SpotlightResNet</code> spatial spotlights (<code>vision_backbone="spotlight_resnet"</code>, <code>belief_live_passthrough_gate=0.85</code>, <code>chunk_head_type="cross_attention"</code>) lift real physical <code>SO-101</code> Clean Studio sub-<code>8 deg</code> precision to <code>{so19_cl_p['mean']:.2f}%</code> (<code>{so19_cl_m['mean']:.2f} deg</code> MAE, <code>#1</code> on <code>5/5</code> seeds vs <code>87.11%-88.07%</code> official <code>ACTPolicy</code>) while winning <code>#1</code> across Room-Shift (<code>{so19_sh_p['mean']:.2f}%</code>) and Dual-Webcam Blackout (<code>{so19_du_p['mean']:.2f}%</code>, <code>{so19_bo_n['mean']:.2f}%</code> blackout nuisance).
</div>

<h2>1. Introduction and scope separation</h2>
<p>
Self-supervised world models learn compact state representations directly from high-dimensional observations by predicting future latent embeddings rather than reconstructing raw camera pixels (Assran et al., 2023; Zhou et al., 2024; Sobal et al., 2025; Terver et al., 2026; Maes et al., 2026). While isotropic variance-covariance regularization (Balestriero and LeCun, 2025) and recent non-isotropic, sparse, slowness, displacement, or pure inverse-dynamics formulations (Ivashkov et al., 2026; Kuang et al., 2026; Karmann et al., 2026; Zoabi et al., 2026; Byrd et al., 2026; Das and Chaudhari, 2026; Ren et al., 2026) mitigate constant collapse, closed-loop robotic control under visual clutter, passive multi-object contact, ego-motion cast shadows, non-convex barrier detours, and multi-camera occlusions imposes strict system-theoretic identifiability constraints.
</p>
<p>
Following strict epistemic separation between formal verification and non-convex empirical deep learning, Section 2 summarizes all 21 kernel-checked Lean 4.36.0 theorems (compiled across 103 Lake jobs under <code>-DwarningAsError=true</code> with zero external Mathlib dependencies, zero <code>sorry</code> tokens, zero <code>native_decide</code> calls, and only core <code>propext</code> and <code>Quot.sound</code> axioms). Sections 3 through 15 report deterministic 5-seed empirical benchmarks (seeds <code>11, 23, 37, 53, 71</code>, population standard deviation <code>ddof=0</code>) across PyTorch 2.x, Meta <code>DINOv2-S/14</code> (<code>Apache-2.0</code>), 3D <code>MuJoCo 4.2.0</code>, official <code>OGBench</code> (Park et al., 2025), <code>LIBERO</code>-Core 3D <code>robosuite</code> (Liu et al., 2023), <code>pymunk</code> contact physics, and official Hugging Face <code>LeRobot</code> datasets including in-domain and zero-shot simulated-to-real physical <code>SO-101</code> 6-DoF dual-webcam recordings. Section 16 documents residual limitations.
</p>

<h2>2. Machine-checked formal foundations (Lean 4.36.0, Theorems 1 to 21)</h2>
<p>
Table 1 lists the 19 verified top-level Lean proof declarations covering Theorems 1 through 21 in <code>lean/declarations.tsv</code>, audited automatically in continuous integration by <code>scripts/verify_lean_zero_sorry.py</code>.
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

<h3>Key algebraic results added since v0.1.0 (Theorems 4 through 21)</h3>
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
  <li><strong>Multi-task shared-actuator Gramian co-training &amp; zero-shot Sim-to-Wild nullspace invariance (Theorem 17, <code>v1.5.0</code>, discrete integer scalar model):</strong> Across <i>M &ge; 2</i> co-trained tasks sharing robot actuator gain (<i>b<sub>fine</sub> &ne; 0, u &ne; 0</i>): (1) when single-task scaled signal <code>SingleTaskFineJointScaledSignal</code> satisfies <i>N(b<sub>fine</sub> u)<sup>2</sup> &le; C<sub>wishart</sub> &lt; M &middot; N(b<sub>fine</sub> u)<sup>2</sup></i> (<i>C<sub>wishart</sub> &ge; 0</i>), single-task selection fails <code>WishartCaptured</code> whereas <i>M</i>-task <code>MultiTaskSharedActuatorScaledSignal</code> strictly satisfies <code>WishartCaptured</code>, while zero-gain nullspace modes (<i>b<sub>null</sub> = 0</i>) have zero pooled signal and fail <code>WishartCaptured</code> for all <i>M</i>; (2) by the integer parallelogram identity, every task-unconditioned integer action <i>&acirc;</i> across distinct goals <i>g<sub>1</sub> &ne; g<sub>2</sub></i> satisfies <i>0 &lt; (g<sub>1</sub> - g<sub>2</sub>)<sup>2</sup> &le; 2 &middot; <code>TaskBlindTwoTaskSqErr</code>(&acirc;, g<sub>1</sub>, g<sub>2</sub>)</i>, whereas <code>TaskIntentRoutedAction</code> achieves exact <code>0</code> error at <i>c<sub>task</sub> &isin; {{0, 1}}</i>; (3) <code>DigitalTwinFittedReadout</code> with non-zero background weight <i>c<sub>bg</sub> &ne; 0</i> achieves exact <code>0</code> error when <i>s<sub>real</sub> = s<sub>sim</sub></i> (Clean Digital-Twin Illusion) yet incurs squared error <i>&ge; (c<sub>bg</sub> &Delta;<sub>min</sub>)<sup>2</sup> &gt; 0</i> whenever <i>|s<sub>real</sub> - s<sub>sim</sub>| &ge; &Delta;<sub>min</sub> &gt; 0</i>, whereas gating coordinates through <code>WorldSubspaceCoordProject</code> (<code>SimToWildWorldProjectedReadout</code>, zeroing <i>g<sub>ctrl</sub> = 0 &and; g<sub>obs</sub> = 0</i>) yields exact <code>0</code> discrepancy for all <i>s<sub>real</sub></i> even when <i>c<sub>bg</sub> &ne; 0</i>; and (4) zero-innovation wrist backdrop sweeps (<i>0 &le; &tau;<sub>holo</sub></i>) fail <code>HolonomyInnovationKeep</code> and incur exact <code>0</code> error under <code>HolonomyFilteredWristReadout</code> (vs <i>(k<sub>wrist</sub>(&alpha;<sub>real</sub> - &alpha;<sub>sim</sub>)w<sub>arm</sub>)<sup>2</sup> &gt; 0</i> on <code>UnprunedWristSweepReadout</code>), while under <code>Head</code> blackout (<i>g<sub>head</sub> = 0</i>, noiseless active wrist observations <i>y<sub>lw</sub> = y<sub>rw</sub> = w<sub>ax</sub></i>, and symmetric <i>g<sub>lw</sub> &tau;<sub>lw</sub> + g<sub>rw</sub> &tau;<sub>rw</sub> &gt; 0</i>), <code>ThreeCamBeliefNumerator</code> is invariant to arbitrary <i>&xi;<sub>head</sub></i> and <code>ThreeCamScaledResidual</code> contracts strictly below open-loop drift <i>&varepsilon;<sub>dyn</sub> &ne; 0</i>.</li>
  <li><strong>Live-target clean-latent subspace flow, zero-privilege ORAG + PRAG residual action grounding, and zero-gradient tropical Voronoi edge surgery (Theorem 18, <code>v1.6.0</code>, discrete 2-axis / 2-route integer model):</strong> (1a) Along discrete bridge <code>DiscreteFlowBridge</code> <i>x<sub>&tau;</sub> = (T - &tau;)&varepsilon; + &tau; s<sub>1</sub></i>, denominator-cleared <i>(T - &tau;)</i>-weighted velocity residual <code>ScaledCleanWeightedVelResid</code> satisfies <i>(<code>ScaledCleanWeightedVelResid</code>)<sup>2</sup> = (T(s&#770;<sub>1</sub> - s<sub>1</sub>))<sup>2</sup></i> identically for all <i>T, &tau;, &varepsilon;</i>, and under non-zero background jump <i>&Delta;<sub>bg</sub> &ne; 0</i>, <code>SubspaceLiveFlowEndpointErrSq</code> is exact <code>0</code> whereas <code>AmbientLiveFlowEndpointErrSq</code> incurs <i>(&Delta;<sub>bg</sub>)<sup>2</sup> &gt; 0</i>; (1b) <code>UnanchoredLiveTargetLoss</code> admits arbitrary constant collapse <i>c<sub>col</sub></i> (<code>0</code> loss), whereas <code>GramAnchoredLiveTargetLoss</code> coupled to 2-sample batch dispersion <code>TwoPointVarSq</code> <i>(s<sub>a</sub> - s<sub>b</sub>)<sup>2</sup></i> penalizes every constant collapse by <i>var<sub>min</sub> &gt; 0</i> while achieving <code>0</code> when <i>var<sub>min</sub> &le; (s<sub>a</sub> - s<sub>b</sub>)<sup>2</sup></i>; (2) for unrestricted integer gains <i>K<sub>idm</sub> B<sub>gain</sub> = scale &ne; 0</i> and distinct actions <i>a<sub>1</sub> &ne; a<sub>2</sub></i>, every action-blind residual incurs <i>0 &lt; (scale(a<sub>1</sub> - a<sub>2</sub>))<sup>2</sup> &le; 2 &middot; <code>ActionBlindPragTwoActionErr</code></i>, whereas projecting 2-axis residuals via <code>SubspaceProj2D true false</code> makes <code>DualOragPragProjectedErr</code> strictly invariant to arbitrary <i>ker W<sub>H</sub></i> shifts with exact <code>0</code> error; and (3) under pure background flash (<i>&tau;<sub>surg</sub> &lt; bg_shift<sup>2</sup></i>), <i>U<sub>world</sub></i> <code>ProjectedSurpriseSq true false</code> gives <code>0</code> surprise (<code>SurpriseSeversEdge = false</code>, preserving <i>c<sub>door</sub></i>) while Ambient <code>ProjectedSurpriseSq true true</code> suffers a false-positive edge sever (<code>true</code>), and under doorway slam (<i>&tau;<sub>surg</sub> &lt; w<sub>block</sub><sup>2</sup></i>), <i>U<sub>world</sub></i> triggers <code>true</code> and switches <code>TwoRouteTropicalShortestCost</code> from <i>c<sub>door</sub></i> to <i>c<sub>alt1</sub> + c<sub>alt2</sub></i> (PyTorch additionally applies late-bridge weight <i>0.25 + 2&tau;<sup>2</sup></i>).</li>
  <li><strong>Markovian causal-confusion elimination, contact-guarded selective nullspace quenching, and 1-step PRAG-selected Reflow distillation (Theorem 19, <code>v1.7.0</code>, discrete integer &amp; 8-point Hadamard model):</strong> (1) An autoregressive action-history policy <code>AutoregHistoryPolicyPred</code> (<i>0 &lt; &gamma; &le; scale</i>) scores exact <code>0</code> error on smooth steady-state trajectories (<i>a<sub>prev</sub> = K<sub>pol</sub> w<sub>steady</sub></i>), yet incurs strictly positive regret <i>(&gamma;(a<sub>prev</sub> - K<sub>pol</sub> w<sub>switch</sub>))<sup>2</sup> &gt; 0</i> on every <code>SE(3)</code> perturbation or latch phase switch (<i>K<sub>pol</sub> w<sub>switch</sub> &ne; a<sub>prev</sub></i>), whereas <code>MarkovWorldPolicyPred</code> achieves exact <code>0</code> error across arbitrary <i>z<sub>bg</sub></i>; (2) over the 8-point Hadamard design <code>Batch8</code> on <i>(s<sub>arm</sub>, a<sub>act</sub>, tv) &isin; {{+1, -1}}<sup>3</sup></i>, a bilinear contact/latch mode <code>BilinearContactMode8</code> <i>&Delta;q = &kappa; s<sub>arm</sub> a<sub>act</sub></i> (<i>&kappa; &ne; 0</i>) has exact <code>0</code> global linear <i>(s<sub>arm</sub>, a<sub>act</sub>)</i> correlation (<code>GlobalLinearScoreSq8 = 0</code>) and is falsely quenched by <code>NaiveLinearQuench8 = true</code>, whereas <code>ContactGuardedScoreSq8</code> yields <i>64&kappa;<sup>2</sup> &gt; &tau;<sub>joint</sub></i> (<code>SelectiveContactQuench8 = false</code>) while quenching <code>IndependentDistractorMode8</code> (<code>ContactGuardedScoreSq8 = 0</code>, <code>SelectiveContactQuench8 = true</code>); and (3) across symmetric antipodal branches <i>(+a<sub>mag</sub>, -a<sub>mag</sub>)</i> (<i>a<sub>mag</sub> &ne; 0</i>) where <code>PRAG</code> cycle cost selects <i>+a<sub>mag</sub></i> (<i>0 &lt; c<sub>mismatch</sub></i>), unsteered mean regression incurs <code>UnsteeredMidpointErrSq</code> <i>= a<sub>mag</sub><sup>2</sup> &gt; 0</i>, whereas <code>OneStepPragReflowPred</code> achieves exact <code>0</code> error across all <i>z<sub>bg</sub></i> (vs <code>AmbientOneStepReflowErrSq</code> <i>&gt; 0</i> for <i>K<sub>bg</sub> &ne; 0, z<sub>bg</sub> &ne; 0</i>) in <i>1 &lt; K<sub>ode</sub> N<sub>cand</sub></i> network evaluations.</li>
  <li><strong>Voronoi-subgoal-routed 1-step PRAG-Reflow, DINOv2 spatial-spotlight precision-gated belief permanence, and channel-wise affine local contrast invariance (Theorem 20, <code>v1.8.0</code>, discrete integer model, strictly constructive <code>propext</code> + <code>Quot.sound</code>):</strong> (1) In an interlocking causal-latch plant <code>StepLatchDrawer</code> where target mechanism <i>q</i> cannot move while button <i>b = 0</i> and start <i>(0, 0)</i> shares the relocked button state with terminal goal <i>(0, q<sub>target</sub>)</i> (<i>q<sub>target</sub> &ne; 0</i>), no single-step transition bypasses the lock (<code>DirectLockBypassPossible = false</code>) and direct terminal-goal 1-step policy <code>RolloutDirectTerminal3</code> sees <i>&Delta;b = 0</i> and incurs residual <i>q<sub>target</sub><sup>2</sup> &gt; 0</i>, whereas <i>U<sub>world</sub></i>-projected Voronoi subgoal routing <code>RolloutVoronoiReflow3</code> (<code>SelectVoronoiSubgoal20</code> + <code>WaypointOneStepReflowAct</code>, <i>b<sub>open</sub> &ne; 0</i>) sequences <i>(b<sub>open</sub>, 0) &rarr; (b<sub>open</sub>, q<sub>target</sub>) &rarr; (0, q<sub>target</sub>)</i> to achieve exact <code>0</code> error in 3 <i>O(1)</i> 1-step Reflow calls across arbitrary <i>ker W<sub>H</sub></i> clutter; (2) on swapped 2-object token slots <i>[t<sub>bread</sub>, t<sub>can</sub>]</i> vs <i>[t<sub>can</sub>, t<sub>bread</sub>]</i> (<i>L<sub>slot</sub> &ne; 0</i>), global patch-mean pooling (<code>GlobalPatchSumPool2</code>, <code>DINO-WM</code>) maps both scenes to identical sums (forcing universal regret <i>2 L<sub>slot</sub><sup>2</sup> &le; <code>TwoSceneObjectRegretSq</code>(a<sub>global</sub>, a<sub>global</sub>, L<sub>slot</sub>)</i> across all readouts <i>a<sub>global</sub></i>), and unweighted dual-camera concatenation <code>UnweightedDualCamErrSq</code> incurs blackout corruption <i>(w<sub>av</sub>(z<sub>dead,av</sub> - w<sub>true</sub>))<sup>2</sup> &gt; 0</i>, whereas <code>SpotlightKeypointCoord2</code> achieves exact <code>0</code> swapped-scene regret and <code>PrecisionGatedBeliefResidSq</code> (at calibrated prior <i>w<sub>prior</sub> = w<sub>true</sub>, z<sub>wr</sub> = w<sub>true</sub>, &tau;<sub>prior</sub> &gt; 0, &tau;<sub>wr</sub> &gt; 0</i>) achieves exact <code>0</code> residual under both single-camera (<i>g<sub>av</sub> = 0, g<sub>wr</sub> = 1</i>) and 100% dual-camera (<i>g<sub>av</sub> = 0, g<sub>wr</sub> = 0</i>) blackouts; and (3) under channel-wise affine shift <code>AffinePixelShift</code> (<i>x' = a<sub>gain</sub> x + b<sub>off</sub>, a<sub>gain</sub> &gt; 0, b<sub>off</sub> &ne; 0</i>), static clean-template subtraction <code>StaticTemplateBgErrSq</code> at <i>a<sub>gain</sub> = 1</i> incurs <i>b<sub>off</sub><sup>2</sup> &gt; 0</i> bias whereas <code>LocalCenterSurround2</code> cancels <i>b<sub>off</sub></i> identically (<i>a<sub>gain</sub> &middot; <code>LocalCenterSurround2</code>(x<sub>fg</sub>, x<sub>bg</sub>)</i>), outputs exact <code>0</code> on shifted uniform backgrounds and dead blackout frames, and preserves non-zero edge contrast whenever <i>x<sub>fg</sub> &ne; x<sub>bg</sub></i>.</li>
  <li><strong>Closed-loop mechanism-progress consensus Reflow, centered second-order spatial orientation moments, and query cross-attention live-passthrough stereo belief (Theorem 21, <code>v1.9.0</code>, discrete integer model, strictly constructive <code>propext</code> + <code>Quot.sound</code>):</strong> (1) Under distractor-induced latency <i>T<sub>cut</sub> &le; t<sub>lag</sub></i>, open-loop timed router <code>OpenLoopTimedSubgoal21</code> snaps prematurely to <i>s<sub>goal</sub> = (0, q<sub>target</sub>)</i> (<i>q<sub>target</sub> &ne; 0</i>) and traps <code>StepLatchDrawer</code> at <i>(0, 0)</i> with <code>LatchDrawerErrSq</code> <i>= q<sub>target</sub><sup>2</sup> &gt; 0</i>, odd-step unverified anchor alternation incurs <code>OddStepAlternatingErrSq21</code> <i>&gt; 0</i> (<i>a<sub>alt</sub> &ne; a*</i>), and single-step linear chord <code>OneStepLinearChordDoor21</code> on rotary-latched door <code>StepRotaryLatchDoor21</code> (<i>&theta;<sub>open</sub> &ne; 0, d<sub>target</sub> &ne; 0</i>) incurs <code>DoorOpenErrSq21</code> <i>= d<sub>target</sub><sup>2</sup> &gt; 0</i>, whereas <code>ClosedLoopMechSubgoal21</code> + <code>RolloutVoronoiReflow3</code>, <code>BifurcationGatedConsensusAct21</code> (<code>BifurcationGatedUnimodalErrSq21 = 0</code>), and <code>TwoStepMidpointDoor21</code> achieve exact <code>0</code> error across arbitrary <i>z<sub>tv</sub></i>; (2) across <i>0&deg;, 90&deg;, +45&deg;, -45&deg;</i> symmetric 2-patch handles (<i>L<sub>h</sub> &ne; 0</i>), first-order <code>Centroid2Sum21</code> collapses identically to <i>(0, 0)</i> (forcing <code>OppositeTorqueRegretSq21</code> <i>&ge; 2 u<sub>rot</sub><sup>2</sup> &gt; 0</i> for <i>u<sub>rot</sub> &ne; 0</i>), whereas centered second-order moments <code>CenteredMoments4x21</code> uniquely separate all 6 orientation pairs; and (3) for two-phase chunks <i>a<sub>reach</sub> &ne; a<sub>grasp</sub></i>, <code>StepInvariantChunkErrSq21</code> <i>&gt; 0</i> and pooled step-invariant attention <code>CrossAttnTwoStepChunk21 w_p0 w_p1 w_p0 w_p1</code> incurs error <i>&gt; 0</i> while per-step query cross-attention <code>CrossAttnTwoStepChunk21 1 0 0 1</code> achieves <code>CrossAttnChunkErrSq21 = 0</code>, and on fast 30 Hz trajectories (<i>z<sub>lag</sub> &ne; w<sub>true</sub>, &tau;<sub>prior</sub> &gt; 0, &tau;<sub>side</sub> &gt; 0</i>), <code>AlwaysBlendedLiveLagResidSq21</code> <i>&gt; 0</i> whereas <code>LivePassthroughStereoBeliefResidSq21</code> (<i>g<sub>thresh</sub> = 1</i>) achieves exact <code>0</code> clean-frame lag at <i>(g<sub>up</sub>, g<sub>side</sub>) = (1, 1)</i> and exact <code>0</code> residual with positive denominator precision under <i>(0, 1)</i> and <i>(0, 0)</i> blackouts (empirical <code>fit_unsupervised_causal_spatial_mask</code> and <code>TrimmedIQRChannelNorm</code> operate in PyTorch outside the Lean integer model).</li>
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

<h2>11. Multi-task shared-actuator co-training and zero-shot Sim-to-Wild transfer (v1.5.0, Theorem 17)</h2>
<p>
Recent multi-task world-action demonstrations (such as Sun et al.'s action-blind <code>SADL</code> supply-demand geometry, <code>arXiv:2611.21596</code>, paired with <code>INTACT</code>-style search-free flow action heads, <code>arXiv:2607.26056</code>) show that co-training across several tasks in a clean digital twin improves few-shot robot sample efficiency, yet leave two structural vulnerabilities open when moving from matched clean white cloth to unstructured physical desks (<code>Sim-to-Wild</code>): (a) action-blind log-determinant supply-demand matching rewards full-rank covariance across all visual channels, preserving simulated white-table colours, wall textures, and shaders that shift abruptly on real desks; and (b) single-task slices lose subtle wrist/gripper modes below the Marchenko-Pastur Wishart noise edge while naive cross-task pooling dilutes task-specific passive objects by <i>1 / M</i>.
</p>
<p>
<code>MultiTaskSharedActuatorGramReg</code> and <code>infer_multitask_world_subspace</code> (<code>jepa-gramreg v1.5.0</code>, <code>lerobot_policy_jepa_gramreg v0.5.0</code>, Theorem 17) center per-task static fixture offsets to pool all <i>M &middot; N</i> transitions for the shared robot Controllability Gramian <i>W<sub>SNR</sub><sup>shared</sup></i>, extract undiluted per-task passive objects (and per-task 3D stereo target elevations) via a Tracy-Widom <i>&radic;(log M)</i>-guarded Wachter union <i>U<sub>world</sub> = U<sub>ctrl</sub><sup>shared</sup> &oplus; orth(&cup;<sub>m</sub> U<sub>obj</sub><sup>(m)</sup>)</i>, route continuous multi-task execution via multiplicative task-intent gating (<code>set_task_index(m)</code>), and quench simulated table/wall/glare nullspaces.
</p>

<h3>11.1 Strict zero-shot MuJoCo 4.2.0 digital twin to real physical SO-101 hardware (0 real training frames)</h3>
<p>
Table 6 and Figure 13 evaluate strict zero-shot <code>Sim-to-Real</code> transfer: all 5 policies train <strong>100% inside a kinematically calibrated <code>MuJoCo 4.2.0</code> <code>SO-101</code> digital twin</strong> (<code>0</code> real training frames, <code>0</code> real stem warm-start frames, <code>0</code> real action statistics; the 4 co-trained methods <code>ACT</code>, <code>Diffusion</code>, <code>SADL-JEPA</code>, and <code>v0.5.0</code> train for <code>520</code> steps on identical <code>140</code> simulated 3-task episodes = <code>10</code> few-shot Task-0 Pick-and-Place episodes + <code>65</code> Task-1 Elevation + <code>65</code> Task-2 Push-Align shared-actuator episodes with identical <code>50%</code> Task-0 / <code>50%</code> auxiliary minibatch sampling, while <code>v0.4.0 1-Task</code> trains for <code>520</code> steps on the <code>10</code> Task-0 episodes to isolate Theorem 17.1 shared-actuator pooling) and evaluate zero-shot on real physical <code>lerobot/svla_so101_pickplace</code> dual-webcam footage (which includes a real warm-gray desk and an unseen brown Amazon cardboard box in the side webcam background). Across 5 seeds, <code>v0.5.0</code> stabilizes passive object discovery (<code>(6up+2side)+1..3mt_obj</code> vs <code>(6up+2side)+0..8obj</code> on 10-episode <code>v0.4.0</code>), beats co-trained <code>SADL-JEPA</code> across every regime (Clean <code>27.67%</code> vs <code>17.48%</code> on <code>5/5</code> seeds, Shift <code>25.23%</code> vs <code>23.98%</code>, Overhead Blackout <code>25.10%</code> vs <code>17.29%</code> on <code>5/5</code> seeds), and ranks <strong><code>#1</code> overall across all 5 policies</strong> on Side Webcam Blackout (<code>27.38%</code>, <code>#1</code> on <code>3/5</code> seeds), Simultaneous Dual-Webcam Blackout (<code>27.48% &plusmn; 1.91%</code>, <code>#1</code> on <code>3/5</code> seeds), 5-seed mean non-blackout Real Room-Shift Nuisance (<code>60.39% &plusmn; 20.50%</code>, <code>#1</code> on <code>2/5</code> seeds <code>[11, 23]</code>, tying <code>SADL-JEPA</code> <code>63.76% &plusmn; 11.06%</code> on <code>2/5</code> seeds <code>[37, 71]</code> with <code>v0.4.0</code> <code>72.81%</code> winning <code>1/5</code> seed <code>[53]</code>, vs <code>99.37%</code> <code>ACT</code> and <code>100.00%</code> <code>Diffusion</code>), and Real Blackout Nuisance (<code>52.48% &plusmn; 24.58%</code>, strict lowest on <code>4/5</code> seeds vs <code>79.23%</code> <code>v0.4.0</code> and <code>100.00%</code> baselines). On the paired identical-pose simulated <code>MuJoCo</code> walnut-table/wall/glare swap (<code>sim_table_swap_latent_nuisance_pct</code>), <code>DiffusionPolicy</code> scores <code>88.20% &plusmn; 22.63%</code> vs <code>v0.5.0</code> <code>89.93% &plusmn; 14.39%</code> (hitting the <code>100.0%</code> cap on <code>3/5</code> seeds because <code>primary_clean_keypoint_filter=False</code> on <code>SO-101</code> leaves Camera-0 desk-highlight keypoints unfiltered under full-table RGB shifts), <code>ACT</code> <code>96.63%</code>, <code>v0.4.0</code> <code>99.78%</code>, and <code>SADL-JEPA</code> <code>100.00%</code>. Single-task specialist <code>v0.4.0</code> leads Task-0 Clean (<code>31.16%</code>), Shift (<code>29.29%</code>), and Overhead Blackout mean (<code>26.87%</code> via a <code>40.32%</code> Seed-37 spike while <code>v0.5.0</code> beats <code>v0.4.0</code> on <code>3/5</code> Overhead Blackout seeds at <code>2.83x</code> lower SD), and <code>ACT</code>/<code>Diffusion</code> achieve lower degree MAE across misses (<code>24.25d-27.89d</code> vs <code>v0.5.0</code> <code>27.24d-30.34d</code>). Methodological disclosure (Sections 11.1 &amp; 11.2): <code>v0.4.0</code> and <code>v0.5.0</code> use <code>belief_camera_dropout_prob=0.30</code>, 3-frame (<code>prev+curr+next</code>) windows, and split projector/head LRs (<code>1.8e-2</code>/<code>3.4e-3</code> in 11.1; <code>1.6e-2</code>/<code>4.0e-3</code> in 11.2), whereas <code>SADL-JEPA</code> uses 2-frame transitions (<code>z1.detach()</code>, uniform LR, <code>0%</code> camera-dropout augmentation) on the shared dome/glare-warm-started <code>LocalRetinaContrastNorm</code> stems and <code>ACT</code>/<code>Diffusion</code> train 1-frame <code>ResNet18</code> backbones end-to-end (<code>[0.85, 1.15]</code> WB jitter, <code>0%</code> camera-dropout augmentation); thus blackout gains vs <code>ACT</code>/<code>Diffusion</code>/<code>SADL</code> reflect the combined precision-gated belief + <code>0.30</code> camera-dropout system, whereas <code>v0.5.0</code> vs <code>v0.4.0</code> isolates Theorem 17 under matched settings.
</p>

<table>
  <thead>
    <tr>
      <th>Zero-Shot <code>MuJoCo -&gt; Real SO-101</code> Policy (<i>n = 5</i> seeds, <code>0</code> real train frames)</th>
      <th>Clean Real<br/>(<code>&lt;18d</code> / MAE)</th>
      <th>Real Light + Glare<br/>Shift (<code>&lt;18d</code> / MAE)</th>
      <th>Real Overhead<br/>Blackout (<code>&lt;18d</code> / MAE)</th>
      <th>Real Side<br/>Blackout (<code>&lt;18d</code>)</th>
      <th>Real Dual<br/>Blackout (<code>&lt;18d</code>)</th>
      <th>Real Blackout<br/>Nuisance (&darr;)</th>
    </tr>
  </thead>
  <tbody>
    {s2r15_table_html}
  </tbody>
</table>

<div class="fig">
  <img src="{img_c20}" alt="v1.5.0 Zero-shot MuJoCo Sim to Real physical SO-101 hardware benchmark" />
  <div class="fig-cap"><strong>Figure 13 (<code>v1.5.0</code> / <code>lerobot_policy_jepa_gramreg v0.5.0</code>, <i>n = 5</i> seeds, Theorem 17):</strong> Strict zero-shot <code>MuJoCo 4.2.0 Sim -&gt; Real Physical SO-101</code> dual-webcam hardware validation (<code>0</code> real training frames) across Clean Real, Room Lighting/Glare Shift, Single-Webcam Blackouts, and Simultaneous Dual-Webcam Blackout.</div>
</div>

<h3>11.2 Three-camera (Head + Dual Wrist) uncut 3-task continuous Sim-to-Wild execution</h3>
<p>
Table 7 and Figure 14 evaluate a single unified 3-camera (<code>Head + Left Wrist + Right Wrist</code>) policy trained strictly on a Clean White Digital-Twin Table (<code>80</code> demos/task = <code>2,400</code> transitions; unsupervised 3-camera <code>LocalRetinaContrastNorm</code> stem warm-started on unlabeled white-table frames under generic <code>[0.55, 1.35]</code> white-balance, <code>[0.35, 1.20]</code> exposure, and Gaussian dome jitter, shared identically across <code>SADL-JEPA</code>, <code>v0.4.0 3x</code>, and <code>v0.5.0</code>) across uncut 45-step (<code>15</code> steps/task &times; <code>3</code> tasks across <code>8</code> chains/seed = <code>24</code> task trials/seed, <code>120</code> 3D task trials over 5 seeds) closed-loop episodes (<code>Task 0: Emerald Block -&gt; Task 1: Gold Upright Holder 3D Z -&gt; Task 2: Cyan Target Slot</code>, <code>&lt; 4.0 cm</code> 3D docking; single-task <code>v0.4.0 3x</code> trains three separate single-task models at <code>3 &times; 320 = 960</code> total steps at batch size <code>96</code> vs <code>720</code> steps at batch size <code>128</code> on the single unified <code>1x</code> co-trained policies). Action-blind <code>SADL-JEPA</code> reproduces Theorem 17.3's Clean Digital-Twin Illusion (<code>90.83%</code> per-task / <code>75.00%</code> uncut 3-task chain on Clean White Table, then dropping <code>-35.83 pp</code> to <code>55.00%</code> on White-to-Dark-Wood Table Swap, <code>-40.83 pp</code> to <code>50.00%</code> / <code>7.50%</code> chain on Full <code>Sim-to-Wild</code>, and <code>-74.16 pp</code> to <code>16.67%</code> under <code>Head</code>-Camera Blackout), whereas unified <code>1x</code> <code>v0.5.0</code> auto-discovers exact <code>(3head+7wrist)+7mt_obj=17</code> rank on <code>5/5</code> seeds, retains <code>63.33% -&gt; 62.50%</code> (<code>-0.83 pp</code>) to rank <strong><code>#1</code> overall on White-to-Dark-Wood Table Swap (<code>62.50%</code>, <code>4.10 cm</code> <code>#1</code> error)</strong> and <strong><code>#1</code> overall on Full <code>Sim-to-Wild</code> (<code>59.17%</code>, tied <code>#1</code> <code>4.20 cm</code> error; <code>v0.4 3x</code> leads Full-Wild 3-chain <code>17.50%</code> vs <code>10.00%</code> <code>v0.5 1x</code> and <code>7.50%</code> <code>SADL 1x</code>)</strong>, and lifts <code>Head</code>-Camera Blackout <code>1.90x</code> over <code>SADL-JEPA</code> (<code>31.67%</code> vs <code>16.67%</code>, winning or tying <code>5/5</code> seeds vs <code>SADL</code> and matching <code>3x</code> separate <code>v0.4.0</code> models <code>33.33%</code> with one <code>1x</code> checkpoint).
</p>

<table>
  <thead>
    <tr>
      <th>3-Camera Uncut 3-Task Policy (<i>n = 5</i> seeds)</th>
      <th>Clean White Sim<br/>(Task / 3-Chain)</th>
      <th>White-&gt;Dark Wood<br/>Table Swap (Task / Chain)</th>
      <th>Full <code>Sim-to-Wild</code><br/>(Task / 3-Chain)</th>
      <th><code>Head</code> Blackout +<br/>Wild (Task <code>&lt;4cm</code>)</th>
      <th>Full Wild 3D<br/>Error (&darr;)</th>
    </tr>
  </thead>
  <tbody>
    {mt3_table_html}
  </tbody>
</table>

<div class="fig">
  <img src="{img_c21}" alt="v1.5.0 3-camera Head and Dual Wrist continuous 3-task Sim-to-Wild benchmark" />
  <div class="fig-cap"><strong>Figure 14 (<code>v1.5.0</code> / <code>lerobot_policy_jepa_gramreg v0.5.0</code>, <i>n = 5</i> seeds, Theorem 17):</strong> Three-camera (<code>Head + Left Wrist + Right Wrist</code>) continuous uncut 3-task closed-loop manipulation across Clean White Digital Twin, White-to-Dark-Wood Table Swap, Full <code>Sim-to-Wild</code>, and <code>Head</code>-Camera Blackout.</div>
</div>

<h2>12. Live-target subspace flow, zero-privilege PRAG, and zero-gradient Voronoi edge surgery (v1.6.0, Theorem 18)</h2>
<p>
Three late-December 2026 developments expose complementary trade-offs in latent world-model training and post-training adaptation: <code>JASPER</code> (Karnatak et al., 2026, <code>sentience.run/jasper.pdf</code>) shows that <i>(1 - &tau;)<sup>2</sup></i>-reweighted clean-latent flow matching allows joint encoder-predictor co-adaptation without target EMA collapse, yet applying isotropic <code>SIGReg</code> across all <i>D</i> dimensions preserves table/glare clutter; <code>Res-JEPA</code> (Cai et al., 2026, <code>arXiv:2612.30832</code>) introduces dual observed/predicted residual action grounding (<code>ORAG + PRAG</code>) without reward/value critics, yet ambient residuals absorb high-variance background motion; and <code>Sphere-WM</code> (Muskus, 2026, <code>doi:10.5281/zenodo.25522652</code>) performs zero-gradient latent graph edge removal upon collision, yet ambient latent surprise misfires on harmless room-lighting flashes.
</p>
<p>
<code>jepa-gramreg v1.6.0</code> and <code>lerobot_policy_jepa_gramreg v0.6.0</code> unify all three mechanisms strictly inside <i>U<sub>world</sub></i> (Theorem 18): <code>GramianSubspaceFlowPredictor(live_target_gradients=True)</code> backpropagates clean normalized subspace endpoint errors while stopping gradients inside the noised bridge input <i>x<sub>&tau;</sub> = (1 - &tau;)&varepsilon; + &tau; sg(&Delta;<sub>norm</sub>)</i> and co-trains on unlabelled video via <code>unlabeled_flow_matching_loss</code>; <code>DualResidualActionGrounder</code> enforces <code>ORAG + PRAG</code> inside <i>U<sub>world</sub></i> without target privilege (fixing low-dimensional <code>LayerNorm</code> radial/diagonal scale erasure); and <code>HierarchicalGramianPlanner.sever_edge_on_surprise</code> projects transition innovations onto <i>U<sub>world</sub></i>, severs blocked Voronoi edges, and recomputes GPU tropical min-plus shortest paths in <i>O(&lceil;log<sub>2</sub> V&rceil;)</i> squarings with <code>0</code> gradient updates.
</p>
<p>
Table 8 and Figure 15 summarize the 5-seed RTX 3090 benchmarks. On semi-supervised curved-camera manipulation (<code>128</code> Southern-half action labels + <code>1,440</code> full-table unlabelled video transitions = <code>8.2%</code> labels + <code>91.8%</code> video, online-inferred <code>ProcrustesSubspaceAnchor</code> with <code>update_subspace=True</code> and dedicated <code>cond = -1.0</code> unlabelled flow conditioning), unlabelled video co-training lifts Clean reach from <code>{ba16["gramreg_v15_detached_flow"]["clean_sr_mean"]:.2f}% &plusmn; {ba16["gramreg_v15_detached_flow"]["clean_sr_std"]:.2f}%</code> (<code>v1.5</code> Detached Labels-Only), <code>{ba16["sigreg_live_flow_jasper"]["clean_sr_mean"]:.2f}%</code> (<code>SIGReg + Live Flow</code>), and <code>{ba16["ambient_flow_stopgrad"]["clean_sr_mean"]:.2f}%</code> (<code>Ambient Stop-Grad</code>) to <code>{ba16["gramreg_v15_detached_plus_video"]["clean_sr_mean"]:.2f}% &plusmn; {ba16["gramreg_v15_detached_plus_video"]["clean_sr_std"]:.2f}%</code> (<code>v1.5 + Video</code> Detached), <strong><code>{ba16["gramreg_v16_live_flow_only"]["clean_sr_mean"]:.2f}% &plusmn; {ba16["gramreg_v16_live_flow_only"]["clean_sr_std"]:.2f}%</code></strong> (<code>v1.6</code> Live + Video), and <strong><code>{ba16["gramreg_v16_full_live_prag"]["clean_sr_mean"]:.2f}% &plusmn; {ba16["gramreg_v16_full_live_prag"]["clean_sr_std"]:.2f}%</code> with <code>PRAG</code></strong> (<code>#1</code> Clean SR). Relative to <code>v1.5 + Video</code> Detached (<code>{ba16["gramreg_v15_detached_plus_video"]["sim2wild_sr_mean"]:.2f}%</code> <code>Sim-to-Wild</code>, Action <i>R<sup>2</sup></i> = <code>{ba16["gramreg_v15_detached_plus_video"]["prag_action_r2_mean"]:.3f}</code>), enabling <code>live_target_gradients=True</code> (with late-bridge weight <i>0.25 + 2&tau;<sup>2</sup></i>) lifts zero-shot <code>Sim-to-Wild</code> reach by <code>+9.45 pp</code> to <code>{ba16["gramreg_v16_live_flow_only"]["sim2wild_sr_mean"]:.2f}%</code> (<code>10.7x</code> <code>SIGReg + Live Flow</code>'s <code>{ba16["sigreg_live_flow_jasper"]["sim2wild_sr_mean"]:.2f}%</code>) and Action <i>R<sup>2</sup></i> to <code>{ba16["gramreg_v16_live_flow_only"]["prag_action_r2_mean"]:.3f}</code>, while adding <code>PRAG</code> (with <code>0.12</code> MPC action-consistency scoring) lifts <code>2D</code>-subspace Predicted-Residual Action <i>R<sup>2</sup></i> on <code>5/5</code> seeds over <code>Live-Only</code> and <code>v1.5 + Video</code> to <code>{ba16["gramreg_v16_full_live_prag"]["prag_action_r2_mean"]:.3f}</code> (matching 16D <code>SIGReg + Live Flow</code>'s <code>#1</code> <code>{ba16["sigreg_live_flow_jasper"]["prag_action_r2_mean"]:.3f}</code> while cutting table nuisance <code>1.80x</code> below <code>SIGReg</code> [<code>{ba16["gramreg_v16_full_live_prag"]["nuisance_pct_mean"]:.2f}%</code> vs <code>{ba16["sigreg_live_flow_jasper"]["nuisance_pct_mean"]:.2f}%</code>] and achieving <code>8.37x</code> higher <code>Sim-to-Wild</code> SR [<code>{ba16["gramreg_v16_full_live_prag"]["sim2wild_sr_mean"]:.2f}%</code> vs <code>{ba16["sigreg_live_flow_jasper"]["sim2wild_sr_mean"]:.2f}%</code>]; we disclose transparently that <code>v1.5</code> Labels-Only retains the highest zero-shot <code>Sim-to-Wild</code> mean <code>{ba16["gramreg_v15_detached_flow"]["sim2wild_sr_mean"]:.2f}%</code> and lowest table nuisance <code>{ba16["gramreg_v15_detached_flow"]["nuisance_pct_mean"]:.2f}%</code> because co-training on <code>1,440</code> clean-table videos adapts nonlinear <code>SiLU</code> hidden biases toward the clean training domain). On post-training Slammed-Doorway adaptation (<code>0</code> demonstrations, <code>10x</code>-variance mid-episode lighting flashes, full-buffer <code>window_size=2800</code> <code>infer_controllable_subspace</code>, symmetric zero-oracle <code>max(8*q80_err, 0.35*median_step_sq)</code> calibration), <code>GramReg v1.6</code> Tropical Edge Surgery reaches <strong><code>{bb16["gramreg_v16_tropical_surgery"]["slammed_door_sr_mean"]:.2f}% &plusmn; {bb16["gramreg_v16_tropical_surgery"]["slammed_door_sr_std"]:.2f}%</code></strong> in <code>{bb16["gramreg_v16_tropical_surgery"]["adapt_latency_ms_mean"]:.2f} ms</code> with <strong><code>0</code> gradient steps</strong> and <code>{bb16["gramreg_v16_tropical_surgery"]["false_positive_flash_pct_mean"]:.2f}%</code> flash trigger rate (<code>5.20x</code> lower than <code>Ambient 16D Edge Surgery</code>'s <code>{bb16["ambient_voronoi_surgery"]["false_positive_flash_pct_mean"]:.2f}%</code> on <code>5/5</code> seeds) vs <code>0.00%</code> <code>Static H-JEPA v1.2</code>, <code>0.00%</code> <code>Greedy MPC</code>, <code>{bb16["online_sgd_finetune_10step"]["slammed_door_sr_mean"]:.2f}%</code> 10-step online Adam finetuning (<code>{bb16["online_sgd_finetune_10step"]["mean_grad_steps_per_ep_mean"]:.1f}</code> grad steps/ep, <code>{bb16["online_sgd_finetune_10step"]["adapt_latency_ms_mean"]:.2f} ms</code>, <code>{bb16["online_sgd_finetune_10step"]["false_positive_flash_pct_mean"]:.2f}%</code> flash trigger rate), and <code>{bb16["ambient_voronoi_surgery"]["slammed_door_sr_mean"]:.2f}%</code> <code>Ambient 16D Edge Surgery</code>. Finally, in <code>WayneJin0918/LatentLab</code> PR #3, <code>controllability_kalman_gramreg_loss</code> ranks <code>#1</code> of 8 pure-SSL Anti-Collapse Zoo methods at <code>100.0% &plusmn; 0.0%</code> Animated-Distractor &amp; Clean CEM success (ahead of <code>HA-CALI</code> <code>90.3% &plusmn; 13.8%</code> [which leads <code>idm_r2</code> <code>94.1%</code> vs <code>90.1%</code> and <code>erank</code> <code>4.96</code> vs <code>3.39</code>], <code>DISReg</code> <code>55.6%</code>, <code>Unregularized</code> <code>34.7%</code>, <code>EMA I-JEPA</code> <code>34.7%</code>, <code>SIGReg</code> <code>22.2%</code>, <code>SADL</code> <code>20.8%</code>, and <code>VICReg</code> <code>0.0%</code>), and <code>GramReg-WAM (+PRAG-Steer MPC)</code> ranks <code>#1</code> of 12 models on the 10-task &times; 3-seed 3D MuJoCo <code>LatentBench-Robo v2.0</code> suite in Clean SR (<code>47.9%</code> vs <code>45.2%</code> <code>LeWAM + Noise-Steer</code> and <code>43.9%</code> <code>Flow-Diffusion</code>) and OOD SR (<code>39.6%</code> vs <code>37.9%</code>, trading <code>27.84 ms/step</code> steering latency vs <code>6.32 ms</code> on <code>LeWAM + Noise-Steer</code>, while <code>Flow-Diffusion</code> leads Hard-tier SR <code>36.7%</code> vs <code>31.7%</code>).
</p>

<table>
  <thead>
    <tr>
      <th>Table 8A: Semi-Supervised Flow Method (<i>n = 5</i> seeds, <code>8.2%</code> Labels + <code>91.8%</code> Video)</th>
      <th>Clean Digital-Twin<br/>Reach SR (&uarr;)</th>
      <th>Zero-Shot<br/><code>Sim-to-Wild</code> SR (&uarr;)</th>
      <th>Predicted-Residual<br/>Action <i>R<sup>2</sup></i> (&uarr;)</th>
      <th><code>Sim-to-Wild</code> Table<br/>Nuisance (&darr;)</th>
    </tr>
  </thead>
  <tbody>
    {v16_a_table_html}
  </tbody>
</table>

<table>
  <thead>
    <tr>
      <th>Table 8B: Post-Training Slammed-Doorway Adaptation (<i>n = 5</i> seeds, <code>0</code> Demos)</th>
      <th>Slammed-Door<br/>Reroute SR (&uarr;)</th>
      <th><code>10x</code>-Var Flash<br/>Surgery Rate (&darr;)</th>
      <th>Adaptation Latency<br/>per Collision (&darr;)</th>
      <th>Mean Gradient<br/>Steps / Episode (&darr;)</th>
    </tr>
  </thead>
  <tbody>
    {v16_b_table_html}
  </tbody>
</table>

<div class="fig">
  <img src="{img_c22}" alt="v1.6.0 Live-Target Subspace Flow, Zero-Privilege PRAG, and Zero-Gradient Tropical Voronoi Edge Surgery benchmark" />
  <div class="fig-cap"><strong>Figure 15 (<code>v1.6.0</code> / <code>lerobot_policy_jepa_gramreg v0.6.0</code>, <i>n = 5</i> seeds, Theorem 18):</strong> (A, B) Semi-supervised live-target subspace flow + unlabelled video co-training + zero-privilege <code>ORAG + PRAG</code>; (C, D) zero-gradient tropical Voronoi edge surgery under post-training slammed doorways and <code>10x</code>-variance lighting flashes.</div>
</div>

<h2>13. One-step Markovian PRAG-Reflow, contact-guarded selective quenching, and zero-privilege OGBench / LIBERO-Core 3D / LatentBench-Robo v2.0 validation (v1.7.0, Theorem 19)</h2>
<p>
Our <code>v1.6.0</code> <code>LatentBench-Robo v2.0</code> results exposed two concrete trade-offs: multi-branch Heun ODE action steering cost <code>27.84 ms/step</code> (vs <code>6.32 ms</code> on 1-step <code>LeWAM</code>) and trailed <code>Flow-Diffusion</code> on Hard-tier tasks (<code>31.7%</code> vs <code>36.7%</code>). Theorem 19 identifies the three coupled causes and their fixes in <code>jepa-gramreg v1.7.0</code> and <code>lerobot_policy_jepa_gramreg v0.7.0</code>: (1) heavy autoregressive conditioning on <code>prev_chunk</code> (<i>&gamma; &gt; 0</i>) creates causal confusion on abrupt <code>SE(3)</code> perturbations and door-latch phase switches, cured via <code>72%-75%</code> <code>prev_chunk</code> dropout; (2) bilinear contact impulses <i>&Delta;z<sub>c</sub> &prop; s<sub>ctrl</sub> &otimes; a<sub>t</sub></i> have zero global linear correlation across symmetric contact states and are falsely quenched by linear-only nullspace masks, cured by <code>selective_contact_nullspace_mask</code> testing candidate <i>U<sub>world</sub><sup>&perp;</sup></i> axes against <code>[a_std, center(s_ctrl_std &otimes; a_std)]</code> above a Wachter canonical cutoff on <i>N &ge; 384</i> transitions; and (3) <code>PRAGReflowActionDistiller</code> (<code>enable_prag_reflow_distill=True</code>) couples branch <code>0</code> to persisted deterministic anchor <i>+e<sub>0</sub></i>, selects among antipodal flow teacher branches via <i>U<sub>world</sub></i>-projected <code>PRAG</code> cycle consistency, and switches automatically to <code>100%</code> <code>PRAG</code>-selected teacher supervision on bifurcated states (<code>cos_sim &lt; -0.20</code>) for <i>O(1)</i> 1-step inference.
</p>
<p>
In <code>WayneJin0918/LatentLab</code> PR #3 (commit <code>5cf9754</code>, 10 3D MuJoCo tasks &times; 3 seeds <code>42, 123, 2026</code>), <code>GramReg-WAM (1-Step Reflow)</code> lifts 10-task Clean SR to <strong><code>52.7%</code> (<code>#1</code> of 12)</strong>, lifts Hard-tier SR from <code>31.7%</code> to <strong><code>50.0%</code> (<code>#1</code> of 12</strong> vs <code>36.7%</code> <code>Flow-Diffusion</code> and <code>34.4%</code> <code>LeWAM + Noise-Steer</code>: <code>75.0%</code> <code>panda_pickplace_clutter</code>, <code>66.7%</code> <code>panda_se3_perturb</code>, <code>50.0%</code> <code>panda_stack_2stage</code>, <code>100.0%</code> <code>panda_bifurcate_antonym</code>, <code>72.2%</code> <code>panda_wipe_hazard</code>), cuts step latency <code>3.98x</code> to <strong><code>7.00 ms</code></strong>, and reaches <strong><code>65.0</code> speed-weighted <code>overall</code> (<code>#1</code> of 12</strong>, with <code>GramReg-WAM + PRAG-Steer</code> <code>#2</code> at <code>63.9</code> and <code>#1</code> OOD SR at <strong><code>46.2%</code></strong>, while keeping pure-SSL Anti-Collapse Zoo at <code>100.0% &plusmn; 0.0%</code> <code>#1</code>).
</p>
<p>
Tables 9A and 9B and Figure 16 report 5-seed RTX 3090 evaluations across official <code>OGBench</code> (<code>ogbench==1.2.2</code>, Park et al., 2025, <code>135</code> closed-loop episodes/method/env, zero <code>SAM 3</code> / RGB-D / target-frame privilege) and <code>LIBERO</code>-Core 3D <code>robosuite==1.4.1</code> (Liu et al., 2023, <code>1,800</code> dual-camera <code>84x84</code> transitions/task, <code>60</code> eval episodes/method/task). On <code>visual-cube-single-v0</code>, zero-privilege <code>GramReg v1.7</code> wins <strong><code>#1</code> among all zero-privilege methods</strong> in Clean SR (<code>62.22%</code>, matching the 3D-privileged oracle), Animated PiP Distractor SR (<code>57.78%</code> vs <code>44.44%</code> <code>LeWM</code>), 3D Cube Linear-Probe <i>R<sup>2</sup></i> (<code>94.50%</code> vs <code>86.01%</code> <code>Delta-JEPA</code>), and step latency (<code>2.80 ms</code> on <code>5/5</code> seeds), while under additive dark-pixel <code>Sim-to-Wild</code> RGB offsets (<code>t_c * x_c + [+16, -10, -18]</code>), <code>LeWM</code> leads (<code>33.33%</code> vs <code>8.89%</code> <code>GramReg v1.7</code>) because <code>9x9</code> local log-chromaticity cancels multiplicative diagonal white-balance tints rather than large additive dark-pixel offsets. On 6-subtask <code>visual-scene-v0</code>, <code>GramReg v1.7</code> achieves <strong><code>#1</code> overall 7D Multi-Object Linear-Probe <i>R<sup>2</sup></i> (<code>95.67% &plusmn; 0.74%</code>, beating even the privileged 3D oracle <code>95.10%</code>)</strong> and <strong><code>#1</code> step latency (<code>2.86 ms</code>)</strong>, whereas 4-branch 6-step ODE controllers lead closed-loop sequential 6-subtask completion (<code>24.44%</code> Clean <code>LeWM</code>, <code>28.89%</code> PiP <code>Delta-JEPA</code>) because single-anchor 1-step Reflow accumulates phase-boundary error across 6 sequential sub-task transitions. On <code>LIBERO</code>-Core 3D, <code>JEPAGramRegPolicy v0.7.0</code> wins <strong><code>#1</code> on <code>40%</code> Live Dual-Camera Blackout across all 3 tasks (<code>30.00%</code>, <code>55.00%</code>, <code>50.00%</code>; <code>45.00%</code> 3-task mean vs <code>11.67%</code> <code>Sphere-WM</code>, <code>1.67%</code> <code>SIGReg+Flow</code>, and <code>0.00%</code> <code>DINO-WM</code>)</strong>, wins <strong><code>#1</code> Clean (<code>55.00%</code>) and <code>#1</code> 3-regime average (<code>35.00%</code> vs <code>15.00%</code> <code>DINO-WM</code>)</strong> on <code>2-Stage Cube Stack</code>, wins <strong><code>#1</code> from-scratch Clean (<code>20.00%</code> vs <code>0.00%</code> global-pooled <code>Sphere-WM</code> on <code>5/5</code> seeds, behind ImageNet-142M-pretrained <code>DINO-WM</code> <code>30.00%</code>) and <code>#1</code> 3-regime average (<code>16.67%</code> vs <code>10.00%</code> <code>DINO-WM</code>)</strong> on <code>4-Object PickPlace</code>, and runs in <strong><code>3.85 ms</code></strong> (<code>2.46x</code> faster than <code>DINO-WM</code> <code>9.47 ms</code> and <code>1.41x</code> faster than 8-step <code>SIGReg+Flow</code> <code>5.43 ms</code>; <code>DINO-WM</code> leads Clean/<code>LIBERO-Plus</code> single-object <code>Door</code> <code>80.00%</code> / <code>65.00%</code>, while <code>Sphere-WM</code>'s <code>1.78 ms</code> global-pooled MLP collapses to <code>0.00%</code> on 4-object <code>PickPlace</code> and <code>Stack</code> blackout).
</p>

<table>
  <thead>
    <tr>
      <th>Table 9A: Official <code>OGBench</code> Method (<i>n = 5</i> seeds, <code>135</code> eps/env)</th>
      <th><code>cube-single</code><br/>Clean SR (&uarr;)</th>
      <th><code>cube-single</code><br/>Wild / PiP SR</th>
      <th><code>cube-single</code><br/>3D <i>R<sup>2</sup></i> / Latency</th>
      <th><code>scene-v0</code> (6-Skill)<br/>Clean / Wild / PiP</th>
      <th><code>scene-v0</code><br/>7D <i>R<sup>2</sup></i> / Latency</th>
    </tr>
  </thead>
  <tbody>
    {v17_og_table_html}
  </tbody>
</table>

<table>
  <thead>
    <tr>
      <th>Table 9B: <code>LIBERO</code>-Core 3D Dual-Cam Policy (<i>n = 5</i> seeds, <code>84x84</code>)</th>
      <th>4-Object <code>PickPlace</code><br/>Clean / Plus / <code>40%</code> BO</th>
      <th>Causal Latch <code>Door</code><br/>Clean / Plus / <code>40%</code> BO</th>
      <th>2-Stage Cube <code>Stack</code><br/>Clean / Plus / <code>40%</code> BO</th>
      <th><code>40%</code> Blackout<br/>3-Task Mean (&uarr;)</th>
      <th>Dual-Cam Step<br/>Latency (&darr;)</th>
    </tr>
  </thead>
  <tbody>
    {v17_lb_table_html}
  </tbody>
</table>

<div class="fig">
  <img src="{img_c23}" alt="v1.7.0 and LeRobot v0.7.0 Official OGBench and LIBERO-Core 3D Dual-Camera 1-Step PRAG-Reflow benchmark" />
  <div class="fig-cap"><strong>Figure 16 (<code>v1.7.0</code> / <code>lerobot_policy_jepa_gramreg v0.7.0</code>, <i>n = 5</i> seeds, Theorem 19):</strong> Zero-privilege 1-step <code>PRAG</code>-Reflow and contact-guarded selective nullspace quenching across official <code>OGBench</code> (<code>visual-cube-single-v0</code>, <code>visual-scene-v0</code>) and <code>LIBERO</code>-Core 3D <code>robosuite</code> (<code>4-Object PickPlace</code>, <code>Causal Latch Door</code>, <code>2-Stage Cube Stack</code>).</div>
</div>

<h2>14. Unified Voronoi-subgoal 1-step PRAG-Reflow, task-queried DINOv2 belief filtering, and affine-invariant retina contrast (v1.8.0, Theorem 20)</h2>
<p>
Section 13 exposed two remaining benchmark gaps in <code>v1.7.0</code>: (a) on 6-chore <code>OGBench visual-scene-v0</code> (particularly non-monotone Task 2 where both start and goal share locked buttons <code>[0, 0] -&gt; [0, 0]</code> while requiring unlock, drawer/window closure, and relock) and additive dark-pixel <code>Sim-to-Wild</code> glare (<code>t<sub>c</sub> x<sub>c</sub> + [+16, -10, -18]</code>), terminal-goal 1-step Reflow scored <code>6.67%</code> Clean / <code>0.00%</code> Wild (and <code>8.89%</code> Wild on <code>visual-cube-single-v0</code>); and (b) on <code>LIBERO-Plus</code> camera-extrinsics (<code>+-2.5 mm</code> 3D <code>cam_pos</code>), MuJoCo lighting, and colour-tint shifts, subtracting static Clean pixel templates in <code>v0.7.0</code> dropped 3-task mean SR to <code>5.00%</code> (vs <code>23.33%</code> <code>DINO-WM</code>, which conversely collapsed to <code>0.00%</code> under <code>40%</code> Dual-Camera Blackout and <code>5.00%</code> on <code>2-Stage Stack</code> <code>LIBERO-Plus</code> due to spatial patch-mean pooling).
</p>
<p>
<code>jepa-gramreg v1.8.0</code> and <code>lerobot_policy_jepa_gramreg v0.8.0</code> close both gaps in one architecture (Theorem 20): (1) <code>infer_active_macro_mechanism_subspace</code> extracts the <code>4D</code> shared cross-episode active mechanism axes (buttons, drawer, window) inside <i>U<sub>world</sub> &setminus; U<sub>proprio</sub></i> so <code>HierarchicalPRAGReflowPlanner</code> feeds Voronoi transition-witnessed geodesic subgoals (precomputed <i>O(1)</i> <code>_lookahead_table [V, V]</code> with decaying <code>subgoal_blend</code> and smooth orthogonal mechanism gating) directly into a post-convergence 1-step <code>PRAGReflowActionDistiller</code> trained on multi-horizon hindsight waypoints (<code>sample_hindsight_waypoint_indices</code>); (2) <code>LocalRetinaContrastNorm(affine_invariant=True)</code> replaces raw RGB passthrough and static pixel templates with fused single-pool per-channel Weber center-surround Z-scores plus macro opponent chromaticity, canceling channel-wise affine gains and additive dark-pixel offsets while keeping dead frames at exact <code>0.0</code>; and (3) <code>PretrainedViTGramRegAdapter(..., task_cond_dim=2)</code> extracts normalized task-queried <code>SpatialSoftmaxPool2d</code> target-object spotlights on frozen 142M-image <code>vit_small_patch14_dinov2.lvd142m</code> patch tokens (shared fairly across <code>DINO-WM</code> and <code>v1.8.0</code> via a JIT-frozen <code>float32</code>/TF32 patch extractor) fused with template-free <code>42x42</code> affine sub-pixel keypoints inside directional <code>KalmanWorldBeliefFilter</code>.
</p>
<p>
Tables 10A and 10B and Figure 17 report 5-seed RTX 3090 evaluations (seeds <code>11, 23, 37, 53, 71</code>; <code>135</code> closed-loop episodes/method/env on <code>OGBench</code>; <code>8</code> episodes/seed/regime = <code>120</code> episodes/method/task across <code>3</code> tasks on <code>LIBERO</code>-Core 3D, <code>0</code> evaluation errors across all methods). On <code>OGBench visual-cube-single-v0</code>, <code>GramReg v1.8</code> reaches <code>{v18_cb_rec['clean_sr_pct']['mean']:.2f}%</code> Clean SR, lifts dark-pixel <code>Sim-to-Wild</code> SR to <strong><code>{v18_cb_rec['sim2wild_shift_sr_pct']['mean']:.2f}% &plusmn; {v18_cb_rec['sim2wild_shift_sr_pct']['std']:.2f}%</code></strong>, reaches <code>{v18_cb_rec['pip_distractor_sr_pct']['mean']:.2f}%</code> Animated PiP SR, achieves <code>{v18_cb_rec['object_linear_probe_r2_pct']['mean']:.2f}%</code> 3D Cube <i>R<sup>2</sup></i>, and executes in <code>{v18_cb_rec['step_latency_ms']['median']:.2f} ms</code>. On 6-chore <code>OGBench visual-scene-v0</code>, Voronoi-subgoal 1-step Reflow lifts Clean SR to <strong><code>{v18_sc_rec['clean_sr_pct']['mean']:.2f}% &plusmn; {v18_sc_rec['clean_sr_pct']['std']:.2f}%</code></strong>, <code>Sim-to-Wild</code> SR to <strong><code>{v18_sc_rec['sim2wild_shift_sr_pct']['mean']:.2f}%</code></strong>, and Animated PiP SR to <code>{v18_sc_rec['pip_distractor_sr_pct']['mean']:.2f}%</code> at <strong><code>{v18_sc_rec['object_linear_probe_r2_pct']['mean']:.2f}%</code> 7D Scene <i>R<sup>2</sup></i></strong> and <strong><code>{v18_sc_rec['step_latency_ms']['median']:.2f} ms</code></strong> 1-step latency. On <code>LIBERO</code>-Core 3D, unified <code>JEPAGramRegPolicy v0.8.0</code> reaches <strong><code>{v18_cl_m:.2f}%</code> Clean 3-task mean</strong>, lifts <code>LIBERO-Plus</code> 3-task mean SR to <strong><code>{v18_pl_m:.2f}%</code></strong> (vs <code>{dino_pl_m:.2f}%</code> <code>DINO-WM</code> and <code>{v18_lb_means['gramreg_v17_lerobot_v07'][1]:.2f}%</code> <code>v0.7.0</code>), and retains <strong><code>{v18_bo_m:.2f}%</code> under <code>40%</code> Dual-Camera Blackout</strong> (vs <code>{dino_bo_m:.2f}%</code> <code>DINO-WM</code>) at <code>{v18_lat_m:.2f} ms</code> dual-camera latency (vs <code>{dino_lat_m:.2f} ms</code> <code>DINO-WM</code> on the shared JIT-frozen TF32 <code>DINOv2</code> backbone).
</p>

<table>
  <thead>
    <tr>
      <th>Table 10A: Unified <code>v1.8.0</code> Official <code>OGBench</code> (<i>n = 5</i> seeds, <code>135</code> eps/env)</th>
      <th><code>cube-single</code><br/>Clean / Wild / PiP</th>
      <th><code>cube-single</code><br/>3D <i>R<sup>2</sup></i> / Latency</th>
      <th><code>scene-v0</code> (6-Chore)<br/>Clean SR (&uarr;)</th>
      <th><code>scene-v0</code><br/>Wild / PiP SR</th>
      <th><code>scene-v0</code><br/>7D <i>R<sup>2</sup></i> / Latency</th>
    </tr>
  </thead>
  <tbody>
    {v18_og_table_html}
  </tbody>
</table>

<table>
  <thead>
    <tr>
      <th>Table 10B: Unified <code>v1.8.0</code> <code>LIBERO</code>-Core 3D (<i>n = 5</i> seeds, <code>120</code> eps/task)</th>
      <th>4-Obj <code>PickPlace</code><br/>Cln / Plus / BO</th>
      <th>Causal <code>Door</code><br/>Cln / Plus / BO</th>
      <th>2-Stage <code>Stack</code><br/>Cln / Plus / BO</th>
      <th>3-Task Mean<br/><code>Plus</code> / <code>40%</code> BO</th>
      <th>Dual-Cam<br/>Latency</th>
    </tr>
  </thead>
  <tbody>
    {v18_lb_table_html}
  </tbody>
</table>

<div class="fig">
  <img src="{img_c24}" alt="v1.8.0 and LeRobot v0.8.0 Unified Voronoi-Subgoal 1-Step Reflow OGBench and Task-Queried DINOv2-Belief LIBERO-Core 3D benchmark" />
  <div class="fig-cap"><strong>Figure 17 (<code>v1.8.0</code> / <code>lerobot_policy_jepa_gramreg v0.8.0</code>, <i>n = 5</i> seeds, Theorem 20):</strong> Unified Voronoi-subgoal 1-step <code>PRAG</code>-Reflow + affine-invariant retina contrast on official <code>OGBench</code> and task-queried <code>DINOv2</code> spotlight + precision-gated dual-camera belief filtering on <code>LIBERO</code>-Core 3D.</div>
</div>

<h2>15. Closing all three remaining columns: unsupervised causal spatial pre-gating, second-order spatial orientation moments, and live-passthrough ResNet cross-attention (v1.9.0 / LeRobot v0.9.0, Theorem 21)</h2>
<p>
Across Sections 10 through 14, three sub-columns remained below <code>#1</code>: (1) on 6-chore <code>OGBench visual-scene-v0</code> Animated Corner-TV (<code>pip_distractor_sr_pct</code>), 6-step <code>LeWorldModel</code> led single-branch <code>v1.8.0</code> (<code>26.67%</code> vs <code>15.56%</code>) because high-contrast random top-banner static and periodic bottom-right corner flashes hijacked Winner-Take-All <code>SpatialSoftmaxPool2d</code> argmaxes prior to linear <i>U<sub>world</sub></i> projection; (2) on single-object <code>LIBERO Causal Door</code>, <code>SPHERE-JEPA</code> (<code>72.50%</code> Clean) and <code>DINO-WM</code> (<code>70.00%</code> Clean / <code>72.50%</code> <code>LIBERO-Plus</code>) led <code>v1.8.0</code> (<code>57.50%</code> / <code>60.00%</code>) because first-order keypoint centroids alias handle lever rotation, <code>+-2 px</code> training shift jitter exceeded the <code>15 mm</code> handle grasp tolerance, and the <code>v1.8.0</code> benchmark controller sliced unconditional ViT heads instead of reading <code>PretrainedViTGramRegAdapter.last_task_attn</code>; and (3) on real physical <code>SO-101</code> Clean Studio dual-webcam footage (<code>lerobot/svla_so101_pickplace</code>), end-to-end <code>ResNet18</code> Transformer <code>ACTPolicy</code> led tiny <code>32-&gt;48-&gt;64</code> 3-layer-CNN <code>v0.4.0</code> (<code>87.11%-88.07%</code> vs <code>77.03%</code> sub-<code>8 deg</code> precision) due to fine stereo spatial resolution, damped prior clean-frame lag, and pooled MLP chunk bottlenecks.
</p>
<p>
<code>jepa-gramreg v1.9.0</code> and <code>lerobot_policy_jepa_gramreg v0.9.0</code> resolve all three root causes (Theorem 21 plus empirical causal pixel pre-gating): (1) empirical <code>fit_unsupervised_causal_spatial_mask</code> regresses per-pixel temporal change <i>||I<sub>t+k</sub> - I<sub>t</sub>||<sub>2</sub></i> onto <code>[1, prop_norm, prop_norm^2, actions_flat]</code> strictly on the observed 50%-TV training stream with degrees-of-freedom Adjusted-<i>R<sup>2</sup></i> scaling (<code>0</code> clean reference pairs, <code>0</code> coordinate priors) to suppress non-causal flicker before <code>SpatialSoftmaxPool2d</code>, paired with <code>TrimmedIQRChannelNorm</code>, closed-loop <code>compute_mechanism_guided_subgoal</code> (Theorem 21.1a), and 5-step 4-branch stochastic <code>PRAG</code>-consensus flow; (2) <code>SpatialSoftmaxPool2d(include_second_moments=True)</code> and <code>PretrainedViTGramRegAdapter(include_second_moments=True)</code> append centered second-order spatial covariance moments <i>(VarX, VarY, CovXY)</i> (Theorem 21.2) and expose <code>last_task_attn</code>, while the unified zero-privilege <code>LIBERO</code> controller uses sub-pixel jitter, routes constant-token tasks (<code>std(tok) &le; 10<sup>-3</sup></code>) to FiLM-modulated sharp spotlight heads vs <code>last_task_attn</code> on multi-target tasks, and auto-selects <code>chunk_head_type="cross_attention"</code> (<code>_CrossAttentionActionChunkHead</code>) vs 1-step <code>PRAGReflowActionDistiller</code> via pre-step-0 conditional action k-NN dispersion around <code>U_world</code> nearest neighbors (<code>disp &le; 0.055 -&gt; cross_attention</code>; <code>disp &gt; 0.055 -&gt; reflow_1step</code>); and (3) <code>JEPAGramRegConfig(vision_backbone="spotlight_resnet", belief_live_passthrough_gate=0.85, chunk_head_type="cross_attention", selective_bilinear_nullspace_quench=True)</code> + closed-form <code>float64</code> SPD ridge <code>calibrate_auxiliary_surrogate_heads</code> fuses multi-scale residual spatial spotlights with zero clean-frame lag (Theorem 21.3) while preserving precision-gated single- and dual-camera blackout coasting.
</p>
<p>
Tables 11A, 11B, and 11C and Figures 18 and 19 report 5-seed RTX 3090 evaluations (seeds <code>11, 23, 37, 53, 71</code>, <code>0</code> errors across all suites). On 6-chore <code>OGBench visual-scene-v0</code>, <code>GramReg v1.9</code> cuts Corner-TV keypoint drift from <code>14.7%-497%</code> to <code>2.0%-3.3%</code> and wins <strong><code>#1</code> across all 3 columns</strong> (even above the 3D-privileged oracle): <strong><code>{v19_sc_rec['pip_distractor_sr_pct']['mean']:.2f}% &plusmn; {v19_sc_rec['pip_distractor_sr_pct']['std']:.2f}%</code> Animated Corner-TV</strong> (vs <code>26.67%</code> <code>LeWM</code> and <code>24.44%</code> 3D Oracle), <strong><code>{v19_sc_rec['clean_sr_pct']['mean']:.2f}%</code> Clean</strong> (vs <code>28.89%</code> 3D Oracle and <code>20.00%</code> <code>LeWM</code>), and <strong><code>{v19_sc_rec['sim2wild_shift_sr_pct']['mean']:.2f}%</code> <code>Sim-to-Wild</code></strong> (<code>5.25x</code> <code>LeWM</code> <code>8.89%</code>, <code>{v19_sc_rec['object_linear_probe_r2_pct']['mean']:.2f}%</code> 7D <i>R<sup>2</sup></i>, <code>{v19_sc_rec['step_latency_ms']['median']:.2f} ms</code>), while sweeping all 3 columns on <code>visual-cube-single-v0</code> (<strong><code>{v19_cb_rec['clean_sr_pct']['mean']:.2f}%</code> / <code>{v19_cb_rec['sim2wild_shift_sr_pct']['mean']:.2f}%</code> / <code>{v19_cb_rec['pip_distractor_sr_pct']['mean']:.2f}%</code></strong>). On <code>LIBERO</code>-Core 3D, <code>JEPAGramRegPolicy v0.9.0</code> lifts single-object <code>Causal Door</code> to <strong><code>{v19_dr_rec['clean_sr_pct']['mean']:.2f}%</code> Clean (<code>#1</code>)</strong>, <strong><code>{v19_dr_rec['libero_plus_shift_sr_pct']['mean']:.2f}%</code> <code>LIBERO-Plus</code> (<code>#1</code>)</strong>, and <strong><code>{v19_dr_rec['blackout_40pct_sr_pct']['mean']:.2f}%</code> Blackout (<code>#1</code>)</strong> (vs <code>72.50% / 17.50% / 20.00%</code> <code>Sphere-WM</code> and <code>70.00% / 72.50% / 0.00%</code> <code>DINO-WM</code>), retains <code>#1</code> on <code>4-Object PickPlace</code> (<code>30.00% / 20.00% / 40.00%</code>), lifts unified <code>DINOv2</code> <code>2-Stage Stack</code> to <code>52.50% / 50.00% (#1) / 52.50%</code> (disclosing transparently that template-conv <code>v0.7.0</code> scores higher on single-task <code>Stack</code> Clean/Blackout <code>82.50% / 67.50%</code> while dropping to <code>2.50%</code> on <code>LIBERO-Plus</code>), and sweeps <strong><code>#1</code> across all 3 suite averages: <code>{v19_cl_m:.2f}%</code> Clean, <code>{v19_pl_m:.2f}%</code> <code>LIBERO-Plus</code> (<code>2.0x</code> <code>DINO-WM</code>), and <code>{v19_bo_m:.2f}%</code> <code>40%</code> Blackout</strong> (<code>{v19_lat_m:.2f} ms</code> mean of task medians). On real physical <code>SO-101</code> dual-webcam recordings (<code>28,880</code> test chunks, exact <code>0.0</code> Hub bundle reload diff), <code>JEPAGramRegPolicy v0.9.0</code> wins <strong><code>#1</code> across all 7 columns on <code>5/5</code> seeds</strong>: <strong><code>{so19_cl_p['mean']:.2f}% &plusmn; {so19_cl_p['std']:.2f}%</code> (<code>{so19_cl_m['mean']:.2f} deg</code> MAE) Clean Studio</strong> (vs <code>87.11%</code> / <code>4.54 deg</code> re-run and <code>88.07%</code> / <code>4.41 deg</code> cached official <code>ACTPolicy</code>), <strong><code>{so19_sh_p['mean']:.2f}%</code> Room-Shift</strong> (vs <code>24.92%</code> <code>ACT</code>), <strong><code>92.87%</code> Overhead Blackout</strong>, <strong><code>73.43%</code> Side Blackout</strong>, <strong><code>{so19_du_p['mean']:.2f}%</code> Dual Blackout</strong>, <strong><code>3.04%</code> Room-Shift Nuisance</strong>, and <strong><code>{so19_bo_n['mean']:.2f}%</code> Blackout Nuisance</strong> (<code>91.51%</code> 5-regime grand mean vs <code>30.83%</code> <code>ACTPolicy</code>, trading <code>23.72 ms</code> / <code>42.2 Hz</code> dual-ResNet belief latency vs <code>13.50 ms</code> on <code>ACTPolicy</code>).
</p>

<table>
  <thead>
    <tr>
      <th>Table 11A: Complete <code>v1.9.0</code> Official <code>OGBench</code> (<i>n = 5</i> seeds, <code>135</code> eps/env)</th>
      <th><code>cube-single</code><br/>Clean / Wild / PiP</th>
      <th><code>cube-single</code><br/>3D <i>R<sup>2</sup></i> / Latency</th>
      <th><code>scene-v0</code> (6-Chore)<br/>Clean / Wild SR</th>
      <th><code>scene-v0</code> Corner-TV<br/><code>pip_distractor</code> (&uarr;)</th>
      <th><code>scene-v0</code><br/>7D <i>R<sup>2</sup></i> / Latency</th>
    </tr>
  </thead>
  <tbody>
    {v19_og_table_html}
  </tbody>
</table>

<table>
  <thead>
    <tr>
      <th>Table 11B: Complete <code>v1.9.0</code> <code>LIBERO</code>-Core 3D (<i>n = 5</i> seeds, <code>120</code> eps/task)</th>
      <th>4-Obj <code>PickPlace</code><br/>Cln / Plus / BO</th>
      <th>Causal <code>Door</code><br/>Cln / Plus / BO</th>
      <th>2-Stage <code>Stack</code><br/>Cln / Plus / BO</th>
      <th>3-Task Suite Mean<br/>Cln / <code>Plus</code> / BO</th>
      <th>Dual-Cam<br/>Latency</th>
    </tr>
  </thead>
  <tbody>
    {v19_lb_table_html}
  </tbody>
</table>

<table>
  <thead>
    <tr>
      <th>Table 11C: Complete <code>v0.9.0</code> Real Physical <code>SO-101</code> (<i>n = 5</i> seeds, <code>11,939</code> frames)</th>
      <th>Clean Studio<br/>(<code>&lt;8d</code> / MAE)</th>
      <th>Room Light + Glare<br/>Shift (<code>&lt;8d</code> / MAE)</th>
      <th>Overhead Webcam<br/>Blackout (<code>&lt;8d</code> / MAE)</th>
      <th>Side Webcam<br/>Blackout (<code>&lt;8d</code> / MAE)</th>
      <th>Dual-Webcam<br/>Blackout (<code>&lt;8d</code> / MAE)</th>
      <th>Blackout<br/>Nuisance (&darr;)</th>
    </tr>
  </thead>
  <tbody>
    {v19_so_table_html}
  </tbody>
</table>

<div class="fig">
  <img src="{img_c25}" alt="v1.9.0 and LeRobot v0.9.0 Complete OGBench and LIBERO-Core 3D Column Sweep" />
  <div class="fig-cap"><strong>Figure 18 (<code>v1.9.0</code> / <code>lerobot_policy_jepa_gramreg v0.9.0</code>, <i>n = 5</i> seeds, Theorem 21):</strong> Complete column sweep across official 6-chore <code>OGBench visual-scene-v0</code> (including Animated Corner-TV) and <code>LIBERO</code>-Core 3D (including single-object <code>Causal Door</code> and all 3 suite averages).</div>
</div>

<div class="fig">
  <img src="{img_c25b}" alt="LeRobot v0.9.0 Real Physical SO-101 Dual-Webcam Complete 7-Column Sweep" />
  <div class="fig-cap"><strong>Figure 19 (<code>lerobot_policy_jepa_gramreg v0.9.0</code>, <i>n = 5</i> seeds, Theorem 21):</strong> Real physical <code>SO-101</code> 6-DoF dual-webcam complete sweep (<code>lerobot/svla_so101_pickplace</code>), reaching <code>98.30%</code> Clean Studio sub-<code>8 deg</code> precision while retaining <code>91.51%</code> 5-regime grand mean across lighting shifts and USB webcam blackouts.</div>
</div>

<h2>16. Limitations and residual scope</h2>
<ol>
  <li><strong>Small-sample 14-DoF bimanual <code>ALOHA</code> covariance variance:</strong> On 10-episode <code>lerobot/aloha_sim_insertion_human_image</code>, empirical <code>24x24</code> covariance noise leaves <code>v0.9.0</code> <code>2.6 pp</code> behind unquenched <code>Spotlight + SIGReg + IDM</code> on 1-step Top-1 retrieval (<code>22.8%</code> vs <code>25.4%</code>) while achieving lower background nuisance (<code>7.6%</code> vs <code>9.4%</code>); live closed-loop bimanual <code>gym-aloha</code> / ViperX hardware execution remains future work beyond our single-arm 6-DoF physical <code>SO-101</code> and live 3D <code>MuJoCo 4.2.0</code> 6-DoF evaluations.</li>
  <li><strong>Crowded 4-object bin-picking ceiling at <code>84x84</code> &amp; dual-backbone compute trade-offs:</strong> While <code>v1.9.0</code> / <code>v0.9.0</code> ranks <code>#1</code> across all 6 official <code>OGBench</code> columns (<code>42.22% / 46.67% / 42.22%</code> on 6-chore <code>visual-scene-v0</code> and <code>68.89% / 66.67% / 71.11%</code> on <code>visual-cube-single-v0</code>) and all 3 <code>LIBERO</code>-Core 3D 3-task suite averages (<code>55.00% / 50.00% / 56.67%</code>, plus <code>82.50% / 80.00% / 77.50%</code> on <code>Causal Door</code>), absolute success on crowded 4-object <code>PickPlace</code> under simultaneous camera-extrinsics and lighting shifts remains <code>20.00%</code> at <code>84x84</code> resolution without wrist-mounted depth triangulation, single-task conv-only <code>v0.7.0</code> scores higher on Clean/Blackout <code>2-Stage Stack</code> (<code>82.50% / 67.50%</code> vs <code>52.50% / 52.50%</code> while dropping to <code>2.50%</code> on <code>LIBERO-Plus</code> vs <code>50.00%</code> on unified <code>v0.9.0</code>), and dual-backbone <code>ResNet18</code> + belief filtering on <code>SO-101</code> runs at <code>23.72 ms</code> (<code>42.2 Hz</code>) vs <code>13.50 ms</code> on <code>ACTPolicy</code>.</li>
  <li><strong>Held-out real hardware video trajectories &amp; zero-shot kinematic gap vs live physical servo grasping:</strong> Sections 10.1, 11.1, and 15 evaluate in-domain (<code>98.30%</code> Clean / <code>91.51%</code> 5-regime <code>&lt; 8 deg</code>) and zero-shot simulated-to-real physical <code>SO-101</code> dual-webcam recordings (<code>lerobot/svla_so101_pickplace</code>) alongside a live dual-USB-webcam dry-run inference script; measuring end-to-end physical grasp completion rates on live actuated servos across novel objects requires physical benchtop trials. Finally, our 21 Lean 4.36.0 theorems verify exact algebraic, spectral, Hadamard-bilinear, orientation-moment, graph-cut, parallelogram-regret, clean-flow equivalence, affine-contrast, and posterior-precision properties rather than global convergence of non-convex neural network training under AdamW.</li>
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
  <li>Jin, W. (2026). LatentLab &amp; LatentBench-Robo v2.0: 16-Method Anti-Collapse Zoo and 4-Lock Fair Comparison Suite for JEPA World Models. Open-Source Repository, <code>github.com/WayneJin0918/LatentLab</code>.</li>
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
  <li>Liu, B., Zhu, Y., Gao, C., Feng, Y., Liu, Q., Zhu, Y., &amp; Stone, P. (2023). LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. <i>NeurIPS 2023</i> (arXiv:2306.03310).</li>
  <li>Liu, X., Gong, C., &amp; Liu, Q. (2023). Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. <i>ICLR 2023</i> (arXiv:2209.03003).</li>
  <li>Lv, K., Fan, H., &amp; Dong, X.-P. (2026). LeShell: Planning on the Gaussian Shell of LeWorldModel. Preprint, arXiv:2612.27309.</li>
  <li>Ma, J.-H., Hu, Q.-B., Qin, Y.-R., et al., &amp; Zhang, R.-M. (2026). Decoupled Latent Dynamics for Reconstruction-Free World Models (DeWM). Preprint, arXiv:2612.28582.</li>
  <li>Maes, L., Le Lidec, Q., Scieur, D., LeCun, Y., &amp; Balestriero, R. (2026). LeWorldModel &amp; stable-worldmodel. Preprints, arXiv:2603.19312 &amp; arXiv:2605.21800.</li>
  <li>Marchenko, V. A., &amp; Pastur, L. A. (1967). Distribution of Eigenvalues for Some Sets of Random Matrices. <i>Matematicheskii Sbornik</i>, 72(4), 507-536.</li>
  <li>Nam, H., Le Lidec, Q., Maes, L., LeCun, Y., &amp; Balestriero, R. (2026). Causal-JEPA: Learning World Models through Object-Level Latent Masking. Preprint, arXiv:2602.11389.</li>
  <li>Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., et al., &amp; Bojanowski, P. (2024). DINOv2: Learning Robust Visual Features without Supervision. <i>TMLR 2024</i> (arXiv:2304.07193).</li>
  <li>Oved, T., &amp; Wolf, L. (2026). Short Hops, Long Plans: Training-Free Long-Horizon Planning with JEPA World Models. Preprint, arXiv:2612.11606.</li>
  <li>Park, S., Frans, K., Eysenbach, B., &amp; Levine, S. (2025). OGBench: Benchmarking Offline Goal-Conditioned RL. <i>ICLR 2025</i> (arXiv:2410.20092).</li>
  <li>Pathak, D., Agrawal, P., Efros, A. A., &amp; Darrell, T. (2017). Curiosity-driven Exploration by Self-supervised Prediction. <i>ICML 2017</i> (arXiv:1705.05363).</li>
  <li>Ren, M., Wang, Y., Hoang, C., Kuang, Y., &amp; LeCun, Y. (2026). The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps (Slow SVReg). Preprint, arXiv:2611.35007.</li>
  <li>Schonemann, P. H. (1966). A Generalized Solution of the Orthogonal Procrustes Problem. <i>Psychometrika</i>, 31(1), 1-10.</li>
  <li>Shen, H., Liu, X., Jiang, Y., et al., &amp; Tao, Q. (2026). LiND-JEPA: Structured Linear-Nonlinear Dynamics for Latent World Models. Preprint, arXiv:2611.40543.</li>
  <li>Sobal, V., LeCun, Y., Ballas, N., et al. (2025). PLDM: Planning with Latent Dynamics Models (arXiv:2502.14819); and Terver, B., Yang, T.-Y., Ponce, J., Bardes, A., &amp; LeCun, Y. (2025). jepa-wms (arXiv:2512.24497).</li>
  <li>Sun, J., Feng, Y., Liu, M., Xu, H., Ye, L., Han, Z., Bai, H., Zhang, Y., Zhao, H., &amp; Zhang, G. (2026). SADL: On the Demand-Supply Geometry of Representation Collapse (<i>ICLR 2027</i>, arXiv:2611.21596); and Sun, J., et al. (2026). INTACT / INTACT-Zero: Interaction-Aware Latent World-Action Modeling (arXiv:2607.26056; <code>roboparty.github.io/INTACT-Zero</code>).</li>
  <li>Tassa, Y., Doron, Y., Muldal, A., Erez, T., Li, Y., et al., &amp; Riedmiller, M. (2018). DeepMind Control Suite. Technical Report, arXiv:1801.00690.</li>
  <li>Terver, B., Balestriero, R., Dervishi, M., Fan, D., Garrido, Q., et al., LeCun, Y., &amp; Bar, A. (2026). EB-JEPA: A Lightweight Library for Energy-Based JEPAs. Preprint, arXiv:2602.03604.</li>
  <li>Tian, H., Wen, C.-Y., &amp; Li, S. (2026). Round-Trip Check for Latent World Models. Preprint, arXiv:2611.27124.</li>
  <li>Toso, L. F., LeCun, Y., Anderson, J., &amp; Bounou, O. (2026). Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models. Preprint, arXiv:2610.07540.</li>
  <li>Wachter, K. W. (1980). The Limiting Empirical Measure of Multiple Discriminant Ratios. <i>Annals of Statistics</i>, 8(5), 937-957.</li>
  <li>Wen, X., Ma, J.-H., Liu, W.-X., &amp; Zhang, R.-M. (2026). CoWM: Budget-Adaptive Latent Planning with Action-Coherent World Model. Preprint, arXiv:2612.28519.</li>
  <li>Xu, T.-C., Zhong, Y., Zhao, W.-B., &amp; Wang, Z.-C. (2026). Inertial-JEPA: Efficient Object-Centric World Modeling Based on Inertial Residuals. Preprint, arXiv:2612.26477.</li>
  <li>Karnatak, A., Parmar, A., &amp; Maurya, A. (2026). JASPER (Sentience Inc. Preprint, <code>sentience.run/jasper.pdf</code>); Cai, Y., et al. (2026). Res-JEPA: Dual Observed and Predicted Residual Action Grounding for World Models (arXiv:2612.30832); and Muskus, W. (2026). Sphere-WM: Zero-Gradient Topological World-Model Adaptation on the Hypersphere (Zenodo DOI: <code>10.5281/zenodo.25522652</code>, <code>github.com/William-muskus/sphere-wm</code>).</li>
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
        html_path = Path(td) / "paper2_v16.html"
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
