"""Deterministic arXiv LaTeX Source Bundle Builder (`jepa-gramreg v1.9.0`).

Generates a flat-root `.zip` archive (`docs/papers/Boissiere_2026_Kalman_JEPA_arXiv_Source.zip`)
containing `main.tex` (standard TeX Live 2025/2026 `article` class with zero external `.sty` files
and inline `thebibliography` so arXiv's server requires no BibTeX `.bbl` step) plus all 19 PNG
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
    v15_s2r = _load_json("v15_sim2real_so101_results.json")
    v15_mt3 = _load_json("v15_multitask_3cam_sim2wild_results.json")
    v16 = _load_json("v16_live_flow_prag_and_surgery_results.json")
    v17 = _load_json("v17_ogbench_and_libero_results.json")
    v18 = _load_json("v18_unified_ogbench_and_libero_results.json")
    v19 = _load_json("v19_complete_column_sweep_results.json")
    v19_so = _load_json("v19_real_so101_complete_sweep_results.json")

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

    s2r_reg = v15_s2r["regimes"]
    methods_15_s2r = [
        ("act_official", "Official \\texttt{ACTPolicy} (3T Sim)"),
        ("diffusion_official", "Official \\texttt{DiffusionPolicy} (3T Sim)"),
        ("sadl_jepa", "\\texttt{SADL-JEPA} + Flow (3T Sim)"),
        ("jepa_gramreg_v04_single", "\\texttt{JEPAGramReg v0.4} (1T Sim)"),
        ("jepa_gramreg_v05_sim2wild", "\\textbf{\\texttt{JEPAGramReg v0.5} (3T Sim2Wild)}"),
    ]
    s2r15_tex_rows = []
    for mk, mlabel in methods_15_s2r:
        is_ours = mk == "jepa_gramreg_v05_sim2wild"
        cl_p = s2r_reg["clean_real_so101_zeroshot"]["precision_sub_18deg_pct"][mk]["mean"]
        cl_m = s2r_reg["clean_real_so101_zeroshot"]["joint_mae_deg"][mk]["mean"]
        sh_p = s2r_reg["real_wild_lighting_glare_shift"]["precision_sub_18deg_pct"][mk]["mean"]
        sh_m = s2r_reg["real_wild_lighting_glare_shift"]["joint_mae_deg"][mk]["mean"]
        up_p = s2r_reg["real_up_webcam_blackout"]["precision_sub_18deg_pct"][mk]["mean"]
        sd_p = s2r_reg["real_side_webcam_blackout"]["precision_sub_18deg_pct"][mk]["mean"]
        du_p = s2r_reg["real_dual_webcam_blackout"]["precision_sub_18deg_pct"][mk]["mean"]
        nu_b = v15_s2r["real_blackout_latent_nuisance_pct"][mk]["mean"]
        cells = [
            f"{cl_p:.1f}\\% ({cl_m:.1f}d)",
            f"{sh_p:.1f}\\% ({sh_m:.1f}d)",
            f"{up_p:.1f}\\%",
            f"{sd_p:.1f}\\%",
            f"{du_p:.1f}\\%",
            f"{nu_b:.1f}\\%",
        ]
        if is_ours:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        s2r15_tex_rows.append(f"{mlabel} & " + " & ".join(cells) + r" \\")
    s2r15_tex_body = "\n".join(s2r15_tex_rows)

    mt3_reg = v15_mt3["regimes"]
    methods_15_mt3 = [
        ("act_cotrained", "Official \\texttt{ACTPolicy} ($1\\times$)"),
        ("diffusion_cotrained", "Official \\texttt{DiffusionPolicy} ($1\\times$)"),
        ("sadl_cotrained", "\\texttt{SADL-JEPA} + Flow ($1\\times$)"),
        ("jepa_gramreg_v04_singletask_3x", "\\texttt{JEPAGramReg v0.4} ($3\\times$ 1T)"),
        ("jepa_gramreg_v05_cotrained", "\\textbf{\\texttt{JEPAGramReg v0.5} ($1\\times$ Co-Train)}"),
    ]
    mt3_tex_rows = []
    for mk, mlabel in methods_15_mt3:
        is_ours = mk == "jepa_gramreg_v05_cotrained"
        cl_t = mt3_reg["clean_white_digital_twin"]["per_task_dock_success_pct"][mk]["mean"]
        cl_c = mt3_reg["clean_white_digital_twin"]["uncut_3task_chain_success_pct"][mk]["mean"]
        sw_t = mt3_reg["table_and_backdrop_color_swap"]["per_task_dock_success_pct"][mk]["mean"]
        fw_t = mt3_reg["full_sim_to_wild"]["per_task_dock_success_pct"][mk]["mean"]
        fw_c = mt3_reg["full_sim_to_wild"]["uncut_3task_chain_success_pct"][mk]["mean"]
        hb_t = mt3_reg["head_cam_blackout_sim2wild"]["per_task_dock_success_pct"][mk]["mean"]
        fw_e = mt3_reg["full_sim_to_wild"]["terminal_3d_error_cm"][mk]["mean"]
        cells = [
            f"{cl_t:.1f}\\% / {cl_c:.1f}\\%",
            f"{sw_t:.1f}\\%",
            f"{fw_t:.1f}\\% / {fw_c:.1f}\\%",
            f"{hb_t:.1f}\\%",
            f"{fw_e:.2f}cm",
        ]
        if is_ours:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        mt3_tex_rows.append(f"{mlabel} & " + " & ".join(cells) + r" \\")
    mt3_tex_body = "\n".join(mt3_tex_rows)

    ba16 = v16["bench_a_summary"]
    bb16 = v16["bench_b_summary"]
    v16a_tex_rows = []
    for mk, mlabel in (
        ("ambient_flow_stopgrad", "Ambient 16D Flow (Stop-Grad)"),
        ("sigreg_live_flow_jasper", "\\texttt{SIGReg} + Live Flow (\\texttt{JASPER}-style)"),
        ("gramreg_v15_detached_flow", "\\texttt{GramReg v1.5} (Detached, Labels Only)"),
        ("gramreg_v15_detached_plus_video", "\\texttt{GramReg v1.5} + Video (Detached)"),
        ("gramreg_v16_live_flow_only", "\\textbf{\\texttt{GramReg v1.6} (Live + Video)}"),
        ("gramreg_v16_full_live_prag", "\\textbf{\\texttt{GramReg v1.6} (Live + Video + PRAG)}"),
    ):
        is_ours = mk in ("gramreg_v16_live_flow_only", "gramreg_v16_full_live_prag")
        r = ba16[mk]
        cells = [
            f"{r['clean_sr_mean']:.1f}\\% $\\pm$ {r['clean_sr_std']:.1f}\\%",
            f"{r['sim2wild_sr_mean']:.1f}\\%",
            f"{r['prag_action_r2_mean']:.3f}",
            f"{r['nuisance_pct_mean']:.1f}\\%",
        ]
        if is_ours:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        v16a_tex_rows.append(f"{mlabel} & " + " & ".join(cells) + r" \\")
    v16a_tex_body = "\n".join(v16a_tex_rows)

    v16b_tex_rows = []
    for mk, mlabel in (
        ("greedy_subspace_mpc", "Greedy \\texttt{U\\_world} MPC"),
        ("online_sgd_finetune_10step", "Online 10-Step Adam Finetune"),
        ("ambient_voronoi_surgery", "Ambient 16D Edge Surgery"),
        ("static_hjepa_v12", "Static \\texttt{H-JEPA v1.2} Voronoi"),
        ("gramreg_v16_tropical_surgery", "\\textbf{\\texttt{GramReg v1.6} Tropical Surgery}"),
    ):
        is_ours = mk == "gramreg_v16_tropical_surgery"
        r = bb16[mk]
        cells = [
            f"{r['slammed_door_sr_mean']:.1f}\\% $\\pm$ {r['slammed_door_sr_std']:.1f}\\%",
            f"{r['false_positive_flash_pct_mean']:.1f}\\%",
            f"{r['adapt_latency_ms_mean']:.2f}~ms",
            f"{r['mean_grad_steps_per_ep_mean']:.1f}",
        ]
        if is_ours:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        v16b_tex_rows.append(f"{mlabel} & " + " & ".join(cells) + r" \\")
    v16b_tex_body = "\n".join(v16b_tex_rows)

    og17 = v17["suite_b1_ogbench"]
    lb17 = v17["suite_b2_libero_core"]
    og_cb = og17["visual-cube-single-v0"]["methods"]
    og_sc = og17["visual-scene-v0"]["methods"]
    v17og_tex_rows = []
    for mk, mlabel in (
        ("lewm_sigreg", "\\texttt{LeWM} (\\texttt{SIGReg} + 6-Step Flow)"),
        ("delta_jepa_orag", "\\texttt{Delta-JEPA} (\\texttt{ORAG}, $6\\times 4$)"),
        ("res_jepa_zero_priv", "\\texttt{Res-JEPA} (0-Priv, $6\\times 4$)"),
        ("res_jepa_privileged_oracle", "\\emph{\\texttt{Res-JEPA} (+3D Priv Oracle)}"),
        ("gramreg_v17_zero_priv", "\\textbf{\\texttt{GramReg v1.7} (0-Priv, 1-Step)}"),
    ):
        is_ours = mk == "gramreg_v17_zero_priv"
        cb = og_cb[mk]
        sc = og_sc[mk]
        cells = [
            f"{cb['clean_sr_pct']['mean']:.1f}\\% $\\pm$ {cb['clean_sr_pct']['std']:.1f}\\%",
            f"{cb['sim2wild_shift_sr_pct']['mean']:.1f}\\% / {cb['pip_distractor_sr_pct']['mean']:.1f}\\%",
            f"{cb['object_linear_probe_r2_pct']['mean']:.1f}\\% / {cb['step_latency_ms']['median']:.2f}ms",
            f"{sc['clean_sr_pct']['mean']:.1f}\\% / {sc['sim2wild_shift_sr_pct']['mean']:.1f}\\% / {sc['pip_distractor_sr_pct']['mean']:.1f}\\%",
            f"{sc['object_linear_probe_r2_pct']['mean']:.1f}\\% / {sc['step_latency_ms']['median']:.2f}ms",
        ]
        if is_ours:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        v17og_tex_rows.append(f"{mlabel} & " + " & ".join(cells) + r" \\")
    v17og_tex_body = "\n".join(v17og_tex_rows)

    v17lb_tex_rows = []
    for mk, mlabel in (
        ("sphere_jepa_sadl", "\\texttt{Sphere-WM} (Global-Pool MLP)"),
        ("dino_wm_dualcam", "\\texttt{DINO-WM} (\\texttt{DINOv2-S/14} Concat)"),
        ("sigreg_flow_8step", "\\texttt{SIGReg} + 8-Step Flow (Concat)"),
        ("gramreg_v17_lerobot_v07", "\\textbf{\\texttt{JEPAGramReg v0.7} (1-Step Reflow)}"),
    ):
        is_ours = mk == "gramreg_v17_lerobot_v07"
        pp = lb17["libero_multi_object_pickplace"]["methods"][mk]
        dr = lb17["libero_causal_door"]["methods"][mk]
        st = lb17["libero_2stage_stack"]["methods"][mk]
        bo_avg = (pp["blackout_40pct_sr_pct"]["mean"] + dr["blackout_40pct_sr_pct"]["mean"] + st["blackout_40pct_sr_pct"]["mean"]) / 3.0
        lat_avg = (pp["step_latency_ms"]["median"] + dr["step_latency_ms"]["median"] + st["step_latency_ms"]["median"]) / 3.0
        cells = [
            f"{pp['clean_sr_pct']['mean']:.0f}\\%/{pp['libero_plus_shift_sr_pct']['mean']:.0f}\\%/{pp['blackout_40pct_sr_pct']['mean']:.0f}\\%",
            f"{dr['clean_sr_pct']['mean']:.0f}\\%/{dr['libero_plus_shift_sr_pct']['mean']:.0f}\\%/{dr['blackout_40pct_sr_pct']['mean']:.0f}\\%",
            f"{st['clean_sr_pct']['mean']:.0f}\\%/{st['libero_plus_shift_sr_pct']['mean']:.0f}\\%/{st['blackout_40pct_sr_pct']['mean']:.0f}\\%",
            f"{bo_avg:.1f}\\%",
            f"{lat_avg:.2f}~ms",
        ]
        if is_ours:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        v17lb_tex_rows.append(f"{mlabel} & " + " & ".join(cells) + r" \\")
    v17lb_tex_body = "\n".join(v17lb_tex_rows)

    og18 = v18["suite_b1_ogbench"]
    lb18 = v18["suite_b2_libero_core"]
    og18_cb = og18["visual-cube-single-v0"]["methods"]
    og18_sc = og18["visual-scene-v0"]["methods"]
    v18og_tex_rows = []
    for mk, mlabel in (
        ("lewm_sigreg", "\\texttt{LeWM} (\\texttt{SIGReg} + 6-Step Flow)"),
        ("delta_jepa_orag", "\\texttt{Delta-JEPA} (\\texttt{ORAG}, $6\\times 4$)"),
        ("res_jepa_zero_priv", "\\texttt{Res-JEPA} (0-Priv, $6\\times 4$)"),
        ("res_jepa_privileged_oracle", "\\emph{\\texttt{Res-JEPA} (+3D Priv Oracle)}"),
        ("gramreg_v17_terminal_reflow", "\\texttt{GramReg v1.7} (Terminal 1-Step)"),
        ("gramreg_v18_subgoal_reflow", "\\textbf{\\texttt{GramReg v1.8} (Voronoi 1-Step)}"),
    ):
        is_ours = mk == "gramreg_v18_subgoal_reflow"
        cb = og18_cb[mk]
        sc = og18_sc[mk]
        cells = [
            f"{cb['clean_sr_pct']['mean']:.1f}\\%/{cb['sim2wild_shift_sr_pct']['mean']:.1f}\\%/{cb['pip_distractor_sr_pct']['mean']:.1f}\\%",
            f"{cb['object_linear_probe_r2_pct']['mean']:.1f}\\% / {cb['step_latency_ms']['median']:.2f}ms",
            f"{sc['clean_sr_pct']['mean']:.1f}\\% $\\pm$ {sc['clean_sr_pct']['std']:.1f}\\%",
            f"{sc['sim2wild_shift_sr_pct']['mean']:.1f}\\% / {sc['pip_distractor_sr_pct']['mean']:.1f}\\%",
            f"{sc['object_linear_probe_r2_pct']['mean']:.1f}\\% / {sc['step_latency_ms']['median']:.2f}ms",
        ]
        if is_ours:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        v18og_tex_rows.append(f"{mlabel} & " + " & ".join(cells) + r" \\")
    v18og_tex_body = "\n".join(v18og_tex_rows)

    v18lb_tex_rows = []
    v18_lb_means: dict[str, tuple[float, float, float, float]] = {}
    for mk, mlabel in (
        ("sphere_jepa_sadl", "\\texttt{Sphere-WM} (Global-Pool MLP)"),
        ("dino_wm_dualcam", "\\texttt{DINO-WM} (\\texttt{DINOv2-S/14} Mean Concat)"),
        ("sigreg_flow_8step", "\\texttt{SIGReg} + 8-Step Flow (Concat)"),
        ("gramreg_v17_lerobot_v07", "\\texttt{JEPAGramReg v0.7} (Conv + Belief)"),
        ("gramreg_v18_dinov2_lerobot_v08", "\\textbf{\\texttt{JEPAGramReg v0.8} (Task DINOv2+Belief)}"),
    ):
        is_ours = mk == "gramreg_v18_dinov2_lerobot_v08"
        pp = lb18["libero_multi_object_pickplace"]["methods"][mk]
        dr = lb18["libero_causal_door"]["methods"][mk]
        st = lb18["libero_2stage_stack"]["methods"][mk]
        cl_avg = (pp["clean_sr_pct"]["mean"] + dr["clean_sr_pct"]["mean"] + st["clean_sr_pct"]["mean"]) / 3.0
        pl_avg = (pp["libero_plus_shift_sr_pct"]["mean"] + dr["libero_plus_shift_sr_pct"]["mean"] + st["libero_plus_shift_sr_pct"]["mean"]) / 3.0
        bo_avg = (pp["blackout_40pct_sr_pct"]["mean"] + dr["blackout_40pct_sr_pct"]["mean"] + st["blackout_40pct_sr_pct"]["mean"]) / 3.0
        lat_avg = (pp["step_latency_ms"]["median"] + dr["step_latency_ms"]["median"] + st["step_latency_ms"]["median"]) / 3.0
        v18_lb_means[mk] = (cl_avg, pl_avg, bo_avg, lat_avg)
        cells = [
            f"{pp['clean_sr_pct']['mean']:.0f}\\%/{pp['libero_plus_shift_sr_pct']['mean']:.0f}\\%/{pp['blackout_40pct_sr_pct']['mean']:.0f}\\%",
            f"{dr['clean_sr_pct']['mean']:.0f}\\%/{dr['libero_plus_shift_sr_pct']['mean']:.0f}\\%/{dr['blackout_40pct_sr_pct']['mean']:.0f}\\%",
            f"{st['clean_sr_pct']['mean']:.0f}\\%/{st['libero_plus_shift_sr_pct']['mean']:.0f}\\%/{st['blackout_40pct_sr_pct']['mean']:.0f}\\%",
            f"{pl_avg:.1f}\\% / {bo_avg:.1f}\\%",
            f"{lat_avg:.2f}~ms",
        ]
        if is_ours:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        v18lb_tex_rows.append(f"{mlabel} & " + " & ".join(cells) + r" \\")
    v18lb_tex_body = "\n".join(v18lb_tex_rows)
    v18_cb_rec = og18_cb["gramreg_v18_subgoal_reflow"]
    v18_sc_rec = og18_sc["gramreg_v18_subgoal_reflow"]
    v18_cl_m, v18_pl_m, v18_bo_m, v18_lat_m = v18_lb_means["gramreg_v18_dinov2_lerobot_v08"]
    dino_cl_m, dino_pl_m, dino_bo_m, dino_lat_m = v18_lb_means["dino_wm_dualcam"]

    og19 = v19["suite_b1_ogbench"]
    lb19 = v19["suite_b2_libero_core"]
    og19_cb = og19["visual-cube-single-v0"]["methods"]
    og19_sc = og19["visual-scene-v0"]["methods"]
    v19og_tex_rows = []
    for mk, mlabel in (
        ("lewm_sigreg", "\\texttt{LeWM} (\\texttt{SIGReg} + 6-Step Flow)"),
        ("delta_jepa_orag", "\\texttt{Delta-JEPA} (\\texttt{ORAG}, $6\\times 4$)"),
        ("res_jepa_zero_priv", "\\texttt{Res-JEPA} (0-Priv, $6\\times 4$)"),
        ("res_jepa_privileged_oracle", "\\emph{\\texttt{Res-JEPA} (+3D Priv Oracle)}"),
        ("gramreg_v17_terminal_reflow", "\\texttt{GramReg v1.7} (Terminal 1-Step)"),
        ("gramreg_v18_subgoal_reflow", "\\texttt{GramReg v1.8} (Voronoi 1-Step)"),
        ("gramreg_v19_iqr_stoch_prag", "\\textbf{\\texttt{GramReg v1.9} (Mask+IQR+5-Step)}"),
    ):
        is_ours = mk == "gramreg_v19_iqr_stoch_prag"
        cb = og19_cb[mk]
        sc = og19_sc[mk]
        cells = [
            f"{cb['clean_sr_pct']['mean']:.1f}\\%/{cb['sim2wild_shift_sr_pct']['mean']:.1f}\\%/{cb['pip_distractor_sr_pct']['mean']:.1f}\\%",
            f"{cb['object_linear_probe_r2_pct']['mean']:.1f}\\% / {cb['step_latency_ms']['median']:.2f}ms",
            f"{sc['clean_sr_pct']['mean']:.1f}\\% / {sc['sim2wild_shift_sr_pct']['mean']:.1f}\\%",
            f"{sc['pip_distractor_sr_pct']['mean']:.1f}\\% $\\pm$ {sc['pip_distractor_sr_pct']['std']:.1f}\\%",
            f"{sc['object_linear_probe_r2_pct']['mean']:.1f}\\% / {sc['step_latency_ms']['median']:.2f}ms",
        ]
        if is_ours:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        v19og_tex_rows.append(f"{mlabel} & " + " & ".join(cells) + r" \\")
    v19og_tex_body = "\n".join(v19og_tex_rows)

    v19lb_tex_rows = []
    v19_lb_means: dict[str, tuple[float, float, float, float]] = {}
    for mk, mlabel in (
        ("sphere_jepa_sadl", "\\texttt{Sphere-WM} (Global-Pool MLP)"),
        ("dino_wm_dualcam", "\\texttt{DINO-WM} (\\texttt{DINOv2-S/14} Mean Concat)"),
        ("sigreg_flow_8step", "\\texttt{SIGReg} + 8-Step Flow (Concat)"),
        ("gramreg_v17_lerobot_v07", "\\texttt{JEPAGramReg v0.7} (Conv + Belief)"),
        ("gramreg_v18_dinov2_lerobot_v08", "\\texttt{JEPAGramReg v0.8} (Task DINOv2+Reflow)"),
        ("gramreg_v19_dinov2_lerobot_v09", "\\textbf{\\texttt{JEPAGramReg v0.9} (Orient.+Auto-Head)}"),
    ):
        is_ours = mk == "gramreg_v19_dinov2_lerobot_v09"
        pp = lb19["libero_multi_object_pickplace"]["methods"][mk]
        dr = lb19["libero_causal_door"]["methods"][mk]
        st = lb19["libero_2stage_stack"]["methods"][mk]
        cl_avg = (pp["clean_sr_pct"]["mean"] + dr["clean_sr_pct"]["mean"] + st["clean_sr_pct"]["mean"]) / 3.0
        pl_avg = (pp["libero_plus_shift_sr_pct"]["mean"] + dr["libero_plus_shift_sr_pct"]["mean"] + st["libero_plus_shift_sr_pct"]["mean"]) / 3.0
        bo_avg = (pp["blackout_40pct_sr_pct"]["mean"] + dr["blackout_40pct_sr_pct"]["mean"] + st["blackout_40pct_sr_pct"]["mean"]) / 3.0
        lat_avg = (pp["step_latency_ms"]["median"] + dr["step_latency_ms"]["median"] + st["step_latency_ms"]["median"]) / 3.0
        v19_lb_means[mk] = (cl_avg, pl_avg, bo_avg, lat_avg)
        cells = [
            f"{pp['clean_sr_pct']['mean']:.0f}\\%/{pp['libero_plus_shift_sr_pct']['mean']:.0f}\\%/{pp['blackout_40pct_sr_pct']['mean']:.0f}\\%",
            f"{dr['clean_sr_pct']['mean']:.0f}\\%/{dr['libero_plus_shift_sr_pct']['mean']:.0f}\\%/{dr['blackout_40pct_sr_pct']['mean']:.0f}\\%",
            f"{st['clean_sr_pct']['mean']:.0f}\\%/{st['libero_plus_shift_sr_pct']['mean']:.0f}\\%/{st['blackout_40pct_sr_pct']['mean']:.0f}\\%",
            f"{cl_avg:.1f}\\%/{pl_avg:.1f}\\%/{bo_avg:.1f}\\%",
            f"{lat_avg:.2f}~ms",
        ]
        if is_ours:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        v19lb_tex_rows.append(f"{mlabel} & " + " & ".join(cells) + r" \\")
    v19lb_tex_body = "\n".join(v19lb_tex_rows)

    so19_reg = v19_so["regimes"]
    v19so_tex_rows = []
    for mk, mlabel in (
        ("act_official", "Official \\texttt{ACTPolicy} (Re-run)"),
        ("diffusion_official", "Official \\texttt{DiffusionPolicy}"),
        ("jepa_gramreg_v02_concat", "\\texttt{JEPAGramReg v0.2} (Concat)"),
        ("jepa_gramreg_v03_belief", "\\texttt{JEPAGramReg v0.3} (Cam0 Belief)"),
        ("jepa_gramreg_v04_stereo", "\\texttt{JEPAGramReg v0.4} (3D Stereo MLP)"),
        ("jepa_gramreg_v09_spotlight_resnet", "\\textbf{\\texttt{JEPAGramReg v0.9} (ResNet+CrossAttn)}"),
    ):
        is_ours = mk == "jepa_gramreg_v09_spotlight_resnet"
        cl_p = so19_reg["clean_real_dualcam"]["precision_sub_8deg_pct"][mk]["mean"]
        cl_m = so19_reg["clean_real_dualcam"]["joint_mae_deg"][mk]["mean"]
        sh_p = so19_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"][mk]["mean"]
        sh_m = so19_reg["real_lighting_clutter_shift"]["joint_mae_deg"][mk]["mean"]
        up_p = so19_reg["real_up_cam_blackout"]["precision_sub_8deg_pct"][mk]["mean"]
        up_m = so19_reg["real_up_cam_blackout"]["joint_mae_deg"][mk]["mean"]
        sd_p = so19_reg["real_side_cam_blackout"]["precision_sub_8deg_pct"][mk]["mean"]
        du_p = so19_reg["real_intermittent_dual_blackout"]["precision_sub_8deg_pct"][mk]["mean"]
        nu_b = v19_so["blackout_latent_nuisance_pct"][mk]["mean"]
        cells = [
            f"{cl_p:.1f}\\% ({cl_m:.2f}d)",
            f"{sh_p:.1f}\\% ({sh_m:.2f}d)",
            f"{up_p:.1f}\\% ({up_m:.2f}d)",
            f"{sd_p:.1f}\\%",
            f"{du_p:.1f}\\%",
            f"{nu_b:.2f}\\%",
        ]
        if is_ours:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        v19so_tex_rows.append(f"{mlabel} & " + " & ".join(cells) + r" \\")
    v19so_tex_body = "\n".join(v19so_tex_rows)
    v19_cb_rec = og19_cb["gramreg_v19_iqr_stoch_prag"]
    v19_sc_rec = og19_sc["gramreg_v19_iqr_stoch_prag"]
    v19_dr_rec = lb19["libero_causal_door"]["methods"]["gramreg_v19_dinov2_lerobot_v09"]
    v19_cl_m, v19_pl_m, v19_bo_m, v19_lat_m = v19_lb_means["gramreg_v19_dinov2_lerobot_v09"]
    so19_cl_p = so19_reg["clean_real_dualcam"]["precision_sub_8deg_pct"]["jepa_gramreg_v09_spotlight_resnet"]
    so19_cl_m = so19_reg["clean_real_dualcam"]["joint_mae_deg"]["jepa_gramreg_v09_spotlight_resnet"]
    so19_sh_p = so19_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"]["jepa_gramreg_v09_spotlight_resnet"]
    so19_du_p = so19_reg["real_intermittent_dual_blackout"]["precision_sub_8deg_pct"]["jepa_gramreg_v09_spotlight_resnet"]
    so19_bo_n = v19_so["blackout_latent_nuisance_pct"]["jepa_gramreg_v09_spotlight_resnet"]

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

\title{{\textbf{{Contact-Transitive, Multi-Camera Occlusion, Complementary 3D Stereo, and Multi-Task Sim-to-Wild Minimal-Realization World Models: Escaping Background Collapse, Symmetric Bifurcations, Noisy-TV Traps, Ego-Shadows, and Camera Blackouts in JEPAs}}}}

\author{{Manuel Boissiere\\
Independent Researcher, United Kingdom\\
ORCID: \href{{https://orcid.org/0009-0002-8942-9091}}{{0009-0002-8942-9091}}\\
\small Core Library \& Lean 4.36.0 Proofs: \url{{https://github.com/TPFLegionaire/jepa-gramre}}\\
\small LeRobot Policy Plugin: \url{{https://github.com/TPFLegionaire/lerobot_policy_jepa_gramreg}}\\
\small Interactive Space: \url{{https://huggingface.co/spaces/ManuelBoissiere/jepa-gramreg}}\\
\small Visual Colab: \url{{https://colab.research.google.com/github/TPFLegionaire/jepa-gramre/blob/main/notebooks/jepa_gramreg_quickstart.ipynb}}
}}

\date{{December 26, 2026 (\texttt{{jepa-gramreg v1.9.0}} / \texttt{{lerobot\_policy\_jepa\_gramreg v0.9.0}}, Zenodo Concept \texttt{{10.5281/zenodo.25464877}}, v1.8.0 Record \texttt{{10.5281/zenodo.25653124}})}}

\begin{{document}}
\maketitle

\begin{{abstract}}
Joint-Embedding Predictive Architectures (JEPAs) prevent representation collapse via isotropic covariance penalties (\texttt{{VICReg}}, \texttt{{SIGReg}}) that force unit variance across all $D$ latent axes. Building on \texttt{{Balanced-GramReg}} (\texttt{{v0.1.0}}, Zenodo \texttt{{10.5281/zenodo.25316851}})~\cite{{boissiere2026gramreg}}, we show that scaling self-supervised world models to multi-room exploration, non-convex barrier detours, pretrained Vision Transformers (\texttt{{DINOv2}}/\texttt{{DINOv3}}), reward-free random play, and physical multi-camera robot arms exposes ten distinct failure walls: (1) slow-background global optima~\cite{{chen2026fail}} and multi-dimensional background dominance in \texttt{{SIGReg + IDM}} models~\cite{{li2026a2jepa}}; (2) spatial dilution of thin manipulators under \texttt{{1x1 AvgPool}} token readouts; (3) deterministic $L_2$ midpoint collapse across symmetric contact bifurcations; (4) Noisy-TV addiction during online curiosity-driven data collection; (5) dependence on oracle controllable rank hints; (6) pre-contact passive-object blindness ($B_z = 0$ prior to grasp); (7) reward-free random-play object blindness and holonomic ego-shadow illusions; (8) slow-distractor macro hijacking and dead-end U-pocket barrier trapping in hierarchical planners (\texttt{{H-JEPA}})~\cite{{hjepa2026}}; (9) out-of-distribution collapse of unweighted multi-camera concatenation under lens occlusion or USB webcam dropout; and (10) primary-camera optical-axis depth foreshortening, cross-camera differential glare amplification, and scalar-precision shrinkage bias in multi-view 3D spatial control.

We present \texttt{{jepa-gramreg v1.9.0}} and \texttt{{lerobot\_policy\_jepa\_gramreg v0.9.0}}, unifying 21 machine-checked Lean 4.36.0 theorems (\texttt{{0 sorry}}, \texttt{{0 native\_decide}}, \texttt{{0}} custom axioms) with modular MIT-licensed PyTorch layers. Across 5 seeds (\texttt{{11, 23, 37, 53, 71}}) on an NVIDIA RTX 3090: \texttt{{SupplyCoupledBalancedGramReg}} escapes the 10,000-background persistence trap ({b04a["mean_shifted_bg_acc_pct"]["gramreg_v04_supply_idm"]:.1f}\% vs.\ {b04a["mean_shifted_bg_acc_pct"]["lewm_sigreg"]:.2f}\% \texttt{{LeWM}}) and achieves 100.0\% 5/5-seed 180-degree RGB swing-up; \texttt{{DINOv2ControlAdapter}} lifts 3D MuJoCo \texttt{{reacher-easy}} shifted-background reach $5.0\times$ over \texttt{{SIGReg}}; \texttt{{GramianSubspaceFlowPredictor}} resolves bimodal \texttt{{PushT}} docking ({b06b["mean_dual_dock_iou_pct"]["subspace_flow_gramreg_v06"]:.1f}\% vs.\ {b06b["mean_dual_dock_iou_pct"]["det_l2_gramreg_v05"]:.1f}\% $L_2$ IoU, 0.00000 nullspace noise); \texttt{{GramianCuriosityExplorer}} reaches ${b07b["mean_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}\% \pm {b07b["std_downstream_visual_reach_pct"]["gramian_curiosity_v07"]:.1f}\%$ shifted-background visual arena goals vs.\ {b07b["mean_downstream_visual_reach_pct"]["ambient_curiosity"]:.1f}\% ambient curiosity; \texttt{{ContactTransitiveGramReg}} (\texttt{{CTC-JEPA}}, Theorem~13) outperforms 8 contemporary JEPA families on 100\% reward-free random play (${b11a["mean_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}\% \pm {b11a["std_2obj_shifted_room_success_pct"]["v110_contact_transitive"]:.1f}\%$ vs.\ $0.0\%$--$0.6\%$); \texttt{{HierarchicalGramianPlanner}} (Theorem~14) lifts 16D U-pocket detour escape under $25\times$ slow drift from $0.00\%$--$0.94\%$ to ${b12a["u_trap_escape_success_pct"]["h_gramreg_v12"]["mean"]:.2f}\% \pm {b12a["u_trap_escape_success_pct"]["h_gramreg_v12"]["std"]:.2f}\%$ (99.82\% physical purity); and complementary 3D stereo belief fusion (\texttt{{infer\_complementary\_stereo\_subspace}} + directional \texttt{{KalmanWorldBeliefFilter}} + \texttt{{LocalRetinaContrastNorm}}, Theorems~15--16) validates on real physical \texttt{{LeRobot}} \texttt{{SO-101}} 6-DoF dual-webcam hardware (\texttt{{lerobot/svla\_so101\_pickplace}}, 11,939 AV1 frames), reaching {so14_reg["clean_real_dualcam"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% Clean sub-8-deg precision while winning \#1 in $<8.0^\circ$ joint precision across all 5/5 seeds on Room Lighting/Glare/Clutter Shift ({so14_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% vs.\ {so14_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"]["diffusion_official"]["mean"]:.2f}\% \texttt{{DiffusionPolicy}} and {so14_reg["real_lighting_clutter_shift"]["precision_sub_8deg_pct"]["act_official"]["mean"]:.2f}\% \texttt{{ACTPolicy}}), Overhead Webcam Blackout ({so14_reg["real_up_cam_blackout"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\%, {so14_reg["real_up_cam_blackout"]["joint_mae_deg"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}~deg mean MAE), Side Webcam Blackout ({so14_reg["real_side_cam_blackout"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\%), and Dual-Webcam Blackout ({so14_reg["real_intermittent_dual_blackout"]["precision_sub_8deg_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\%, {v14_so["blackout_latent_nuisance_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% mean blackout nuisance, 4/5 seeds), alongside 3D \texttt{{MuJoCo 4.2.0}} 6-DoF complementary stereo spatial docking ({mj14_reg["clean_3d_stereo"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% Clean, {mj14_reg["robowild_3d_shift"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% Full 3D \texttt{{RoboWild}}, {mj14_reg["robowild_top_blackout"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% Overhead Blackout, and {mj14_reg["robowild_dual_blackout"]["dock_3d_success_pct"]["jepa_gramreg_v04_stereo"]["mean"]:.2f}\% Dual Blackout). Finally, \texttt{{MultiTaskSharedActuatorGramReg}} and \texttt{{infer\_multitask\_world\_subspace}} (Theorem~17) pool shared robot kinematics across $M \ge 2$ digital-twin tasks while quenching simulated table-colour and shader shortcuts where action-blind \texttt{{SADL}}~\cite{{sun2026sadl}} overfits, achieving {s2r_reg["real_wild_lighting_glare_shift"]["precision_sub_18deg_pct"]["jepa_gramreg_v05_sim2wild"]["mean"]:.2f}\% zero-shot \texttt{{MuJoCo -> Real SO-101}} hardware transfer (0 real training frames, vs.\ {s2r_reg["real_wild_lighting_glare_shift"]["precision_sub_18deg_pct"]["sadl_jepa"]["mean"]:.2f}\% \texttt{{SADL-JEPA}}) and {mt3_reg["full_sim_to_wild"]["per_task_dock_success_pct"]["jepa_gramreg_v05_cotrained"]["mean"]:.2f}\% per-task / {mt3_reg["full_sim_to_wild"]["uncut_3task_chain_success_pct"]["jepa_gramreg_v05_cotrained"]["mean"]:.2f}\% uncut 3-task chain docking on 3-camera (\texttt{{Head + Dual Wrist}}) Full \texttt{{Sim-to-Wild}} (vs.\ {mt3_reg["full_sim_to_wild"]["per_task_dock_success_pct"]["sadl_cotrained"]["mean"]:.2f}\% / {mt3_reg["full_sim_to_wild"]["uncut_3task_chain_success_pct"]["sadl_cotrained"]["mean"]:.2f}\% \texttt{{SADL-JEPA}}). In \texttt{{v1.6.0}} (Theorem~18), live-target clean-latent subspace flow + unlabelled video co-training + zero-privilege \texttt{{ORAG + PRAG}} residual action grounding~\cite{{jasper2026}} lifts semi-supervised Clean reach to {ba16["gramreg_v16_live_flow_only"]["clean_sr_mean"]:.2f}\% / {ba16["gramreg_v16_full_live_prag"]["clean_sr_mean"]:.2f}\% (vs.\ {ba16["gramreg_v15_detached_flow"]["clean_sr_mean"]:.2f}\% detached \texttt{{v1.5}} and {ba16["sigreg_live_flow_jasper"]["clean_sr_mean"]:.2f}\% \texttt{{SIGReg + Live Flow}}, cutting table nuisance $1.80\times$ below \texttt{{SIGReg}}), while zero-gradient tropical Voronoi edge surgery reaches {bb16["gramreg_v16_tropical_surgery"]["slammed_door_sr_mean"]:.2f}\% on post-training Slammed-Doorway adaptation in {bb16["gramreg_v16_tropical_surgery"]["adapt_latency_ms_mean"]:.2f}~ms (0 gradient steps vs.\ 0.00\% static \texttt{{v1.2}} and {bb16["online_sgd_finetune_10step"]["slammed_door_sr_mean"]:.2f}\% 10-step online SGD). In \texttt{{v1.7.0}} (Theorem~19), 1-step Markovian \texttt{{PRAG}}-Reflow distillation and contact-guarded selective nullspace quenching lift 10-task \texttt{{LatentBench-Robo v2.0}} Hard-tier SR from 31.7\% to 50.0\% (\#1 of 12, 52.7\% Clean SR \#1, 7.00~ms latency, 65.0 overall \#1), win \#1 zero-privilege Clean (62.22\%), PiP Distractor (57.78\%), 3D/7D linear-probe $R^2$ (94.50\% / 95.67\%), and step latency (2.80~ms / 2.86~ms) on official \texttt{{OGBench}}~\cite{{park2025ogbench}}, and win \#1 across all 3 \texttt{{LIBERO}}-Core 3D~\cite{{liu2023libero}} dual-camera tasks under 40\% Camera Blackout (30.00\%, 55.00\%, 50.00\% vs.\ 0.00\% \texttt{{DINO-WM}}) plus \#1 Clean 2-Stage Cube Stack (55.00\%) at 3.85~ms dual-camera latency. In \texttt{{v1.8.0}} (Theorem~20), connecting \texttt{{HierarchicalGramianPlanner}} Voronoi subgoal routing directly into 4-anchor 1-step \texttt{{PRAGReflowActionDistiller}} (\texttt{{HierarchicalPRAGReflowPlanner}}) with channel-wise affine-invariant retina contrast (\texttt{{LocalRetinaContrastNorm(affine\_invariant=True)}}) lifts 6-chore \texttt{{OGBench visual-scene-v0}} Clean SR to {v18_sc_rec["clean_sr_pct"]["mean"]:.2f}\% and \texttt{{Sim-to-Wild}} SR to {v18_sc_rec["sim2wild_shift_sr_pct"]["mean"]:.2f}\% ({v18_sc_rec["step_latency_ms"]["median"]:.2f}~ms, {v18_sc_rec["object_linear_probe_r2_pct"]["mean"]:.2f}\% 7D $R^2$) and lifts \texttt{{visual-cube-single-v0}} dark-pixel \texttt{{Sim-to-Wild}} SR to {v18_cb_rec["sim2wild_shift_sr_pct"]["mean"]:.2f}\%, while plugging task-queried \texttt{{PretrainedViTGramRegAdapter(task\_cond\_dim=2)}} on frozen 142M-image \texttt{{DINOv2}} tokens plus template-free affine sub-pixel keypoints into \texttt{{KalmanWorldBeliefFilter}} lifts \texttt{{LIBERO-Plus}} 3-task mean SR to {v18_pl_m:.2f}\% (vs.\ {dino_pl_m:.2f}\% \texttt{{DINO-WM}} and {v18_lb_means["gramreg_v17_lerobot_v07"][1]:.2f}\% \texttt{{v0.7.0}}) while retaining {v18_bo_m:.2f}\% under 40\% Dual-Camera Blackout (vs.\ {dino_bo_m:.2f}\% \texttt{{DINO-WM}}). In \texttt{{v1.9.0}} and \texttt{{lerobot\_policy\_jepa\_gramreg v0.9.0}} (Theorem~21), unsupervised Adjusted-$R^2$ causal pixel-flicker pre-gating (\texttt{{fit\_unsupervised\_causal\_spatial\_mask}}) + \texttt{{TrimmedIQRChannelNorm}} + 5-step stochastic \texttt{{PRAG}} flow lift 6-chore \texttt{{OGBench visual-scene-v0}} Animated Corner-TV SR to {v19_sc_rec["pip_distractor_sr_pct"]["mean"]:.2f}\% (\#1, plus {v19_sc_rec["clean_sr_pct"]["mean"]:.2f}\% Clean \#1 and {v19_sc_rec["sim2wild_shift_sr_pct"]["mean"]:.2f}\% \texttt{{Sim-to-Wild}} \#1), second-order spatial orientation moments + constant-token spotlight routing + conditional action-dispersion head selection lift \texttt{{LIBERO Causal Door}} to {v19_dr_rec["clean_sr_pct"]["mean"]:.2f}\% Clean / {v19_dr_rec["libero_plus_shift_sr_pct"]["mean"]:.2f}\% \texttt{{LIBERO-Plus}} / {v19_dr_rec["blackout_40pct_sr_pct"]["mean"]:.2f}\% Blackout (\#1, with {v19_cl_m:.2f}\% / {v19_pl_m:.2f}\% / {v19_bo_m:.2f}\% \#1 3-task averages), and live-passthrough precision-gated \texttt{{SpotlightResNet}} spatial spotlights (\texttt{{vision\_backbone="spotlight\_resnet"}}, \texttt{{belief\_live\_passthrough\_gate=0.85}}, \texttt{{chunk\_head\_type="cross\_attention"}}) lift real physical \texttt{{SO-101}} Clean Studio $<8^\circ$ precision to {so19_cl_p["mean"]:.2f}\% ({so19_cl_m["mean"]:.2f}~deg MAE, \#1 on 5/5 seeds vs.\ 87.11\%--88.07\% \texttt{{ACTPolicy}}) while winning \#1 across Room-Shift ({so19_sh_p["mean"]:.2f}\%) and Dual-Webcam Blackout ({so19_du_p["mean"]:.2f}\%, {so19_bo_n["mean"]:.2f}\% blackout nuisance).
\end{{abstract}}

\section{{Introduction and Scope Separation}}
Self-supervised world models learn compact state representations from high-dimensional camera streams by predicting future latent embeddings rather than reconstructing raw pixels~\cite{{assran2023ijepa,zhou2024dinowm,sobal2025pldm,terver2026ebjepa,maes2026lewm}}. While isotropic variance-covariance regularization~\cite{{balestriero2025lejepa}}, task-prior identifiability analyses~\cite{{klindt2026ident}}, and recent non-isotropic, sparse, slowness, displacement, action-grounded, compositional, or pure inverse-dynamics formulations~\cite{{ivashkov2026smwm,kuang2026lpwm,karmann2026motionjepa,murphy2026hamiltonian,byrd2026cfjepa,das2026polarreg,ren2026svreg,toso2026unstable,cali2026,cowm2026}} prevent constant collapse, closed-loop physical control under clutter, passive multi-object contact, ego-motion cast shadows, non-convex barrier detours, and multi-camera occlusions imposes asymmetric system-theoretic constraints on the latent manifold.

To keep machine-checked algebra separate from non-convex deep-learning experiments, Section~2 summarizes all 21 kernel-checked Lean 4.36.0 theorems (compiled across 103 Lake jobs under \texttt{{-DwarningAsError=true}} with zero external Mathlib dependencies, zero \texttt{{sorry}} tokens, zero \texttt{{native\_decide}} calls, and only core \texttt{{propext}} and \texttt{{Quot.sound}} axioms). Sections~3 through~15 report deterministic 5-seed empirical benchmarks (seeds \texttt{{11, 23, 37, 53, 71}}, \texttt{{ddof=0}}) across PyTorch 2.x, Meta \texttt{{DINOv2-S/14}}~\cite{{oquab2024dinov2}}, 3D \texttt{{MuJoCo 4.2.0}}~\cite{{tassa2018dmcontrol}}, official \texttt{{OGBench}}~\cite{{park2025ogbench}}, \texttt{{LIBERO}}-Core 3D \texttt{{robosuite}}~\cite{{liu2023libero}}, \texttt{{pymunk}} contact physics~\cite{{chi2023diffusion}}, and official Hugging Face \texttt{{LeRobot}} datasets including in-domain and zero-shot simulated-to-real physical \texttt{{SO-101}} 6-DoF dual-webcam hardware recordings~\cite{{cadene2026lerobot,zhao2023aloha}}. Section~16 documents residual limitations.

\section{{Machine-Checked Formal Foundations (Lean 4.36.0, Theorems 1 to 21)}}
Table~\ref{{tab:lean}} lists the 19 verified top-level Lean proof declarations covering Theorems~1 through~21 in \texttt{{lean/declarations.tsv}}, audited in continuous integration by \texttt{{scripts/verify\_lean\_zero\_sorry.py}}.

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

\textbf{{Summary of Theorems 4 through 21 added since \texttt{{v0.1.0}}:}}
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
  \item \textbf{{Multi-task shared-actuator Gramian co-training \& zero-shot Sim-to-Wild nullspace invariance (Theorem 17, \texttt{{v1.5.0}}, discrete integer scalar model):}} Across $M \ge 2$ co-trained tasks sharing robot actuator gain ($b_{{\text{{fine}}}} \ne 0, u \ne 0$): (1) when single-task scaled signal \texttt{{SingleTaskFineJointScaledSignal}} satisfies $N(b_{{\text{{fine}}}} u)^2 \le C_{{\text{{wishart}}}} < M \cdot N(b_{{\text{{fine}}}} u)^2$ ($C_{{\text{{wishart}}}} \ge 0$), single-task selection fails \texttt{{WishartCaptured}} whereas $M$-task \texttt{{MultiTaskSharedActuatorScaledSignal}} satisfies \texttt{{WishartCaptured}}, while zero-gain nullspace modes ($b_{{\text{{null}}}} = 0$) have zero pooled signal and fail \texttt{{WishartCaptured}} for all $M$; (2) by the integer parallelogram identity, every task-unconditioned integer action $\hat{{a}}$ across distinct goals $g_1 \ne g_2$ satisfies $0 < (g_1 - g_2)^2 \le 2 \cdot \texttt{{TaskBlindTwoTaskSqErr}}(\hat{{a}}, g_1, g_2)$, whereas \texttt{{TaskIntentRoutedAction}} achieves exact $0$ error at $c_{{\text{{task}}}} \in \{{0, 1\}}$; (3) \texttt{{DigitalTwinFittedReadout}} ($c_{{\text{{bg}}}} \ne 0$) scores $0$ error when $s_{{\text{{real}}}} = s_{{\text{{sim}}}}$ yet incurs squared error $\ge (c_{{\text{{bg}}}} \Delta_{{\min}})^2 > 0$ whenever $|s_{{\text{{real}}}} - s_{{\text{{sim}}}}| \ge \Delta_{{\min}} > 0$, whereas gating coordinates through \texttt{{WorldSubspaceCoordProject}} (\texttt{{SimToWildWorldProjectedReadout}}, zeroing $g_{{\text{{ctrl}}}} = 0 \land g_{{\text{{obs}}}} = 0$) yields exact $0$ discrepancy for all $s_{{\text{{real}}}}$ even with $c_{{\text{{bg}}}} \ne 0$; and (4) zero-innovation wrist sweeps ($0 \le \tau_{{\text{{holo}}}}$) fail \texttt{{HolonomyInnovationKeep}} and incur $0$ error under \texttt{{HolonomyFilteredWristReadout}} (vs.\ $(k_{{\text{{wrist}}}}(\alpha_{{\text{{real}}}} - \alpha_{{\text{{sim}}}})w_{{\text{{arm}}}})^2 > 0$ on \texttt{{UnprunedWristSweepReadout}}), while under \texttt{{Head}} blackout ($g_{{\text{{head}}}} = 0$, noiseless wrist observations $y_{{\text{{lw}}}} = y_{{\text{{rw}}}} = w_{{\text{{ax}}}}$, and symmetric $g_{{\text{{lw}}}}\tau_{{\text{{lw}}}} + g_{{\text{{rw}}}}\tau_{{\text{{rw}}}} > 0$), \texttt{{ThreeCamBeliefNumerator}} is invariant to arbitrary $\xi_{{\text{{head}}}}$ and \texttt{{ThreeCamScaledResidual}} contracts strictly below drift $\varepsilon_{{\text{{dyn}}}} \ne 0$.
  \item \textbf{{Live-target clean-latent subspace flow, zero-privilege ORAG + PRAG grounding, and zero-gradient tropical Voronoi edge surgery (Theorem 18, \texttt{{v1.6.0}}, discrete 2-axis / 2-route integer model):}} (1a) Along \texttt{{DiscreteFlowBridge}} $x_\tau = (T - \tau)\varepsilon + \tau s_1$, denominator-cleared $(T-\tau)$-weighted velocity residual \texttt{{ScaledCleanWeightedVelResid}} satisfies $(\texttt{{ScaledCleanWeightedVelResid}})^2 = (T(\hat{{s}}_1 - s_1))^2$ for all $T,\tau,\varepsilon$, and for $\Delta_{{\text{{bg}}}} \ne 0$, \texttt{{SubspaceLiveFlowEndpointErrSq}} is $0$ whereas \texttt{{AmbientLiveFlowEndpointErrSq}} incurs $\Delta_{{\text{{bg}}}}^2 > 0$; (1b) \texttt{{UnanchoredLiveTargetLoss}} admits arbitrary constant collapse $c_{{\text{{col}}}}$ ($0$ loss), whereas \texttt{{GramAnchoredLiveTargetLoss}} coupled to 2-sample dispersion \texttt{{TwoPointVarSq}} $(s_a - s_b)^2$ penalizes every constant collapse by $\text{{var}}_{{\min}} > 0$ while achieving $0$ when $\text{{var}}_{{\min}} \le (s_a - s_b)^2$; (2) for integer gains $K_{{\text{{idm}}}} B_{{\text{{gain}}}} = \text{{scale}} \ne 0$ and distinct actions $a_1 \ne a_2$, every action-blind residual incurs $0 < (\text{{scale}}(a_1 - a_2))^2 \le 2 \cdot \texttt{{ActionBlindPragTwoActionErr}}$, whereas projecting 2-axis residuals via \texttt{{SubspaceProj2D true false}} makes \texttt{{DualOragPragProjectedErr}} invariant to arbitrary $\ker W_H$ shifts with exact $0$ error; and (3) under pure background flash ($\tau_{{\text{{surg}}}} < \text{{bg\_shift}}^2$), $U_{{\text{{world}}}}$ \texttt{{ProjectedSurpriseSq true false}} yields $0$ surprise (\texttt{{SurpriseSeversEdge = false}}, preserving $c_{{\text{{door}}}}$) while Ambient \texttt{{ProjectedSurpriseSq true true}} suffers a false-positive edge sever, and under doorway slam ($\tau_{{\text{{surg}}}} < w_{{\text{{block}}}}^2$), $U_{{\text{{world}}}}$ triggers \texttt{{true}} and switches \texttt{{TwoRouteTropicalShortestCost}} from $c_{{\text{{door}}}}$ to $c_{{\text{{alt1}}}} + c_{{\text{{alt2}}}}$ (PyTorch additionally applies late-bridge weight $0.25 + 2\tau^2$).
  \item \textbf{{Markovian causal-confusion elimination, contact-guarded selective nullspace quenching, and 1-step PRAG-selected Reflow distillation (Theorem 19, \texttt{{v1.7.0}}, discrete integer \& 8-point Hadamard model):}} (1) Autoregressive history policy \texttt{{AutoregHistoryPolicyPred}} ($0 < \gamma \le \text{{scale}}$) achieves $0$ error on smooth steady-state trajectories ($a_{{\text{{prev}}}} = K_{{\text{{pol}}}} w_{{\text{{steady}}}}$), yet incurs strictly positive regret $(\gamma(a_{{\text{{prev}}}} - K_{{\text{{pol}}}} w_{{\text{{switch}}}}))^2 > 0$ on every \texttt{{SE(3)}} perturbation or latch phase switch ($K_{{\text{{pol}}}} w_{{\text{{switch}}}} \ne a_{{\text{{prev}}}}$), whereas \texttt{{MarkovWorldPolicyPred}} achieves exact $0$ error across arbitrary $z_{{\text{{bg}}}}$; (2) across \texttt{{Batch8}} over $(s_{{\text{{arm}}}}, a_{{\text{{act}}}}, \text{{tv}}) \in \{{+1, -1\}}^3$, a bilinear contact/latch mode \texttt{{BilinearContactMode8}} $\Delta q = \kappa s_{{\text{{arm}}}} a_{{\text{{act}}}}$ ($\kappa \ne 0$) has exact $0$ global linear $(s_{{\text{{arm}}}}, a_{{\text{{act}}}})$ correlation (\texttt{{GlobalLinearScoreSq8 = 0}}) and is falsely quenched by \texttt{{NaiveLinearQuench8 = true}}, whereas \texttt{{ContactGuardedScoreSq8}} yields $64\kappa^2 > \tau_{{\text{{joint}}}}$ (\texttt{{SelectiveContactQuench8 = false}}) while quenching \texttt{{IndependentDistractorMode8}} (\texttt{{ContactGuardedScoreSq8 = 0}}, \texttt{{SelectiveContactQuench8 = true}}); and (3) across symmetric antipodal branches $(+a_{{\text{{mag}}}}, -a_{{\text{{mag}}}})$ ($a_{{\text{{mag}}}} \ne 0$) where \texttt{{PRAG}} cycle cost selects $+a_{{\text{{mag}}}}$ ($0 < c_{{\text{{mismatch}}}}$), unsteered mean regression incurs \texttt{{UnsteeredMidpointErrSq}} $= a_{{\text{{mag}}}}^2 > 0$, whereas \texttt{{OneStepPragReflowPred}} achieves exact $0$ error across all $z_{{\text{{bg}}}}$ (vs.\ \texttt{{AmbientOneStepReflowErrSq}} $> 0$ for $K_{{\text{{bg}}}} \ne 0, z_{{\text{{bg}}}} \ne 0$) in $1 < K_{{\text{{ode}}}} N_{{\text{{cand}}}}$ network evaluations.
  \item \textbf{{Voronoi-subgoal-routed 1-step PRAG-Reflow, DINOv2 spatial-spotlight precision-gated belief permanence, and channel-wise affine local contrast invariance (Theorem 20, \texttt{{v1.8.0}}, discrete integer model, strictly constructive \texttt{{propext}} + \texttt{{Quot.sound}}):}} (1) In an interlocking causal-latch plant \texttt{{StepLatchDrawer}} where mechanism $q$ cannot move while button $b = 0$ and start $(0, 0)$ shares the relocked button state with terminal goal $(0, q_{{\text{{target}}}})$ ($q_{{\text{{target}}}} \ne 0$), no single-step transition bypasses the lock (\texttt{{DirectLockBypassPossible = false}}) and direct terminal-goal 1-step policy \texttt{{RolloutDirectTerminal3}} sees $\Delta b = 0$ and incurs residual $q_{{\text{{target}}}}^2 > 0$, whereas $U_{{\text{{world}}}}$-projected Voronoi subgoal routing \texttt{{RolloutVoronoiReflow3}} (\texttt{{SelectVoronoiSubgoal20}} + \texttt{{WaypointOneStepReflowAct}}, $b_{{\text{{open}}}} \ne 0$) sequences $(b_{{\text{{open}}}}, 0) \to (b_{{\text{{open}}}}, q_{{\text{{target}}}}) \to (0, q_{{\text{{target}}}})$ to achieve exact $0$ error in three $O(1)$ 1-step Reflow calls across arbitrary $\ker W_H$ clutter; (2) on swapped 2-object token slots $[t_{{\text{{bread}}}}, t_{{\text{{can}}}}]$ vs.\ $[t_{{\text{{can}}}}, t_{{\text{{bread}}}}]$ ($L_{{\text{{slot}}}} \ne 0$), global patch-mean pooling (\texttt{{GlobalPatchSumPool2}}, \texttt{{DINO-WM}}) aliases both scenes identically (forcing universal regret $2L_{{\text{{slot}}}}^2 \le \texttt{{TwoSceneObjectRegretSq}}(a_{{\text{{global}}}}, a_{{\text{{global}}}}, L_{{\text{{slot}}}})$ across all readouts $a_{{\text{{global}}}}$), and unweighted dual-camera concatenation \texttt{{UnweightedDualCamErrSq}} incurs blackout corruption $(w_{{\text{{av}}}}(z_{{\text{{dead,av}}}} - w_{{\text{{true}}}}))^2 > 0$, whereas \texttt{{SpotlightKeypointCoord2}} achieves exact $0$ swapped-scene regret and \texttt{{PrecisionGatedBeliefResidSq}} (at calibrated prior $w_{{\text{{prior}}}} = w_{{\text{{true}}}}, z_{{\text{{wr}}}} = w_{{\text{{true}}}}, \tau_{{\text{{prior}}}} > 0, \tau_{{\text{{wr}}}} > 0$) achieves exact $0$ residual under both single-camera ($g_{{\text{{av}}}} = 0, g_{{\text{{wr}}}} = 1$) and 100\% dual-camera ($g_{{\text{{av}}}} = 0, g_{{\text{{wr}}}} = 0$) blackouts; and (3) under channel-wise affine shift \texttt{{AffinePixelShift}} ($x' = a_{{\text{{gain}}}} x + b_{{\text{{off}}}}, a_{{\text{{gain}}}} > 0, b_{{\text{{off}}}} \ne 0$), static clean-template subtraction \texttt{{StaticTemplateBgErrSq}} at $a_{{\text{{gain}}}} = 1$ incurs $b_{{\text{{off}}}}^2 > 0$ bias whereas \texttt{{LocalCenterSurround2}} cancels $b_{{\text{{off}}}}$ identically ($a_{{\text{{gain}}}} \cdot \texttt{{LocalCenterSurround2}}(x_{{\text{{fg}}}}, x_{{\text{{bg}}}})$), outputs exact $0$ on shifted uniform backgrounds and dead blackout frames, and preserves non-zero edge contrast whenever $x_{{\text{{fg}}}} \ne x_{{\text{{bg}}}}$.
  \item \textbf{{Closed-loop mechanism-progress consensus Reflow, centered second-order spatial orientation moments, and query cross-attention live-passthrough stereo belief (Theorem 21, \texttt{{v1.9.0}}, discrete integer model, strictly constructive \texttt{{propext}} + \texttt{{Quot.sound}}):}} (1) Under distractor-induced latency $T_{{\text{{cut}}}} \le t_{{\text{{lag}}}}$, open-loop timed router \texttt{{OpenLoopTimedSubgoal21}} snaps prematurely to $s_{{\text{{goal}}}} = (0, q_{{\text{{target}}}})$ ($q_{{\text{{target}}}} \ne 0$) and traps \texttt{{StepLatchDrawer}} at $(0, 0)$ with \texttt{{LatchDrawerErrSq}} $= q_{{\text{{target}}}}^2 > 0$, odd-step unverified anchor alternation incurs \texttt{{OddStepAlternatingErrSq21}} $> 0$ ($a_{{\text{{alt}}}} \ne a^*$), and single-step linear chord \texttt{{OneStepLinearChordDoor21}} on rotary-latched door \texttt{{StepRotaryLatchDoor21}} ($\theta_{{\text{{open}}}} \ne 0, d_{{\text{{target}}}} \ne 0$) incurs \texttt{{DoorOpenErrSq21}} $= d_{{\text{{target}}}}^2 > 0$, whereas \texttt{{ClosedLoopMechSubgoal21}} + \texttt{{RolloutVoronoiReflow3}}, \texttt{{BifurcationGatedConsensusAct21}} (\texttt{{BifurcationGatedUnimodalErrSq21 = 0}}), and \texttt{{TwoStepMidpointDoor21}} achieve exact $0$ error across arbitrary $z_{{\text{{tv}}}}$; (2) across $0^\circ, 90^\circ, +45^\circ, -45^\circ$ symmetric 2-patch handles ($L_h \ne 0$), first-order \texttt{{Centroid2Sum21}} collapses identically to $(0, 0)$ (forcing \texttt{{OppositeTorqueRegretSq21}} $\ge 2u_{{\text{{rot}}}}^2 > 0$ for $u_{{\text{{rot}}}} \ne 0$), whereas centered second-order moments \texttt{{CenteredMoments4x21}} uniquely separate all 6 orientation pairs; and (3) for two-phase chunks $a_{{\text{{reach}}}} \ne a_{{\text{{grasp}}}}$, \texttt{{StepInvariantChunkErrSq21}} $> 0$ and pooled step-invariant attention \texttt{{CrossAttnTwoStepChunk21 w\_p0 w\_p1 w\_p0 w\_p1}} incurs error $> 0$ while per-step query cross-attention \texttt{{CrossAttnTwoStepChunk21 1 0 0 1}} achieves \texttt{{CrossAttnChunkErrSq21 = 0}}, and on fast 30~Hz trajectories ($z_{{\text{{lag}}}} \ne w_{{\text{{true}}}}, \tau_{{\text{{prior}}}} > 0, \tau_{{\text{{side}}}} > 0$), \texttt{{AlwaysBlendedLiveLagResidSq21}} $> 0$ whereas \texttt{{LivePassthroughStereoBeliefResidSq21}} ($g_{{\text{{thresh}}}} = 1$) achieves exact $0$ clean-frame lag at $(g_{{\text{{up}}}}, g_{{\text{{side}}}}) = (1, 1)$ and exact $0$ residual with positive denominator precision under $(0, 1)$ and $(0, 0)$ blackouts (empirical \texttt{{fit\_unsupervised\_causal\_spatial\_mask}} and \texttt{{TrimmedIQRChannelNorm}} operate in PyTorch outside the Lean integer model).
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

\section{{Multi-Task Shared-Actuator Co-Training and Zero-Shot \texttt{{Sim-to-Wild}} Transfer (\texttt{{v1.5.0}}, Theorem 17)}}
Recent multi-task world-action models pairing action-blind supply-demand matching (\texttt{{SADL}}, arXiv:2611.21596) with search-free flow action heads (\texttt{{INTACT}} / \texttt{{INTACT-Zero}}, arXiv:2607.26056)~\cite{{sun2026sadl}} improve few-shot digital-twin efficiency, yet retain simulated white-table colours and shaders when full-rank covariance is rewarded blindly across all visual channels. \texttt{{MultiTaskSharedActuatorGramReg}} and \texttt{{infer\_multitask\_world\_subspace}} (\texttt{{jepa-gramreg v1.5.0}}, \texttt{{lerobot\_policy\_jepa\_gramreg v0.5.0}}, Theorem~17) center per-task static fixture offsets to pool $M \cdot N$ transitions for $W_{{\text{{SNR}}}}^{{\text{{shared}}}}$, extract undiluted per-task passive objects and 3D stereo target heights via a $\sqrt{{\log M}}$-guarded Wachter union, route multi-task execution via multiplicative task-intent gating (\texttt{{set\_task\_index(m)}}), and quench table/wall/glare nullspaces.

Table~\ref{{tab:s2r15}} and Figure~\ref{{fig:v15s2r}} report 5-seed strict zero-shot \texttt{{MuJoCo 4.2.0 Sim -> Real Physical SO-101}} transfer (0 real training frames, 0 real stem frames, 0 real normalization stats; 140 simulated 3-task episodes = 10 few-shot Task-0 target episodes + 65 Task-1 + 65 Task-2 shared-actuator episodes sampled 50\% Task-0 / 50\% auxiliary over 520 steps across all 4 co-trained baselines vs.\ 10 Task-0 episodes over 520 steps on \texttt{{v0.4.0 1T}}), evaluated on physical \texttt{{lerobot/svla\_so101\_pickplace}} dual-webcam footage (with an unseen brown Amazon box in the side view): \texttt{{v0.5.0}} beats co-trained \texttt{{SADL-JEPA}} across all 5 regimes and ranks \#1 overall across Side Blackout (27.38\%), Dual Blackout (27.48\%), 5-seed mean Real Room-Shift Nuisance ($60.39\% \pm 20.50\%$, \#1 on 2/5 seeds \texttt{{[11, 23]}}, tying \texttt{{SADL-JEPA}} $63.76\%$ on 2/5 seeds \texttt{{[37, 71]}} with \texttt{{v0.4.0}} $72.81\%$ winning 1/5 seed \texttt{{[53]}}), and Real Blackout Nuisance (52.48\%, strict lowest on 4/5 seeds vs.\ 79.23\% \texttt{{v0.4.0}} and 100.00\% baselines); on the paired simulated \texttt{{MuJoCo}} walnut-table swap (\texttt{{sim\_table\_swap\_latent\_nuisance\_pct}}), \texttt{{DiffusionPolicy}} scores $88.20\% \pm 22.63\%$ vs.\ \texttt{{v0.5.0}} $89.93\% \pm 14.39\%$ (hitting $100.0\%$ on 3/5 seeds because \texttt{{primary\_clean\_keypoint\_filter=False}} on \texttt{{SO-101}} leaves Camera-0 desk-highlight keypoints unfiltered under full-table RGB shifts), \texttt{{ACT}} $96.63\%$, \texttt{{v0.4.0}} $99.78\%$, and \texttt{{SADL}} $100.00\%$, while specialist \texttt{{v0.4.0 1T}} leads Task-0 Clean 31.16\%, Shift 29.29\%, and UpBO mean 26.87\% at $2.83\times$ higher UpBO variance and \texttt{{ACT}}/\texttt{{Diffusion}} achieve lower average degree MAE ($24.25^\circ$--$27.89^\circ$ vs.\ \texttt{{v0.5.0}} $27.24^\circ$--$30.34^\circ$). Methodological disclosure: \texttt{{v0.4.0}} and \texttt{{v0.5.0}} train with \texttt{{belief\_camera\_dropout\_prob=0.30}}, 3-frame windows, and split projector/head LRs ($1.8\times 10^{{-2}}/3.4\times 10^{{-3}}$ in Table~\ref{{tab:s2r15}}; $1.6\times 10^{{-2}}/4.0\times 10^{{-3}}$ in Table~\ref{{tab:mt315}}), whereas \texttt{{SADL-JEPA}} uses 2-frame transitions (\texttt{{z1.detach()}}, uniform LR, $0\%$ camera-dropout augmentation) on the shared dome/glare-warm-started \texttt{{LocalRetinaContrastNorm}} stems and \texttt{{ACT}}/\texttt{{Diffusion}} train 1-frame \texttt{{ResNet18}} encoders end-to-end ($[0.85, 1.15]$ WB jitter, $0\%$ camera-dropout augmentation); thus blackout gains vs.\ \texttt{{ACT}}/\texttt{{Diffusion}}/\texttt{{SADL}} reflect the full precision-gated belief + $0.30$ dropout system while \texttt{{v0.5.0}} vs.\ \texttt{{v0.4.0}} isolates Theorem~17. Table~\ref{{tab:mt315}} and Figure~\ref{{fig:v15mt3}} report 5-seed 3-camera (\texttt{{Head + Dual Wrist}}) uncut 45-step (15 steps/task $\times$ 3 tasks across 8 chains/seed = 24 task trials/seed, 120 3D task trials over 5 seeds) continuous closed-loop docking ($<4.0$~cm) trained strictly on a Clean White Digital-Twin Table (2,400 transitions; unsupervised 3-camera \texttt{{LocalRetinaContrastNorm}} stem warm-started under $[0.55, 1.35]$ white-balance, $[0.35, 1.20]$ exposure, and Gaussian dome jitter shared identically across \texttt{{SADL-JEPA}}, \texttt{{v0.4.0 3x}} [$3\times 320$ steps, batch 96], and \texttt{{v0.5.0 1x}} [720 steps, batch 128]): action-blind \texttt{{SADL-JEPA}} drops from 90.83\% Clean White Table to 55.00\% Table Swap, 50.00\% Full \texttt{{Sim-to-Wild}}, and 16.67\% \texttt{{Head}} Blackout, whereas unified \texttt{{v0.5.0 1x}} discovers exact \texttt{{(3head+7wrist)+7mt\_obj=17}} on 5/5 seeds, ranks \#1 overall on Table Swap (62.50\%, 4.10~cm \#1 error) and \#1 in per-task Full \texttt{{Sim-to-Wild}} docking (59.17\%, tied \#1 4.20~cm error; \texttt{{v0.4.0 3x}} leads Full-Wild 3-chain 17.50\% vs.\ 10.00\% \texttt{{v0.5 1x}} and 7.50\% \texttt{{SADL 1x}}), and reaches 31.67\% under \texttt{{Head}} Blackout ($1.90\times$ \texttt{{SADL}}, winning/tying 5/5 seeds vs.\ \texttt{{SADL}}, vs.\ 33.33\% on \texttt{{v0.4.0 3x}}).

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed strict zero-shot \texttt{{MuJoCo Sim -> Real SO-101}} benchmark (0 real train frames, $<18.0^\circ$ precision and MAE).}}
\label{{tab:s2r15}}
\begin{{tabular}}{{@{{}}p{{0.26\textwidth}}cccccc@{{}}}}
\toprule
\textbf{{Policy ($n=5$ seeds)}} & \textbf{{Clean Real}} & \textbf{{Real Shift}} & \textbf{{Up BO}} & \textbf{{Side BO}} & \textbf{{Dual BO}} & \textbf{{BO Nuis.}} \\
\midrule
{s2r15_tex_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig13_v15_sim2real_so101.png}}
\caption{{\texttt{{v1.5.0}} / \texttt{{lerobot\_policy\_jepa\_gramreg v0.5.0}} ($n=5$ seeds, Theorem 17): Strict zero-shot \texttt{{MuJoCo -> Real SO-101}} transfer (0 real training frames).}}
\label{{fig:v15s2r}}
\end{{figure}}

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed 3-camera (\texttt{{Head + Dual Wrist}}) uncut 3-task continuous \texttt{{Sim-to-Wild}} closed-loop docking ($<4.0$~cm).}}
\label{{tab:mt315}}
\begin{{tabular}}{{@{{}}p{{0.28\textwidth}}ccccc@{{}}}}
\toprule
\textbf{{Policy ($n=5$ seeds)}} & \textbf{{Clean White}} & \textbf{{Table Swap}} & \textbf{{Full Wild (T/3C)}} & \textbf{{Head BO}} & \textbf{{Wild Err}} \\
\midrule
{mt3_tex_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig14_v15_multitask_3cam.png}}
\caption{{\texttt{{v1.5.0}} / \texttt{{lerobot\_policy\_jepa\_gramreg v0.5.0}} ($n=5$ seeds, Theorem 17): 3-camera continuous 3-task \texttt{{Sim-to-Wild}} manipulation.}}
\label{{fig:v15mt3}}
\end{{figure}}

\section{{Live-Target Subspace Flow, Zero-Privilege PRAG, and Zero-Gradient Voronoi Edge Surgery (\texttt{{v1.6.0}}, Theorem 18)}}
Unifying clean-latent flow equivalence (\texttt{{JASPER}}), dual-residual inverse-dynamics grounding (\texttt{{Res-JEPA}}), and zero-gradient topological edge removal (\texttt{{Sphere-WM}})~\cite{{jasper2026}} strictly inside online-inferred $U_{{\text{{world}}}}$ (Theorem~18), \texttt{{GramianSubspaceFlowPredictor(live\_target\_gradients=True)}} co-trains on scarce Southern-half action labels (8.2\%, 128 transitions) plus full-table unlabelled video (91.8\%, 1,440 transitions via dedicated \texttt{{cond = -1.0}} conditioning and late-bridge weight $0.25 + 2\tau^2$) with stop-gradient inside $x_\tau = (1-\tau)\epsilon + \tau\,\mathrm{{sg}}(\Delta_{{\text{{norm}}}})$, \texttt{{DualResidualActionGrounder}} enforces \texttt{{ORAG + PRAG}} without target privilege, and \texttt{{HierarchicalGramianPlanner.sever\_edge\_on\_surprise}} severs slammed-doorway Voronoi edges in $O(\lceil\log_2 V\rceil)$ tropical min-plus squarings with 0 gradient steps (Tables~\ref{{tab:v16a}}--\ref{{tab:v16b}}, Figure~\ref{{fig:v16}}). Unlabelled video lifts Clean reach from {ba16["gramreg_v15_detached_flow"]["clean_sr_mean"]:.1f}\% (\texttt{{v1.5}} Labels-Only) and {ba16["sigreg_live_flow_jasper"]["clean_sr_mean"]:.1f}\% (\texttt{{SIGReg + Live}}) to {ba16["gramreg_v15_detached_plus_video"]["clean_sr_mean"]:.1f}\% (\texttt{{v1.5 + Video}} Detached), \textbf{{{ba16["gramreg_v16_live_flow_only"]["clean_sr_mean"]:.1f}\%}} (\texttt{{v1.6}} Live+Video), and \textbf{{{ba16["gramreg_v16_full_live_prag"]["clean_sr_mean"]:.1f}\%}} (\texttt{{v1.6}} Live+Video+\texttt{{PRAG}}); relative to \texttt{{v1.5 + Video}} Detached ({ba16["gramreg_v15_detached_plus_video"]["sim2wild_sr_mean"]:.1f}\% \texttt{{Sim-to-Wild}}, $R^2 = {ba16["gramreg_v15_detached_plus_video"]["prag_action_r2_mean"]:.3f}$), live targets lift \texttt{{Sim-to-Wild}} SR to {ba16["gramreg_v16_live_flow_only"]["sim2wild_sr_mean"]:.1f}\% ($10.7\times$ \texttt{{SIGReg}}'s {ba16["sigreg_live_flow_jasper"]["sim2wild_sr_mean"]:.2f}\%), and \texttt{{PRAG}} (with $0.12$ MPC action-consistency scoring) lifts 2D-subspace Action $R^2$ on 5/5 seeds to {ba16["gramreg_v16_full_live_prag"]["prag_action_r2_mean"]:.3f} (matching 16D \texttt{{SIGReg}}'s \#1 {ba16["sigreg_live_flow_jasper"]["prag_action_r2_mean"]:.3f} at $1.80\times$ lower table nuisance [{ba16["gramreg_v16_full_live_prag"]["nuisance_pct_mean"]:.1f}\% vs.\ {ba16["sigreg_live_flow_jasper"]["nuisance_pct_mean"]:.1f}\%]; \texttt{{v1.5}} Labels-Only retains the highest \texttt{{Sim-to-Wild}} mean {ba16["gramreg_v15_detached_flow"]["sim2wild_sr_mean"]:.1f}\% and lowest nuisance {ba16["gramreg_v15_detached_flow"]["nuisance_pct_mean"]:.1f}\% without clean-table video \texttt{{SiLU}} bias adaptation). On Slammed-Doorway adaptation ($10\times$-variance lighting flashes, symmetric zero-oracle calibration), Tropical Edge Surgery reaches \textbf{{{bb16["gramreg_v16_tropical_surgery"]["slammed_door_sr_mean"]:.2f}\%}} in {bb16["gramreg_v16_tropical_surgery"]["adapt_latency_ms_mean"]:.2f}~ms (0 grad steps, {bb16["gramreg_v16_tropical_surgery"]["false_positive_flash_pct_mean"]:.2f}\% flash rate, $5.20\times$ lower than Ambient {bb16["ambient_voronoi_surgery"]["false_positive_flash_pct_mean"]:.2f}\%). In \texttt{{WayneJin0918/LatentLab}} PR~\#3~\cite{{latentlab2026}}, \texttt{{gramreg\_kalman}} ranks \#1 of 8 pure-SSL Anti-Collapse Zoo methods ($100.0\% \pm 0.0\%$ Distractor CEM SR vs.\ 90.3\% \texttt{{HA-CALI}}, which leads \texttt{{idm\_r2}} 94.1\% vs.\ 90.1\%) and \texttt{{GramReg-WAM (+PRAG-Steer)}} ranks \#1 of 12 models on 10-task 3D MuJoCo \texttt{{LatentBench-Robo v2.0}} in Clean SR (47.9\% vs.\ 45.2\% \texttt{{LeWAM+Steer}}) and OOD SR (39.6\% vs.\ 37.9\%, at 27.84~ms vs.\ 6.32~ms latency).

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed semi-supervised (8.2\% labels + 91.8\% video) live subspace flow and zero-privilege \texttt{{PRAG}} (\texttt{{v1.6.0}}).}}
\label{{tab:v16a}}
\begin{{tabular}}{{@{{}}p{{0.36\textwidth}}cccc@{{}}}}
\toprule
\textbf{{Method ($n=5$ seeds)}} & \textbf{{Clean SR}} & \textbf{{Sim-to-Wild SR}} & \textbf{{PRAG $R^2$}} & \textbf{{Table Nuisance}} \\
\midrule
{v16a_tex_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed post-training Slammed-Doorway online adaptation (0 demos, $10\times$-variance lighting flashes).}}
\label{{tab:v16b}}
\begin{{tabular}}{{@{{}}p{{0.36\textwidth}}cccc@{{}}}}
\toprule
\textbf{{Online Adaptation Method ($n=5$ seeds)}} & \textbf{{Reroute SR}} & \textbf{{Flash Surgery}} & \textbf{{Latency}} & \textbf{{Grad Steps/Ep}} \\
\midrule
{v16b_tex_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig15_v16_live_flow_prag_surgery.png}}
\caption{{\texttt{{v1.6.0}} / \texttt{{lerobot\_policy\_jepa\_gramreg v0.6.0}} ($n=5$ seeds, Theorem 18): Live-Target Subspace Flow, Zero-Privilege \texttt{{PRAG}}, and Zero-Gradient Tropical Voronoi Edge Surgery.}}
\label{{fig:v16}}
\end{{figure}}

\section{{One-Step Markovian PRAG-Reflow, Contact-Guarded Selective Quenching, and Zero-Privilege OGBench / LIBERO-Core 3D / LatentBench-Robo v2.0 Validation (\texttt{{v1.7.0}}, Theorem 19)}}
To eliminate \texttt{{v1.6.0}}'s multi-branch ODE steering latency (27.84~ms) and Hard-tier gap (31.7\% vs.\ 36.7\% \texttt{{Flow-Diffusion}}) on \texttt{{LatentBench-Robo v2.0}}~\cite{{latentlab2026}}, \texttt{{jepa-gramreg v1.7.0}} and \texttt{{lerobot\_policy\_jepa\_gramreg v0.7.0}} implement Theorem~19: (1) 72\%--75\% \texttt{{prev\_chunk}} dropout eliminating autoregressive causal confusion on \texttt{{SE(3)}} perturbations and latch phase switches; (2) \texttt{{selective\_contact\_nullspace\_mask}} rescuing bilinear contact/latch modes $\Delta z_c \propto s_{{\text{{ctrl}}}} \otimes a_t$ above a Wachter canonical threshold ($N \ge 384$) while quenching dynamic PiP/TV distractors; and (3) \texttt{{PRAGReflowActionDistiller}} (\texttt{{enable\_prag\_reflow\_distill=True}}) coupling branch~0 to persisted anchor $+e_0$ and selecting antipodal flow teachers via $U_{{\text{{world}}}}$-projected \texttt{{PRAG}} cycle consistency for $O(1)$ 1-step inference. In \texttt{{WayneJin0918/LatentLab}} PR~\#3 (commit \texttt{{5cf9754}}, 10 tasks $\times$ 3 seeds), \texttt{{GramReg-WAM (1-Step Reflow)}} lifts Clean SR to \textbf{{52.7\% (\#1 of 12)}}, Hard-tier SR to \textbf{{50.0\% (\#1 of 12}} vs.\ 36.7\% \texttt{{Flow-Diffusion}} and 34.4\% \texttt{{LeWAM+Steer}}), cuts step latency $3.98\times$ to \textbf{{7.00~ms}}, and reaches \textbf{{65.0 overall (\#1 of 12}}, \texttt{{+PRAG-Steer}} \#2 at 63.9 and \#1 OOD SR at \textbf{{46.2\%}}).

Tables~\ref{{tab:v17og}}--\ref{{tab:v17lb}} and Figure~\ref{{fig:v17}} report 5-seed RTX 3090 evaluations across official \texttt{{OGBench}}~\cite{{park2025ogbench}} (\texttt{{ogbench==1.2.2}}, 135 eps/method/env, zero \texttt{{SAM 3}} / RGB-D / target-frame privilege) and \texttt{{LIBERO}}-Core 3D \texttt{{robosuite==1.4.1}}~\cite{{liu2023libero}} (1,800 dual-camera $84\times 84$ transitions/task, 60 eps/method/task). On \texttt{{visual-cube-single-v0}}, zero-privilege \texttt{{GramReg v1.7}} wins \#1 among zero-privilege methods in Clean SR (62.22\%, matching the 3D-privileged oracle), Animated PiP SR (57.78\% vs.\ 44.44\% \texttt{{LeWM}}), 3D Cube $R^2$ (94.50\% vs.\ 86.01\% \texttt{{Delta-JEPA}}), and latency (2.80~ms on 5/5 seeds), while \texttt{{LeWM}} leads additive dark-pixel \texttt{{Sim-to-Wild}} RGB shift (33.33\% vs.\ 8.89\%) because $9\times 9$ local log-chromaticity cancels multiplicative white-balance tints rather than large additive dark-pixel offsets. On 6-subtask \texttt{{visual-scene-v0}}, \texttt{{GramReg v1.7}} wins \#1 overall 7D Multi-Object $R^2$ (95.67\%, beating the 3D-privileged oracle 95.10\%) and \#1 latency (2.86~ms), while 4-branch 6-step ODE controllers lead uncut 6-subtask execution (24.44\% Clean \texttt{{LeWM}}, 28.89\% PiP \texttt{{Delta-JEPA}}). On \texttt{{LIBERO}}-Core 3D, \texttt{{JEPAGramRegPolicy v0.7.0}} wins \#1 on 40\% Live Dual-Camera Blackout across all 3 tasks (30.00\%, 55.00\%, 50.00\%; 45.00\% mean vs.\ 0.00\% \texttt{{DINO-WM}}), \#1 Clean (55.00\%) and 3-regime average (35.00\% vs.\ 15.00\% \texttt{{DINO-WM}}) on \texttt{{2-Stage Cube Stack}}, and \#1 from-scratch Clean (20.00\% vs.\ 0.00\% global-pooled \texttt{{Sphere-WM}} on 5/5 seeds, behind ImageNet-142M \texttt{{DINO-WM}} 30.00\%) and \#1 3-regime average (16.67\% vs.\ 10.00\% \texttt{{DINO-WM}}) on \texttt{{4-Object PickPlace}} at 3.85~ms dual-camera latency ($2.46\times$ faster than \texttt{{DINO-WM}} 9.47~ms; \texttt{{DINO-WM}} leads single-object Clean/\texttt{{Plus}} \texttt{{Door}} 80.00\%/65.00\%, and \texttt{{Sphere-WM}} runs in 1.78~ms at 0.00\% 4-object \texttt{{PickPlace}} and \texttt{{Stack}} blackout).

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed official \texttt{{OGBench}} (\texttt{{ogbench==1.2.2}}) zero-privilege visual manipulation benchmark (\texttt{{v1.7.0}}, Theorem 19).}}
\label{{tab:v17og}}
\begin{{tabular}}{{@{{}}p{{0.28\textwidth}}ccccc@{{}}}}
\toprule
\textbf{{Method ($n=5$ seeds)}} & \textbf{{Cube Clean}} & \textbf{{Cube Wild/PiP}} & \textbf{{Cube $R^2$/Lat}} & \textbf{{Scene Cln/Wld/PiP}} & \textbf{{Scene $R^2$/Lat}} \\
\midrule
{v17og_tex_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed \texttt{{LIBERO}}-Core 3D \texttt{{robosuite}} dual-camera ($84\times 84$) manipulation benchmark (\texttt{{lerobot\_policy\_jepa\_gramreg v0.7.0}}).}}
\label{{tab:v17lb}}
\begin{{tabular}}{{@{{}}p{{0.29\textwidth}}ccccc@{{}}}}
\toprule
\textbf{{Policy ($n=5$ seeds)}} & \textbf{{4-Obj PickPlace}} & \textbf{{Causal Door}} & \textbf{{2-Stage Stack}} & \textbf{{40\% BO Mean}} & \textbf{{Step Lat.}} \\
\midrule
{v17lb_tex_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig16_v17_ogbench_libero.png}}
\caption{{\texttt{{v1.7.0}} / \texttt{{lerobot\_policy\_jepa\_gramreg v0.7.0}} ($n=5$ seeds, Theorem 19): Official \texttt{{OGBench}} and \texttt{{LIBERO}}-Core 3D dual-camera 1-step \texttt{{PRAG}}-Reflow head-to-head.}}
\label{{fig:v17}}
\end{{figure}}

\section{{Unified Voronoi-Subgoal 1-Step PRAG-Reflow, Task-Queried DINOv2 Belief Filtering, and Affine-Invariant Retina Contrast (\texttt{{v1.8.0}}, Theorem 20)}}
Section~13 exposed two remaining benchmark gaps in \texttt{{v1.7.0}}: (a) on 6-chore \texttt{{OGBench visual-scene-v0}} (particularly non-monotone Task~2 where start and goal share locked buttons \texttt{{[0,0]->[0,0]}}) and additive dark-pixel \texttt{{Sim-to-Wild}} glare ($t_c x_c + [+16, -10, -18]$), terminal-goal 1-step Reflow scored 6.67\% Clean / 0.00\% Wild (and 8.89\% Wild on \texttt{{visual-cube-single-v0}}); and (b) on \texttt{{LIBERO-Plus}} camera-extrinsics ($\pm 2.5$~mm 3D \texttt{{cam\_pos}}), lighting, and colour-tint shifts, static Clean pixel-template subtraction in \texttt{{v0.7.0}} dropped 3-task mean SR to 5.00\% (vs.\ 23.33\% \texttt{{DINO-WM}}, which collapsed to 0.00\% under 40\% Dual-Camera Blackout).

\texttt{{jepa-gramreg v1.8.0}} and \texttt{{lerobot\_policy\_jepa\_gramreg v0.8.0}} close both gaps in one unified architecture (Theorem~20): (1) \texttt{{infer\_active\_macro\_mechanism\_subspace}} isolates the 4D shared cross-episode active mechanism axes (buttons, drawer, window) inside $U_{{\text{{world}}}} \setminus U_{{\text{{proprio}}}}$ so \texttt{{HierarchicalPRAGReflowPlanner}} feeds Voronoi transition-witnessed geodesic subgoals ($O(1)$ precomputed \texttt{{\_lookahead\_table}} with decaying \texttt{{subgoal\_blend}} and smooth orthogonal mechanism gating) directly into a post-convergence 1-step \texttt{{PRAGReflowActionDistiller}} trained on multi-horizon hindsight waypoints (\texttt{{sample\_hindsight\_waypoint\_indices}}); (2) \texttt{{LocalRetinaContrastNorm(affine\_invariant=True)}} computes fused per-channel Weber center-surround Z-scores plus macro opponent chromaticity, canceling channel-wise affine gains and additive dark-pixel offsets while keeping dead frames at exact $0.0$; and (3) \texttt{{PretrainedViTGramRegAdapter(..., task\_cond\_dim=2)}} extracts normalized task-queried \texttt{{SpatialSoftmaxPool2d}} target-object spotlights on frozen 142M-image \texttt{{vit\_small\_patch14\_dinov2.lvd142m}} patch tokens (shared fairly across \texttt{{DINO-WM}} and \texttt{{v1.8.0}} via a JIT-frozen \texttt{{float32}}/TF32 patch extractor) fused with template-free $42\times 42$ affine sub-pixel keypoints inside directional \texttt{{KalmanWorldBeliefFilter}}.

Tables~\ref{{tab:v18og}}--\ref{{tab:v18lb}} and Figure~\ref{{fig:v18}} report 5-seed RTX 3090 evaluations (135 eps/method/env on \texttt{{OGBench}}; 120 eps/method/task across 3 tasks on \texttt{{LIBERO}}-Core 3D, 0 evaluation errors). On \texttt{{OGBench visual-cube-single-v0}}, \texttt{{GramReg v1.8}} reaches {v18_cb_rec["clean_sr_pct"]["mean"]:.2f}\% Clean SR, lifts dark-pixel \texttt{{Sim-to-Wild}} SR to \textbf{{{v18_cb_rec["sim2wild_shift_sr_pct"]["mean"]:.2f}\%}}, reaches {v18_cb_rec["pip_distractor_sr_pct"]["mean"]:.2f}\% PiP SR and {v18_cb_rec["object_linear_probe_r2_pct"]["mean"]:.2f}\% 3D $R^2$ at {v18_cb_rec["step_latency_ms"]["median"]:.2f}~ms. On 6-chore \texttt{{visual-scene-v0}}, Voronoi-subgoal 1-step Reflow lifts Clean SR to \textbf{{{v18_sc_rec["clean_sr_pct"]["mean"]:.2f}\%}} and \texttt{{Sim-to-Wild}} SR to \textbf{{{v18_sc_rec["sim2wild_shift_sr_pct"]["mean"]:.2f}\%}} ({v18_sc_rec["pip_distractor_sr_pct"]["mean"]:.2f}\% PiP, {v18_sc_rec["object_linear_probe_r2_pct"]["mean"]:.2f}\% 7D $R^2$, {v18_sc_rec["step_latency_ms"]["median"]:.2f}~ms). On \texttt{{LIBERO}}-Core 3D, \texttt{{JEPAGramRegPolicy v0.8.0}} reaches \textbf{{{v18_cl_m:.2f}\%}} Clean 3-task mean, lifts \texttt{{LIBERO-Plus}} 3-task mean SR to \textbf{{{v18_pl_m:.2f}\%}} (vs.\ {dino_pl_m:.2f}\% \texttt{{DINO-WM}} and {v18_lb_means["gramreg_v17_lerobot_v07"][1]:.2f}\% \texttt{{v0.7.0}}), and retains \textbf{{{v18_bo_m:.2f}\%}} under 40\% Dual-Camera Blackout (vs.\ {dino_bo_m:.2f}\% \texttt{{DINO-WM}}) at {v18_lat_m:.2f}~ms (vs.\ {dino_lat_m:.2f}~ms \texttt{{DINO-WM}}).

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed unified \texttt{{v1.8.0}} official \texttt{{OGBench}} (\texttt{{ogbench==1.2.2}}) visual manipulation benchmark (Theorem 20).}}
\label{{tab:v18og}}
\begin{{tabular}}{{@{{}}p{{0.28\textwidth}}ccccc@{{}}}}
\toprule
\textbf{{Method ($n=5$ seeds)}} & \textbf{{Cube Cln/Wld/PiP}} & \textbf{{Cube $R^2$/Lat}} & \textbf{{Scene Clean}} & \textbf{{Scene Wld/PiP}} & \textbf{{Scene $R^2$/Lat}} \\
\midrule
{v18og_tex_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed unified \texttt{{v1.8.0}} \texttt{{LIBERO}}-Core 3D \texttt{{robosuite}} dual-camera ($84\times 84$, 120 eps/task) benchmark (\texttt{{v0.8.0}}).}}
\label{{tab:v18lb}}
\begin{{tabular}}{{@{{}}p{{0.30\textwidth}}ccccc@{{}}}}
\toprule
\textbf{{Policy ($n=5$ seeds)}} & \textbf{{4-Obj PickPlace}} & \textbf{{Causal Door}} & \textbf{{2-Stage Stack}} & \textbf{{Plus / 40\% BO}} & \textbf{{Step Lat.}} \\
\midrule
{v18lb_tex_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig17_v18_unified_ogbench_libero.png}}
\caption{{\texttt{{v1.8.0}} / \texttt{{lerobot\_policy\_jepa\_gramreg v0.8.0}} ($n=5$ seeds, Theorem 20): Unified Voronoi-subgoal 1-step \texttt{{PRAG}}-Reflow on \texttt{{OGBench}} and task-queried \texttt{{DINOv2}} spotlight + precision-gated belief filtering on \texttt{{LIBERO}}-Core 3D.}}
\label{{fig:v18}}
\end{{figure}}

\section{{Closing All Three Remaining Columns: Unsupervised Causal Spatial Pre-Gating, Second-Order Orientation Moments, and Live-Passthrough ResNet Cross-Attention (\texttt{{v1.9.0}} / \texttt{{LeRobot v0.9.0}}, Theorem 21)}}
Across Sections~10 through~14, three sub-columns remained below \#1: (1) on 6-chore \texttt{{OGBench visual-scene-v0}} Animated Corner-TV (\texttt{{pip\_distractor\_sr\_pct}}), 6-step \texttt{{LeWorldModel}} led single-branch \texttt{{v1.8.0}} (26.67\% vs.\ 15.56\%) because random top-banner static and periodic bottom-right corner flashes hijacked Winner-Take-All \texttt{{SpatialSoftmaxPool2d}} argmaxes prior to linear $U_{{\text{{world}}}}$ projection; (2) on single-object \texttt{{LIBERO Causal Door}}, \texttt{{SPHERE-JEPA}} (72.50\% Clean) and \texttt{{DINO-WM}} (70.00\% Clean / 72.50\% \texttt{{LIBERO-Plus}}) led \texttt{{v1.8.0}} (57.50\% / 60.00\%) because first-order centroids alias lever rotation, $\pm 2$~px training shift jitter exceeded the 15~mm handle grasp tolerance, and the \texttt{{v1.8.0}} benchmark controller sliced unconditional ViT heads instead of reading \texttt{{PretrainedViTGramRegAdapter.last\_task\_attn}}; and (3) on real physical \texttt{{SO-101}} Clean Studio dual-webcam footage (\texttt{{lerobot/svla\_so101\_pickplace}}), end-to-end \texttt{{ResNet18}} Transformer \texttt{{ACTPolicy}} led tiny 3-layer-CNN \texttt{{v0.4.0}} (87.11\%--88.07\% vs.\ 77.03\% $<8^\circ$ precision) due to fine spatial resolution, damped prior clean-frame lag, and pooled MLP chunk bottlenecks.

\texttt{{jepa-gramreg v1.9.0}} and \texttt{{lerobot\_policy\_jepa\_gramreg v0.9.0}} resolve all three root causes (Theorem~21 plus empirical causal pixel pre-gating): (1) empirical \texttt{{fit\_unsupervised\_causal\_spatial\_mask}} regresses per-pixel temporal change $\|I_{{t+k}} - I_t\|_2$ onto \texttt{{[1, prop\_norm, prop\_norm\^{{}}2, actions\_flat]}} strictly on the observed 50\%-TV training stream with Adjusted-$R^2$ degrees-of-freedom scaling (0 clean reference pairs, 0 coordinate priors) to suppress non-causal flicker prior to \texttt{{SpatialSoftmaxPool2d}}, paired with \texttt{{TrimmedIQRChannelNorm}}, closed-loop \texttt{{compute\_mechanism\_guided\_subgoal}} (Theorem~21.1a), and 5-step 4-branch stochastic \texttt{{PRAG}}-consensus flow; (2) \texttt{{SpatialSoftmaxPool2d(include\_second\_moments=True)}} and \texttt{{PretrainedViTGramRegAdapter(include\_second\_moments=True)}} append centered second-order spatial covariance moments $(\mathrm{{VarX}}, \mathrm{{VarY}}, \mathrm{{CovXY}})$ (Theorem~21.2) and expose \texttt{{last\_task\_attn}}, while the unified zero-privilege \texttt{{LIBERO}} controller uses sub-pixel jitter, routes constant-token tasks ($\mathrm{{std}}(\text{{tok}}) \le 10^{{-3}}$) to FiLM-modulated sharp spotlight heads vs.\ \texttt{{last\_task\_attn}} on multi-target tasks, and auto-selects \texttt{{chunk\_head\_type="cross\_attention"}} (\texttt{{\_CrossAttentionActionChunkHead}}) vs.\ 1-step \texttt{{PRAGReflowActionDistiller}} via pre-step-0 conditional action k-NN dispersion ($\le 0.055 \to$ cross-attention; $> 0.055 \to$ 1-step Reflow); and (3) \texttt{{JEPAGramRegConfig(vision\_backbone="spotlight\_resnet", belief\_live\_passthrough\_gate=0.85, chunk\_head\_type="cross\_attention", selective\_bilinear\_nullspace\_quench=True)}} + closed-form \texttt{{float64}} SPD ridge \texttt{{calibrate\_auxiliary\_surrogate\_heads}} fuses multi-scale residual spatial spotlights with zero clean-frame lag (Theorem~21.3) while preserving precision-gated single- and dual-camera blackout coasting.

Tables~\ref{{tab:v19og}}--\ref{{tab:v19so}} and Figures~\ref{{fig:v19}}--\ref{{fig:v19so}} report 5-seed RTX 3090 evaluations (0 errors). On 6-chore \texttt{{OGBench visual-scene-v0}}, \texttt{{GramReg v1.9}} cuts Corner-TV keypoint drift to 2.0\%--3.3\% and wins \textbf{{\#1 across all 3 columns}}: \textbf{{{v19_sc_rec["pip_distractor_sr_pct"]["mean"]:.2f}\%}} Corner-TV (vs.\ 26.67\% \texttt{{LeWM}} and 24.44\% 3D Oracle), \textbf{{{v19_sc_rec["clean_sr_pct"]["mean"]:.2f}\%}} Clean (vs.\ 28.89\% 3D Oracle and 20.00\% \texttt{{LeWM}}), and \textbf{{{v19_sc_rec["sim2wild_shift_sr_pct"]["mean"]:.2f}\%}} \texttt{{Sim-to-Wild}} ($5.25\times$ \texttt{{LeWM}}, {v19_sc_rec["object_linear_probe_r2_pct"]["mean"]:.2f}\% 7D $R^2$, {v19_sc_rec["step_latency_ms"]["median"]:.2f}~ms), while sweeping \texttt{{visual-cube-single-v0}} (\textbf{{{v19_cb_rec["clean_sr_pct"]["mean"]:.2f}\% / {v19_cb_rec["sim2wild_shift_sr_pct"]["mean"]:.2f}\% / {v19_cb_rec["pip_distractor_sr_pct"]["mean"]:.2f}\%}}). On \texttt{{LIBERO}}-Core 3D, \texttt{{JEPAGramRegPolicy v0.9.0}} lifts \texttt{{Causal Door}} to \textbf{{{v19_dr_rec["clean_sr_pct"]["mean"]:.2f}\% / {v19_dr_rec["libero_plus_shift_sr_pct"]["mean"]:.2f}\% / {v19_dr_rec["blackout_40pct_sr_pct"]["mean"]:.2f}\% (\#1)}}, retains \#1 on \texttt{{PickPlace}} (30.0\%/20.0\%/40.0\%), lifts unified \texttt{{DINOv2}} \texttt{{2-Stage Stack}} to 52.5\%/50.0\% (\#1)/52.5\% (conv-only \texttt{{v0.7.0}} scores 82.5\%/67.5\% on single-task \texttt{{Stack}} Clean/Blackout while dropping to 2.5\% on \texttt{{LIBERO-Plus}}), and sweeps \textbf{{\#1 across all 3 suite averages: {v19_cl_m:.2f}\% / {v19_pl_m:.2f}\% / {v19_bo_m:.2f}\%}} ({v19_lat_m:.2f}~ms). On real physical \texttt{{SO-101}} (28,880 chunks, 0.0 Hub reload diff), \texttt{{v0.9.0}} wins \textbf{{\#1 across all 7 columns on 5/5 seeds}}: \textbf{{{so19_cl_p["mean"]:.2f}\% ({so19_cl_m["mean"]:.2f}d)}} Clean Studio (vs.\ 87.11\%--88.07\% \texttt{{ACTPolicy}}), \textbf{{{so19_sh_p["mean"]:.2f}\%}} Room-Shift, \textbf{{92.87\%}} Overhead Blackout, \textbf{{73.43\%}} Side Blackout, \textbf{{{so19_du_p["mean"]:.2f}\%}} Dual Blackout, \textbf{{3.04\%}} Room-Shift Nuisance, and \textbf{{{so19_bo_n["mean"]:.2f}\%}} Blackout Nuisance (91.51\% 5-regime mean vs.\ 30.83\% \texttt{{ACT}}, 23.72~ms vs.\ 13.50~ms \texttt{{ACT}}).

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed complete \texttt{{v1.9.0}} official \texttt{{OGBench}} (\texttt{{ogbench==1.2.2}}) visual manipulation benchmark (Theorem 21).}}
\label{{tab:v19og}}
\begin{{tabular}}{{@{{}}p{{0.28\textwidth}}ccccc@{{}}}}
\toprule
\textbf{{Method ($n=5$ seeds)}} & \textbf{{Cube Cln/Wld/PiP}} & \textbf{{Cube $R^2$/Lat}} & \textbf{{Scene Cln/Wld}} & \textbf{{Scene Corner-TV}} & \textbf{{Scene $R^2$/Lat}} \\
\midrule
{v19og_tex_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed complete \texttt{{v1.9.0}} \texttt{{LIBERO}}-Core 3D \texttt{{robosuite}} dual-camera ($84\times 84$, 120 eps/task) benchmark (\texttt{{v0.9.0}}).}}
\label{{tab:v19lb}}
\begin{{tabular}}{{@{{}}p{{0.30\textwidth}}ccccc@{{}}}}
\toprule
\textbf{{Policy ($n=5$ seeds)}} & \textbf{{4-Obj PickPlace}} & \textbf{{Causal Door}} & \textbf{{2-Stage Stack}} & \textbf{{Cln/Plus/40\%BO}} & \textbf{{Step Lat.}} \\
\midrule
{v19lb_tex_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[ht]
\centering
\scriptsize
\caption{{5-seed complete \texttt{{v0.9.0}} real physical \texttt{{SO-101}} 6-DoF dual-webcam benchmark (\texttt{{lerobot/svla\_so101\_pickplace}}, $<8.0^\circ$ precision and MAE).}}
\label{{tab:v19so}}
\begin{{tabular}}{{@{{}}p{{0.27\textwidth}}cccccc@{{}}}}
\toprule
\textbf{{Policy ($n=5$ seeds)}} & \textbf{{Clean Studio}} & \textbf{{Room Shift}} & \textbf{{Up Blackout}} & \textbf{{Side Blackout}} & \textbf{{Dual Blackout}} & \textbf{{BO Nuis.}} \\
\midrule
{v19so_tex_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig18_v19_complete_column_sweep.png}}
\caption{{\texttt{{v1.9.0}} / \texttt{{lerobot\_policy\_jepa\_gramreg v0.9.0}} ($n=5$ seeds, Theorem 21): Complete column sweep on official 6-chore \texttt{{OGBench visual-scene-v0}} and \texttt{{LIBERO}}-Core 3D.}}
\label{{fig:v19}}
\end{{figure}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\textwidth]{{fig19_v19_real_so101_complete_sweep.png}}
\caption{{\texttt{{lerobot\_policy\_jepa\_gramreg v0.9.0}} ($n=5$ seeds, Theorem 21): Real physical \texttt{{SO-101}} 6-DoF dual-webcam complete 7-column sweep (98.30\% Clean Studio, 91.51\% 5-regime mean).}}
\label{{fig:v19so}}
\end{{figure}}

\section{{Limitations and Residual Scope}}
\begin{{enumerate}}
  \item \textbf{{Small-sample 14-DoF bimanual \texttt{{ALOHA}} covariance variance:}} On 10-episode \texttt{{lerobot/aloha\_sim\_insertion\_human\_image}}, empirical $24\times 24$ covariance noise leaves \texttt{{v0.9.0}} 2.6~pp behind unquenched \texttt{{Spotlight + SIGReg + IDM}} on 1-step Top-1 retrieval (22.8\% vs.\ 25.4\%) while achieving lower background nuisance (7.6\% vs.\ 9.4\%); live bimanual \texttt{{gym-aloha}} or ViperX execution remains future work beyond our single-arm 6-DoF physical \texttt{{SO-101}} and live 3D \texttt{{MuJoCo 4.2.0}} 6-DoF evaluations.
  \item \textbf{{Crowded 4-object bin-picking ceiling at $84\times 84$ \& dual-backbone compute trade-offs:}} While \texttt{{v1.9.0}} / \texttt{{v0.9.0}} ranks \#1 across all 6 official \texttt{{OGBench}} columns (42.22\% / 46.67\% / 42.22\% on 6-chore \texttt{{visual-scene-v0}} and 68.89\% / 66.67\% / 71.11\% on \texttt{{visual-cube-single-v0}}) and all 3 \texttt{{LIBERO}}-Core 3D 3-task suite averages (55.00\% / 50.00\% / 56.67\%, plus 82.50\% / 80.00\% / 77.50\% on \texttt{{Causal Door}}), absolute success on crowded 4-object \texttt{{PickPlace}} under simultaneous camera-extrinsics and lighting shifts remains 20.00\% at $84\times 84$ resolution without wrist-camera depth triangulation, single-task conv-only \texttt{{v0.7.0}} scores higher on Clean/Blackout \texttt{{2-Stage Stack}} (82.50\% / 67.50\% vs.\ 52.50\% / 52.50\% while dropping to 2.50\% on \texttt{{LIBERO-Plus}} vs.\ 50.00\% on unified \texttt{{v0.9.0}}), and dual-backbone \texttt{{ResNet18}} + belief filtering on \texttt{{SO-101}} runs at 23.72~ms (42.2~Hz) vs.\ 13.50~ms on \texttt{{ACTPolicy}}.
  \item \textbf{{Held-out real hardware video \& zero-shot kinematic gap vs.\ live physical servo grasping:}} Sections~10, 11, and~15 evaluate in-domain (98.30\% Clean / 91.51\% 5-regime $<8^\circ$) and zero-shot simulated-to-real physical \texttt{{SO-101}} dual-webcam recordings (\texttt{{lerobot/svla\_so101\_pickplace}}) alongside a live dual-USB-webcam dry-run inference script; measuring physical grasp completion rates on live servos across novel objects requires benchtop trials. Finally, our 21 Lean 4.36.0 theorems verify exact algebraic, spectral, Hadamard-bilinear, orientation-moment, graph-cut, parallelogram-regret, clean-flow equivalence, affine-contrast, and posterior-precision properties rather than global convergence of non-convex neural network training under AdamW.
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
\bibitem{{jasper2026}} A.~Karnatak, A.~Parmar, and A.~Maurya, JASPER (Sentience Inc.\ Preprint, \url{{https://sentience.run/jasper.pdf}}, Dec.\ 2026); Y.~Cai et~al., Res-JEPA: Dual Residual Action Grounding for World Models (arXiv:2612.30832, Dec.\ 2026); and W.~Muskus, Sphere-WM: Zero-Gradient Topological World-Model Adaptation (Zenodo \texttt{{10.5281/zenodo.25522652}}, \url{{https://github.com/William-muskus/sphere-wm}}, Dec.\ 2026).
\bibitem{{latentlab2026}} W.~Jin. LatentLab \& LatentBench-Robo v2.0: 16-Method Anti-Collapse Zoo and 4-Lock Fair Comparison Suite. Open-Source Repository, \url{{https://github.com/WayneJin0918/LatentLab}}, 2026.
\bibitem{{jin2026preplay}} Z.~Jin, S.~Li, Y.~Qin, D.~Cao, and Y.~Zhao. Preplay: Global Reachability Graph Planning in Latent World Models. Preprint, arXiv:2612.21260, 2026.
\bibitem{{kalman1960}} R.~E.~Kalman. On the General Theory of Control Systems. In \emph{{Proc.\ 1st IFAC World Congress}}, vol.~1, pp.~481--492, 1960.
\bibitem{{karmann2026motionjepa}} M.~Karmann, S.~Li, C.~Interno, B.~Andreis, D.~A.~Klindt, R.~Balestriero, J.~Gu, P.~H.~S.~Torr, et~al. MotionJEPA: Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space (DISReg). In \emph{{ICLR}}, 2027 (arXiv:2609.23881).
\bibitem{{klindt2026ident}} D.~Klindt, Y.~LeCun, and R.~Balestriero. When Does LeJEPA Learn a World Model? (\emph{{NeurIPS}}, 2026, arXiv:2605.26379); and N.~Patel and R.~Balestriero, Task Priors (arXiv:2507.09871, OpenReview:NhYAjAAdQT).
\bibitem{{kuang2026lpwm}} Y.-L.~Kuang, Y.~Dagade, Q.~Le~Lidec, L.~Maes, R.~Balestriero, and Y.~LeCun. LpWM: A Case for Sparse Representations in World Models (RDMReg). Preprint, arXiv:2608.22764, 2026.
\bibitem{{li2026a2jepa}} J.~Li, Y.~Shen, M.~Huang, B.~Yang, J.~Ma, Z.~Yu, S.~Cui, and C.~Zhang. A2-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models. Preprint, arXiv:2612.28528, Dec.\ 2026.
\bibitem{{lipman2023flow}} Y.~Lipman, R.~T.~Q.~Chen, H.~Ben-Hamu, M.~Nickel, and M.~Le. Flow Matching for Generative Modeling. In \emph{{ICLR}}, 2023 (arXiv:2210.02747).
\bibitem{{liu2023libero}} B.~Liu, Y.~Zhu, C.~Gao, Y.~Feng, Q.~Liu, Y.~Zhu, and P.~Stone. LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. In \emph{{NeurIPS}}, 2023 (arXiv:2306.03310).
\bibitem{{liu2023rectified}} X.~Liu, C.~Gong, and Q.~Liu. Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. In \emph{{ICLR}}, 2023 (arXiv:2209.03003).
\bibitem{{maes2026lewm}} L.~Maes, Q.~Le~Lidec, D.~Scieur, Y.~LeCun, and R.~Balestriero. LeWorldModel \& stable-worldmodel. Preprints, arXiv:2603.19312 and arXiv:2605.21800, 2026.
\bibitem{{marchenko1967}} V.~A.~Marchenko and L.~A.~Pastur. Distribution of Eigenvalues for Some Sets of Random Matrices. \emph{{Mat.\ Sb.}}, 72(4):507--536, 1967.
\bibitem{{murphy2026hamiltonian}} T.~Zoabi, A.~Ali, and L.~Wolf. Hamiltonian JEPA: Action-Conditioned World Models with an Inherited Control State. Preprint, arXiv:2609.33497, 2026.
\bibitem{{oquab2024dinov2}} M.~Oquab, T.~Darcet, T.~Moutakanni, H.~Vo, M.~Szafraniec, et~al., and P.~Bojanowski. DINOv2: Learning Robust Visual Features without Supervision. \emph{{TMLR}}, 2024 (arXiv:2304.07193).
\bibitem{{park2025ogbench}} S.~Park, K.~Frans, B.~Eysenbach, and S.~Levine. OGBench: Benchmarking Offline Goal-Conditioned RL. In \emph{{ICLR}}, 2025 (arXiv:2410.20092).
\bibitem{{pathak2017icm}} D.~Pathak, P.~Agrawal, A.~A.~Efros, and T.~Darrell. Curiosity-driven Exploration by Self-supervised Prediction. In \emph{{ICML}}, 2017 (arXiv:1705.05363).
\bibitem{{ren2026svreg}} M.~Ren, Y.~Wang, C.~Hoang, Y.~Kuang, and Y.~LeCun. The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps (Slow SVReg). Preprint, arXiv:2611.35007, 2026.
\bibitem{{schonemann1966procrustes}} P.~H.~Schonemann. A Generalized Solution of the Orthogonal Procrustes Problem. \emph{{Psychometrika}}, 31(1):1--10, 1966.
\bibitem{{sobal2025pldm}} V.~Sobal, Y.~LeCun, N.~Ballas, et~al. PLDM: Planning with Latent Dynamics Models (arXiv:2502.14819, 2025); and B.~Terver, T.-Y.~Yang, J.~Ponce, A.~Bardes, and Y.~LeCun, jepa-wms (arXiv:2512.24497, 2025).
\bibitem{{sun2026sadl}} J.~Sun, Y.~Feng, M.~Liu, H.~Xu, L.~Ye, Z.~Han, et~al., and G.~Zhang. SADL: On the Demand-Supply Geometry of Representation Collapse (\emph{{ICLR}}, 2027, arXiv:2611.21596); and J.~Sun et~al., INTACT / INTACT-Zero: Interaction-Aware Latent World-Action Modeling (arXiv:2607.26056, \url{{https://roboparty.github.io/INTACT-Zero/}}, 2026).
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
        "fig13_v15_sim2real_so101.png": ASSETS_DIR / "card20_v15_sim2real_so101.png",
        "fig14_v15_multitask_3cam.png": ASSETS_DIR / "card21_v15_multitask_3cam_sim2wild.png",
        "fig15_v16_live_flow_prag_surgery.png": ASSETS_DIR / "card22_v16_live_flow_prag_and_surgery.png",
        "fig16_v17_ogbench_libero.png": ASSETS_DIR / "card23_v17_ogbench_and_libero.png",
        "fig17_v18_unified_ogbench_libero.png": ASSETS_DIR / "card24_v18_unified_ogbench_and_libero.png",
        "fig18_v19_complete_column_sweep.png": ASSETS_DIR / "card25_v19_complete_column_sweep.png",
        "fig19_v19_real_so101_complete_sweep.png": ASSETS_DIR / "card25b_v19_real_so101_complete_sweep.png",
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
