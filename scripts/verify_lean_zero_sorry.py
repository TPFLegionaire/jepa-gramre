"""Verify zero `sorry` / `native_decide` / custom `axiom` declarations, `-DwarningAsError=true`,
Lean 4 kernel axioms (`declarations.tsv`), and safe `torch.load(..., weights_only=True)` usage."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ALLOWED_AXIOMS = {"propext", "Quot.sound", "Classical.choice"}
SORRY_RE = re.compile(r"\b(sorry|admit)\b")
NATIVE_DECIDE_RE = re.compile(r"\bnative_decide\b")
CUSTOM_AXIOM_RE = re.compile(r"^\s*axiom\s+", re.MULTILINE)
NESTED_BLOCK_COMMENT_RE = re.compile(r"/-((?:(?!/\-|\-/).)*)-/", re.DOTALL)

AUDITED_DECLARATIONS: list[tuple[str, str, str]] = [
    ("Theorem 1-3 (Master)", "Proof.lean", "balanced_gramreg_master_verified"),
    ("Theorem 4 (Open-Pocket Blindness)", "DriftProof.lean", "theorem4_open_pocket_blindness_proof"),
    ("Theorem 5 (Block-Sum Identifiability)", "DriftProof.lean", "theorem5_block_sum_identifiability_proof"),
    ("Theorem 6 (Closed-Loop S^1 Atlas)", "AtlasProof.lean", "theorem6_closed_loop_atlas_proof"),
    ("Theorem 7 (Persistent-Background Escape)", "ChenEscapeProof.lean", "theorem7_persistent_background_escape_proof"),
    ("Theorem 8 (Multi-D Nullspace Clutter Quench)", "ChenEscapeProof.lean", "theorem8_multidim_nullspace_clutter_suppression_proof"),
    ("Theorem 9 (Gramian Subspace Flow Bifurcation)", "SubspaceFlowProof.lean", "theorem9_gramian_subspace_flow_proof"),
    ("Theorem 10 (Gramian Curiosity Noisy-TV Immunity)", "CuriosityProof.lean", "theorem10_gramian_curiosity_noisy_tv_proof"),
    ("Theorem 11 (Auto-Rank MP & Ambient Visitation Invariance)", "AutoRankProof.lean", "theorem11_autorank_and_ambient_frame_proof"),
    ("Theorem 12 (Kalman Minimal-Realization Pre-Contact Duality)", "KalmanProof.lean", "theorem12_kalman_minimal_realization_proof"),
    ("Theorem 13 (Contact-Transitive Controllability & Holonomic Ego-Motion Immunity)", "ContactTransitiveProof.lean", "theorem13_contact_transitive_and_holonomic_proof"),
    ("Theorem 14 (Hierarchical Gramian Subgoal Reachability & Slow-Distractor Immunity)", "HierarchicalProof.lean", "theorem14_hierarchical_gramian_subgoal_proof"),
    ("Theorem 15 (Multi-Camera Occlusion Belief Filtering & Object Permanence in U_world)", "OcclusionBeliefProof.lean", "theorem15_occlusion_world_belief_proof"),
    ("Theorem 16 (Complementary 3D Stereo Observability & Anisotropic Precision-Gated Multi-View Fusion)", "StereoBeliefProof.lean", "theorem16_complementary_stereo_belief_proof"),
    ("Theorem 17 (Multi-Task Shared-Actuator Gramian Co-Training & Zero-Shot Sim-to-Wild Invariance)", "MultiTaskSim2WildProof.lean", "theorem17_multitask_cotraining_and_sim2wild_proof"),
    ("Theorem 18 (Live-Target Clean-Latent Subspace Flow, ORAG+PRAG Grounding & Surprise-Gated Edge Surgery)", "LiveFlowPragSurgeryProof.lean", "theorem18_live_flow_prag_and_edge_surgery_proof"),
    ("Theorem 19 (Markov Causal-Confusion Elimination, Contact-Guarded Selective Quenching & 1-Step PRAG-Reflow)", "ReflowCausalQuenchProof.lean", "theorem19_causal_markov_contact_quench_and_prag_reflow_proof"),
    ("Theorem 20 (Voronoi-Subgoal-Routed 1-Step PRAG-Reflow, DINOv2 Spotlight Belief Permanence & Affine Local Contrast Invariance)", "HierarchicalReflowDinoBeliefProof.lean", "theorem20_subgoal_reflow_dino_belief_proof"),
    ("Theorem 21 (Closed-Loop Mechanism-Progress Consensus Reflow, Second-Order Spatial Orientation Moments & Cross-Attention Live-Passthrough Stereo Chunking)", "OrientationMomentsConsensusReflowAndCrossAttnProof.lean", "theorem21_orientation_moments_consensus_reflow_and_cross_attn_proof"),
]


def strip_lean_comments(src: str) -> str:
    text = src
    while True:
        next_text = NESTED_BLOCK_COMMENT_RE.sub("", text)
        if next_text == text:
            break
        text = next_text
    text = re.sub(r"--.*$", "", text, flags=re.MULTILINE)
    return text


def find_lake_executable() -> str | None:
    lake = shutil.which("lake")
    if lake:
        return lake
    elan_lake = Path.home() / ".elan" / "bin" / ("lake.exe" if os.name == "nt" else "lake")
    return str(elan_lake) if elan_lake.exists() else None


def resolve_toolchain_arg(lean_dir: Path, lake_bin: str) -> list[str]:
    """Use pinned lean-toolchain directly if cached locally; otherwise match installed 4.36.0 offline."""
    tc_file = lean_dir / "lean-toolchain"
    if not tc_file.exists():
        return []
    pinned = tc_file.read_text(encoding="utf-8").strip()
    toolchains_dir = Path.home() / ".elan" / "toolchains"
    normalized = pinned.replace("/", "--").replace(":", "---")
    if (toolchains_dir / normalized).exists() or (toolchains_dir / pinned).exists():
        return []
    for alias in ("lean4-v4.36.0", "stable"):
        if (toolchains_dir / alias).exists():
            ver = subprocess.run(
                [lake_bin, f"+{alias}", "--version"],
                capture_output=True,
                text=True,
                check=False,
            )
            if "4.36.0" in (ver.stdout + ver.stderr):
                return [f"+{alias}"]
    return []


def audit_torch_load_safety(repo_root: Path) -> list[str]:
    """Ensure no Python module calls `torch.load(...)` without `weights_only=True` (via Python AST)."""
    unsafe_hits: list[str] = []
    for sub in ("src", "app", "benchmarks", "scripts", "tests"):
        folder = repo_root / sub
        if not folder.exists():
            continue
        for py in sorted(folder.rglob("*.py")):
            if py.name == "verify_lean_zero_sorry.py":
                continue
            text = py.read_text(encoding="utf-8")
            try:
                tree = ast.parse(text, filename=str(py))
            except SyntaxError as exc:
                unsafe_hits.append(f"{py.relative_to(repo_root)}:SyntaxError:{exc.lineno}")
                continue
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "load"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "torch"
                ):
                    has_safe_kw = any(
                        kw.arg == "weights_only"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                        for kw in node.keywords
                    )
                    if not has_safe_kw:
                        unsafe_hits.append(
                            f"{py.relative_to(repo_root)}:{node.lineno}:torch.load without weights_only=True"
                        )
    return unsafe_hits


def parse_per_decl_axioms(output: str) -> dict[str, list[str]]:
    """Parse `#print axioms <decl>` blocks (including 100-col wrapped brackets) from Lean output."""
    per_decl: dict[str, list[str]] = {}
    for m_none in re.finditer(r"'([^'\r\n]+)'\s+does not depend on any axioms", output):
        per_decl[m_none.group(1)] = []
    for m_dep in re.finditer(r"'([^'\r\n]+)'\s+depends on axioms:\s*\[([^\]]*)\]", output, flags=re.DOTALL):
        axs = [a.strip() for a in m_dep.group(2).split(",") if a.strip()]
        per_decl[m_dep.group(1)] = axs
    return per_decl


def audit_lean_directory(
    lean_dir: Path,
    *,
    repo_root: Path | None = None,
    run_kernel: bool = True,
    write_tsv: bool = True,
) -> dict[str, object]:
    lean_files = sorted(p for p in lean_dir.glob("*.lean") if p.name != "lakefile.lean")
    if not lean_files:
        raise FileNotFoundError(f"No .lean proof files found in {lean_dir}")

    sorry_hits: list[str] = []
    native_decide_hits: list[str] = []
    axiom_decl_hits: list[str] = []
    for lf in lean_files:
        cleaned = strip_lean_comments(lf.read_text(encoding="utf-8"))
        for m in SORRY_RE.finditer(cleaned):
            sorry_hits.append(f"{lf.name}:{m.group(0)}")
        for m in NATIVE_DECIDE_RE.finditer(cleaned):
            native_decide_hits.append(f"{lf.name}:{m.group(0)}")
        for m in CUSTOM_AXIOM_RE.finditer(cleaned):
            axiom_decl_hits.append(f"{lf.name}:{m.group(0).strip()}")

    axioms_used: list[str] = []
    per_decl_axioms: dict[str, list[str]] = {}
    kernel_checked = False

    if run_kernel:
        lake_bin = find_lake_executable()
        if lake_bin is None:
            raise RuntimeError("lake executable not found on PATH or ~/.elan/bin.")
        tc_args = resolve_toolchain_arg(lean_dir, lake_bin)
        subprocess.run([lake_bin, *tc_args, "build"], cwd=str(lean_dir), check=True)

        imports = sorted({Path(fn).stem for _, fn, _ in AUDITED_DECLARATIONS})
        probe_lines = [f"import {imp}" for imp in imports]
        probe_lines.extend([f"#print axioms {decl}" for _, _, decl in AUDITED_DECLARATIONS])

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".lean",
            dir=str(lean_dir),
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp.write("\n".join(probe_lines) + "\n")
            tmp_path = Path(tmp.name)

        try:
            proc = subprocess.run(
                [lake_bin, *tc_args, "env", "lean", "-DwarningAsError=true", str(tmp_path.name)],
                cwd=str(lean_dir),
                check=True,
                capture_output=True,
                text=True,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            kernel_checked = True
            per_decl_axioms = parse_per_decl_axioms(out)
            found_axioms: set[str] = set()
            for axs in per_decl_axioms.values():
                found_axioms.update(axs)
            axioms_used = sorted(found_axioms)
        finally:
            tmp_path.unlink(missing_ok=True)

        if write_tsv:
            tsv_lines = ["paper_theorem\tlean_file\tdeclaration\tkernel_axioms"]
            for label, fn, decl in AUDITED_DECLARATIONS:
                axs = ",".join(per_decl_axioms.get(decl, [])) or "none"
                tsv_lines.append(f"{label}\t{fn}\t{decl}\t{axs}")
            (lean_dir / "declarations.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    unsafe_torch_loads = audit_torch_load_safety(repo_root) if repo_root is not None else []
    disallowed = [a for a in axioms_used if a not in ALLOWED_AXIOMS]
    missing_decls = (
        [decl for _, _, decl in AUDITED_DECLARATIONS if decl not in per_decl_axioms]
        if kernel_checked
        else []
    )
    passed = (
        (len(sorry_hits) == 0)
        and (len(native_decide_hits) == 0)
        and (len(axiom_decl_hits) == 0)
        and (len(disallowed) == 0)
        and (len(missing_decls) == 0)
        and (len(unsafe_torch_loads) == 0)
    )
    return {
        "passed": passed,
        "files_checked": [f.name for f in lean_files],
        "sorry_count": len(sorry_hits),
        "native_decide_count": len(native_decide_hits),
        "custom_axiom_declarations": axiom_decl_hits,
        "kernel_checked": kernel_checked,
        "warning_as_error": bool(kernel_checked),
        "declarations_audited": len(AUDITED_DECLARATIONS),
        "per_declaration_axioms": per_decl_axioms,
        "axioms_used": axioms_used,
        "disallowed_axioms": disallowed,
        "missing_declarations": missing_decls,
        "unsafe_torch_load_calls": unsafe_torch_loads,
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    lean_dir = repo_root / "lean"
    run_kernel = "--static-only" not in sys.argv
    report = audit_lean_directory(lean_dir, repo_root=repo_root, run_kernel=run_kernel)
    print(json.dumps(report, indent=2))
    return 0 if bool(report["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
