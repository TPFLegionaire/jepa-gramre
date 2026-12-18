"""Verify zero `sorry` / custom `axiom` declarations and inspect Lean 4 kernel axioms."""

from __future__ import annotations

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
CUSTOM_AXIOM_RE = re.compile(r"^\s*axiom\s+", re.MULTILINE)


def strip_lean_comments(src: str) -> str:
    text = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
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
    # Offline fallback when Lean 4.36.0 is installed under custom alias (e.g., `lean4-v4.36.0` or `stable`)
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


def audit_lean_directory(lean_dir: Path, *, run_kernel: bool = True) -> dict[str, object]:
    lean_files = sorted(p for p in lean_dir.glob("*.lean") if p.name != "lakefile.lean")
    if not lean_files:
        raise FileNotFoundError(f"No .lean proof files found in {lean_dir}")

    sorry_hits: list[str] = []
    axiom_decl_hits: list[str] = []
    for lf in lean_files:
        cleaned = strip_lean_comments(lf.read_text(encoding="utf-8"))
        for m in SORRY_RE.finditer(cleaned):
            sorry_hits.append(f"{lf.name}:{m.group(0)}")
        for m in CUSTOM_AXIOM_RE.finditer(cleaned):
            axiom_decl_hits.append(f"{lf.name}:{m.group(0).strip()}")

    axioms_used: list[str] = []
    kernel_checked = False

    if run_kernel:
        lake_bin = find_lake_executable()
        if lake_bin is None:
            raise RuntimeError("lake executable not found on PATH or ~/.elan/bin.")
        tc_args = resolve_toolchain_arg(lean_dir, lake_bin)
        subprocess.run([lake_bin, *tc_args, "build"], cwd=str(lean_dir), check=True)

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".lean",
            dir=str(lean_dir),
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp.write(
                "import Proof\n"
                "import DriftProof\n"
                "import AtlasProof\n"
                "#print axioms balanced_gramreg_master_verified\n"
                "#print axioms theorem4_open_pocket_blindness_proof\n"
                "#print axioms theorem5_block_sum_identifiability_proof\n"
                "#print axioms theorem6_closed_loop_atlas_proof\n"
            )
            tmp_path = Path(tmp.name)

        try:
            proc = subprocess.run(
                [lake_bin, *tc_args, "env", "lean", str(tmp_path.name)],
                cwd=str(lean_dir),
                check=True,
                capture_output=True,
                text=True,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            kernel_checked = True
            found_axioms: set[str] = set()
            for m in re.finditer(r"depends on axioms:\s*\[([^\]]*)\]", out):
                for a in m.group(1).split(","):
                    if a.strip():
                        found_axioms.add(a.strip())
            axioms_used = sorted(found_axioms)
        finally:
            tmp_path.unlink(missing_ok=True)

    disallowed = [a for a in axioms_used if a not in ALLOWED_AXIOMS]
    passed = (len(sorry_hits) == 0) and (len(axiom_decl_hits) == 0) and (len(disallowed) == 0)
    return {
        "passed": passed,
        "files_checked": [f.name for f in lean_files],
        "sorry_count": len(sorry_hits),
        "custom_axiom_declarations": axiom_decl_hits,
        "kernel_checked": kernel_checked,
        "axioms_used": axioms_used,
        "disallowed_axioms": disallowed,
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    lean_dir = repo_root / "lean"
    run_kernel = "--static-only" not in sys.argv
    report = audit_lean_directory(lean_dir, run_kernel=run_kernel)
    print(json.dumps(report, indent=2))
    return 0 if bool(report["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
