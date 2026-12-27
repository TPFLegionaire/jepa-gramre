"""Idempotent Hugging Face Space deployment script for `jepa-gramreg`.

Reads `HF_TOKEN` from the environment or parent workspace `.env` (never logs or commits tokens),
queries PyPI for a valid stable `gradio` `sdk_version`, stages a clean CPU-safe Space bundle in a
temporary directory (`app.py`, `requirements.txt`, `src/jepa_gramreg/`, `app/gradio_space_app.py`,
`results/*.json`), and uploads atomically to `https://huggingface.co/spaces/<user>/jepa-gramreg`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    for candidate in (REPO_ROOT / ".env", REPO_ROOT.parent / ".env"):
        if candidate.exists():
            for ln in candidate.read_text(encoding="utf-8").splitlines():
                if "=" in ln and not ln.strip().startswith("#"):
                    k, v = ln.split("=", 1)
                    if k.strip() == "HF_TOKEN":
                        return v.strip().strip('"').strip("'")
    raise RuntimeError("HF_TOKEN not found in environment or .env file.")


def _latest_pypi_gradio_5() -> str:
    try:
        with urllib.request.urlopen("https://pypi.org/pypi/gradio/json", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        releases = [
            ver
            for ver in data.get("releases", {}).keys()
            if ver.startswith("5.") and all(ch.isdigit() or ch == "." for ch in ver)
        ]
        if releases:
            releases.sort(key=lambda s: tuple(int(p) for p in s.split(".")))
            return releases[-1]
    except Exception:
        pass
    return "5.23.1"


def deploy_space(space_slug: str = "jepa-gramreg") -> dict[str, str]:
    token = _load_hf_token()
    api = HfApi(token=token)
    who = api.whoami()
    username = who["name"]
    repo_id = f"{username}/{space_slug}"
    gradio_sdk_ver = _latest_pypi_gradio_5()

    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        private=False,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory() as tmp_str:
        stage = Path(tmp_str)

        space_readme = f"""---
title: jepa-gramreg World Model Explorer
emoji: 🧭
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: {gradio_sdk_ver}
app_file: app.py
pinned: false
license: mit
short_description: Complete 3-Column Sweep OGBench, LIBERO & SO-101 JEPA (v1.9)
---

# `jepa-gramreg v1.9.0` Interactive World-Model Explorer

Interactive companion Space for **[`jepa-gramreg` (`v1.9.0`)](https://github.com/TPFLegionaire/jepa-gramre)** and **[`lerobot-policy-jepa-gramreg` (`v0.9.0`)](https://github.com/TPFLegionaire/lerobot_policy_jepa_gramreg)** (Zenodo DOIs: [`10.5281/zenodo.25316851`](https://doi.org/10.5281/zenodo.25316851) and [`10.5281/zenodo.25671488`](https://doi.org/10.5281/zenodo.25671488), **21 machine-checked Lean 4.36.0 theorems**, `0 sorry`, `0` custom axioms):

1. **Pretrained Meta `DINOv2-S/14` Spotlight, Auto-Rank Gramian, `v1.0` Kalman (`Theorem 12`) & `v1.1` Contact-Transitive Random-Play Inspector (`Theorem 13`)**
2. **Live Auto-Rank `GramianSubspaceFlowPredictor` (`Theorems 9 & 18`) & `GramianCuriosityExplorer` (`Theorems 10 & 11`, `subspace_dim=None`)**
3. **Live H-JEPA Voronoi Subgoal Planner & Zero-Gradient Tropical Edge Surgery (`Theorems 14 & 18`), Multi-Camera Occlusion Belief Filter (`KalmanWorldBeliefFilter`, `Theorem 15`), Complementary 3D Stereo (`Theorem 16`), Multi-Task `Sim-to-Wild` (`Theorem 17`), `DualResidualActionGrounder` (`ORAG + PRAG`, `Theorem 18`), Contact-Guarded Selective Quenching + 1-Step `PRAGReflowActionDistiller` (`Theorem 19`), Unified `HierarchicalPRAGReflowPlanner` + Affine Retina Contrast (`Theorem 20`), & Second-Order Orientation Moments + Unsupervised Causal Flicker Masking (`Theorem 21`)**
4. **Verified 5-Seed RTX 3090 Benchmark Results & Rollout GIF Browser (`v0.4` through `v1.9.0`, including Complete 3-Column Sweep Across Official `OGBench`, `LIBERO-Core 3D`, & Real Physical `SO-101` Dual-Webcam Hardware, Zero-Shot `MuJoCo -> Real SO-101`, & 3-Camera Continuous Multi-Task `Sim-to-Wild`)**
"""
        (stage / "README.md").write_text(space_readme, encoding="utf-8")

        app_entry = """from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location("gradio_space_app", ROOT / "app" / "gradio_space_app.py")
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

demo = _mod.build_gradio_blocks()

if __name__ == "__main__":
    demo.launch()
"""
        (stage / "app.py").write_text(app_entry, encoding="utf-8")

        reqs = "\n".join(
            [
                "numpy>=1.24",
                "torch>=2.2",
                "pillow>=10.0",
                "timm>=1.0",
            ]
        )
        (stage / "requirements.txt").write_text(reqs + "\n", encoding="utf-8")

        shutil.copytree(
            REPO_ROOT / "src" / "jepa_gramreg",
            stage / "src" / "jepa_gramreg",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        (stage / "app").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "app" / "gradio_space_app.py", stage / "app" / "gradio_space_app.py")

        if (REPO_ROOT / "results").exists():
            (stage / "results").mkdir(parents=True, exist_ok=True)
            for jf in sorted((REPO_ROOT / "results").glob("*.json")):
                shutil.copy2(jf, stage / "results" / jf.name)

        if (REPO_ROOT / "docs" / "assets").exists():
            (stage / "docs" / "assets").mkdir(parents=True, exist_ok=True)
            for af in sorted((REPO_ROOT / "docs" / "assets").iterdir()):
                if af.is_file() and af.suffix.lower() in {".png", ".gif", ".jpg", ".jpeg", ".svg"}:
                    shutil.copy2(af, stage / "docs" / "assets" / af.name)

        commit_info = api.upload_folder(
            repo_id=repo_id,
            repo_type="space",
            folder_path=str(stage),
            commit_message="Deploy jepa-gramreg v1.9.0 4-tab Space with Complete 3-Column Sweep across OGBench, LIBERO-Core 3D, and Real Physical SO-101 (Theorem 21)",
        )

    runtime = api.get_space_runtime(repo_id=repo_id)
    return {
        "repo_id": repo_id,
        "url": f"https://huggingface.co/spaces/{repo_id}",
        "gradio_sdk_version": gradio_sdk_ver,
        "commit_oid": str(getattr(commit_info, "oid", "")),
        "runtime_stage": str(getattr(runtime, "stage", "")),
    }


if __name__ == "__main__":
    info = deploy_space()
    print(json.dumps(info, indent=2))
