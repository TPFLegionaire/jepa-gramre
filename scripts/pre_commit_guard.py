"""Pre-commit hygiene guard for jepa-gramreg.

Enforces three open-source release invariants before commits enter git history:
  1. Off-hours commit window (`Europe/London`, blocks Mon-Fri 08:30-17:30 unless
     `JEPA_GRAMREG_ALLOW_WORKHOURS=1` is explicitly set during personal leave).
  2. Packaging portability: rejects accidental local CUDA pins (`+cu12x`) in `pyproject.toml`.
  3. License & binary weight hygiene: rejects vendored `CC-BY-NC` headers or `.ckpt`/`.pt`
     binary checkpoints inside the MIT source tree.
"""

from __future__ import annotations

import argparse
import calendar
from datetime import datetime, time, timedelta, timezone
import json
import os
from pathlib import Path
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

LOCAL_CUDA_PIN_RE = re.compile(r"\+cu\d{2,4}\b", re.IGNORECASE)
VENDORED_NC_RE = re.compile(r"creativecommons\.org/licenses/by-nc", re.IGNORECASE)
FORBIDDEN_WEIGHT_EXTS = {".ckpt", ".pt", ".pth", ".safetensors"}


def _last_sunday_utc(year: int, month: int) -> datetime:
    last_day = calendar.monthrange(year, month)[1]
    dt = datetime(year, month, last_day, 1, 0, tzinfo=timezone.utc)
    offset_days = (dt.weekday() + 1) % 7  # Sunday -> 0
    return dt - timedelta(days=offset_days)


def _to_london_time(now_utc: datetime) -> tuple[datetime, str]:
    try:
        tz = ZoneInfo("Europe/London")
        ldt = now_utc.astimezone(tz)
        return ldt, ldt.tzname() or "UK"
    except ZoneInfoNotFoundError:
        # Pure-stdlib UK GMT/BST fallback for Windows environments without tzdata
        bst_start = _last_sunday_utc(now_utc.year, 3)
        bst_end = _last_sunday_utc(now_utc.year, 10)
        is_bst = bst_start <= now_utc < bst_end
        uk_tz = timezone(timedelta(hours=1 if is_bst else 0), name="BST" if is_bst else "GMT")
        ldt = now_utc.astimezone(uk_tz)
        return ldt, "BST" if is_bst else "GMT"


def is_uk_working_hours(now_utc: datetime | None = None) -> tuple[bool, str]:
    utc_dt = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    local_dt, tz_label = _to_london_time(utc_dt)
    weekday = local_dt.weekday()  # 0=Mon .. 4=Fri
    t = local_dt.time()
    in_window = (0 <= weekday <= 4) and (time(8, 30) <= t <= time(17, 30))
    return in_window, f"{local_dt.strftime('%Y-%m-%d %H:%M:%S')} {tz_label} ({local_dt.strftime('%A')})"


def scan_repo_hygiene(repo_root: Path) -> list[str]:
    violations: list[str] = []
    pyproject = repo_root / "pyproject.toml"
    if pyproject.exists():
        txt = pyproject.read_text(encoding="utf-8")
        if LOCAL_CUDA_PIN_RE.search(txt):
            violations.append("pyproject.toml contains a local CUDA wheel suffix (+cuXXX).")

    for p in sorted(repo_root.rglob("*")):
        if p.is_dir():
            continue
        rel_parts = p.relative_to(repo_root).parts
        if any(part in {".git", ".lake", "__pycache__", ".pytest_cache", ".venv"} for part in rel_parts):
            continue
        if p.suffix.lower() in FORBIDDEN_WEIGHT_EXTS:
            violations.append(f"Binary model weight tracked in source tree: {p.relative_to(repo_root)}")
        elif p.suffix.lower() in {".py", ".md", ".toml", ".lean", ".yml", ".yaml"}:
            content = p.read_text(encoding="utf-8", errors="ignore")
            if VENDORED_NC_RE.search(content):
                violations.append(f"Vendored CC-BY-NC license URL found in: {p.relative_to(repo_root)}")
    return violations


def main() -> int:
    ap = argparse.ArgumentParser(description="Run jepa-gramreg pre-commit hygiene checks.")
    ap.add_argument("--scan-only", action="store_true", help="Skip UK working-hours timestamp check (used in CI).")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    violations = scan_repo_hygiene(repo_root)

    in_hours = False
    london_ts = ""
    if not args.scan_only:
        in_hours, london_ts = is_uk_working_hours()
        if in_hours and os.environ.get("JEPA_GRAMREG_ALLOW_WORKHOURS") != "1":
            violations.append(
                f"Commit attempted during UK working hours ({london_ts}). "
                f"Wait until off-hours or set JEPA_GRAMREG_ALLOW_WORKHOURS=1 if on approved personal leave."
            )

    report = {
        "passed": len(violations) == 0,
        "scan_only": args.scan_only,
        "london_timestamp": london_ts or None,
        "violations": violations,
    }
    print(json.dumps(report, indent=2))
    return 0 if len(violations) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
