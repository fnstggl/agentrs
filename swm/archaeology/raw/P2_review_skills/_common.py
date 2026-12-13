"""Shared helpers for the P2 skills review (independent verification; writes only under this directory)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[2]
sys.path.insert(0, str(TRACK / "src"))
PILOT = TRACK / "results" / "ab_pilot_swm_s0"
SMOKE = TRACK / "archaeology" / "raw" / "P2_skills_impl" / "p2dev_skills_smoke"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)


def task_name_from_file(p: Path) -> str:
    m = re.match(r"(?:learn|test)_\d+_([a-z]+)_(.+)$", p.stem)
    return f"{m.group(1)}.{m.group(2)}" if m else ""


def dump(name: str, obj) -> Path:
    p = OUT / name
    p.write_text(json.dumps(obj, indent=1, default=str, ensure_ascii=False))
    return p
