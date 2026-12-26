"""Shared helpers for the Phase-1 verification scripts ($0: no model call anywhere in this directory).

Data stay on the container (/home/user/carc/ca100); outputs (counts only) go to $PHASE1_OUT
(default: /tmp/phase1_out). Every library part / recovered model program is executed ONLY through the sandbox
(swm2.carc.sandbox.run_programs). The generator metadata (concept/layout/selector/action) is used only for breakdown
tables in the offline analysis, never by anything that imitates the learner.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWM = HERE.parents[3]
sys.path.insert(0, str(SWM / "src"))

from swm2.carc.sandbox import run_programs  # noqa: E402

D = Path("/home/user/carc/ca100")
CA = Path("/home/user/carc/ca")
OUT = Path(os.environ.get("PHASE1_OUT", "/tmp/phase1_out"))
OUT.mkdir(parents=True, exist_ok=True)

_T = None


def tasks() -> dict:
    global _T
    if _T is None:
        _T = json.loads((D / "tasks.json").read_text())
    return _T


def sel() -> dict:
    return json.loads((D / "selection.json").read_text())


def alts() -> dict:
    return json.loads((D / "exp_alt_supports.json").read_text())


def jsonl(name: str) -> list[dict]:
    p = D / name if not str(name).startswith("/") else Path(name)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def lib_entries(name: str) -> list[dict]:
    return json.loads((D / name).read_text())["library"]["entries"]


def meta(tid: str) -> dict:
    t = tasks()[tid]
    return {k: t[k] for k in ("concept", "layout", "selector", "action")}


def bg_of(g) -> int:
    return max(range(10), key=lambda c: sum(r.count(c) for r in g))


def colours_of(pairs) -> list[int]:
    return sorted({c for p in pairs for g in p for r in g for c in r})


def sandbox(src: str, args: list, **kw):
    """-> (results, seconds)."""
    t0 = time.time()
    r = run_programs([src], args, **kw)[0]
    return r, time.time() - t0


def save(name: str, obj) -> Path:
    p = OUT / name
    p.write_text(json.dumps(obj, indent=1, default=str))
    return p


def boot_ci(xs, n=2000, seed=0):
    import random
    if not xs:
        return [None, None, None]
    rng = random.Random(seed)
    ms = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return [round(sum(xs) / len(xs), 5), round(ms[int(.025 * n)], 5), round(ms[int(.975 * n)], 5)]
