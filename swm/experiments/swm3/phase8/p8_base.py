"""One exact, replayable base search per task and language (no learning, innate weights).

    python p8_base.py --lang base --B 20000 [--set EXPERIENCE|TARGET_STREAM|EVAL_B|EVAL_C]
"""
from __future__ import annotations

import argparse
import json
import time

from p8common import P8, run_jobs

from swm2.sl.enum import Language
from swm2.sl.solver import base_record
from swm2.sl.substrate import rich_language
from swm2.ws.data import TaskStore

_G: dict = {}
FORBIDDEN = {"VAL_B", "VAL_C"}


def tasks_of(S, name):
    assert name not in FORBIDDEN
    v = S.split[name]
    return list(v) if not isinstance(v, dict) else [t for c in sorted(v) for t in v[c]]


def one(j):
    S = _G["S"]
    t = S.task(j["tid"], with_alt=_G["alt"])
    return {"uid": t.uid, **base_record(t, rich_language() if j["lang"] == "rich" else Language(), j["B"])}


def load_cache(lang, B, name="EXPERIENCE") -> dict:
    out = {}
    for l in (P8 / f"base_{name}_{lang}_B{B}.jsonl").open():
        r = json.loads(l)
        out[r["uid"]] = {k: r[k] for k in ("budget", "evals", "found", "cpu")}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="base")
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--set", default="EXPERIENCE")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    _G.update(S=TaskStore(), alt=a.set not in ("EVAL_B", "EVAL_C"))
    t0 = time.time()
    rows = run_jobs(P8 / f"base_{a.set}_{a.lang}_B{a.B}.jsonl", [{"tid": t, "lang": a.lang, "B": a.B} for t in tasks_of(_G["S"], a.set)],
                    one, a.workers, 4)
    print(a.set, a.lang, "tasks", len(rows), "verified", sum(any(g for _, _, g in r["found"]) for r in rows),
          "consistent", sum(bool(r["found"]) for r in rows), "cpu", round(sum(r["cpu"] for r in rows)), "wall", round(time.time() - t0))
