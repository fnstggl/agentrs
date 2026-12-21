"""Cycle 3B-0: what does the richer language reach from scratch, compared with the base language?

    python p8_reach.py --n 200 --B 20000 --lang base,rich
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from p8common import P8, RES, Stream, run_jobs

from swm2.sl.enum import Language, search
from swm2.sl.substrate import EXTRA, rich_language
from swm2.ws.data import TaskStore
from swm2.ws.program import names, to_str

_G: dict = {}


def eval_parse(s):
    from swm2.ws.program import parse
    return parse(s)


def one(j):
    S = _G["S"]
    t = S.task(j["tid"], with_alt=True)
    L = rich_language() if j["lang"] == "rich" else Language()

    def ok(e, _p):
        for s in t.alt_demos:
            for x, y in s:
                v = L.run(e, x)
                if v is None or v.shape != y.shape or not (v == y).all():
                    return False
        return True
    r = search(t.demo_in, t.demo_out, t.test_in, L, j["B"], colors=t.colors(), accept=ok)
    e = r.found[r.accepted] if r.accepted is not None else None
    good = e is not None and all(p is not None and p.shape == o.shape and bool((p == o).all())
                                 for p, o in zip(e.preds, S.test_outputs(j["tid"])))
    return {"verified": e is not None, "correct": good, "consistent": len(r.found), "evals": r.evals,
            "cpu": round(r.cpu, 2), "program": to_str(e.expr) if e else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--lang", default="rich,base")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    st = Stream("L1_main")
    fail = [r["tid"] for r in st.rows[:512] if not r["corpus"]]
    pick = [fail[i] for i in sorted(np.random.default_rng(0).permutation(len(fail))[:a.n])]
    _G["S"] = TaskStore()
    out = {"unsolved in 1-512": len(fail), "sample": len(pick), "budget": a.B}
    for lg in a.lang.split(","):
        rows = run_jobs(P8 / "reach.jsonl", [{"tid": t, "lang": lg, "B": a.B} for t in pick], one, a.workers, 2)
        new = [r for r in rows if r["verified"] and any(n in EXTRA for n in names(eval_parse(r["program"])))] if lg == "rich" else []
        out[lg] = {"verified": sum(r["verified"] for r in rows), "correct": sum(r["correct"] for r in rows),
                   "uses_substrate": len(new), "cpu_s": round(sum(r["cpu"] for r in rows)),
                   "by_action (analysis only)": dict(Counter(_G["S"].meta(r["tid"])["action"] for r in rows if r["verified"]))}
        if lg == "rich":
            for r in new[:40]:
                print("  ", _G["S"].meta(r["tid"])["action"], r["evals"], r["program"], r["correct"])
    print(json.dumps(out, indent=1))
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"reach_B{a.B}.json").write_text(json.dumps(out, indent=1))
