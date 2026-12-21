"""Diagnostic B (search ceiling vs representation) / learning from near-misses: two-stage decomposition.

Stage 1: search at budget B1 and keep the best near-misses (ng/nearmiss.py; change-aware, identity/blank controls)
together with their outputs. Stage 2: for each of the top M near-misses c, search for a repair program r with the
near-miss outputs c(x) as inputs and the true outputs as targets (budget B2). r[x := c] is an ordinary DSL program,
so this extends effective search DEPTH, not expressivity. Equal-compute control: one plain search at B1 + M*B2.
Composite programs are checked on the alternative support sets where they exist; test outputs only score.

    python ng_residual.py --set exp_failed --b1 2000 --m 2 --b2 1000     # DEV experience tasks (L1 verified)
    python ng_residual.py --set evalc --b1 20000 --m 3 --b2 20000          # EVAL_C diagnostic (no tuning)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))

from swm2.ng.nearmiss import NearMissCollector  # noqa: E402
from swm2.ws import dsl  # noqa: E402
from swm2.ws.data import TaskStore  # noqa: E402
from swm2.ws.grid import clear_cache  # noqa: E402
from swm2.ws.program import Grammar, Registry, enumerate_programs, run_safe, to_str  # noqa: E402

WS = Path("/home/user/carc/ws")
NG = Path("/home/user/carc/ng")
RES = HERE.parents[2] / "results" / "swm3" / "nextgen"
_S = _A = None
REG = Registry()


def subst(e, c):
    if e == ("x",):
        return c
    return (e[0],) + tuple(subst(k, c) for k in e[1:])


def eq(a, b):
    return a is not None and b is not None and a.shape == b.shape and bool((a == b).all())


def ok_on(expr, pairs):
    return all(eq(run_safe(expr, x, REG), y) for x, y in pairs)


def correct(preds, outs):
    return len(preds) == len(outs) and all(eq(p, o) for p, o in zip(preds, outs))


def one(tid):
    a = _A
    t = _S.task(tid, with_alt=True)
    outs = _S.test_outputs(tid)
    G = Grammar(Registry(), dict(dsl.INNATE_LOGW))
    res = {"tid": tid}
    # equal-compute plain search
    clear_cache()
    tot = a.b1 + a.m * a.b2
    rp = enumerate_programs(t.demo_in, t.demo_out, t.test_in, G, tot)
    res["plain_solved"] = bool(rp.found)
    res["plain_correct"] = bool(rp.found) and correct(rp.found[0].preds, outs)
    # two-stage
    clear_cache()
    col = NearMissCollector(t.demo_in, t.demo_out, keep=32, keep_vals=True)
    r1 = enumerate_programs(t.demo_in, t.demo_out, t.test_in, G, a.b1, observe=col)
    res["stage1_solved"] = bool(r1.found)
    if r1.found:
        res["two_solved"] = True
        res["two_correct"] = correct(r1.found[0].preds, outs)
        res["two_via"] = "stage1"
        return res
    best = col.best(a.m)
    res["n_nearmiss"] = len(best)
    res["top_score"] = best[0][0] if best else None
    res["two_solved"] = res["two_correct"] = False
    res["two_verified"] = None
    for k, item in enumerate(best):
        c_expr, c_vals = item[4], item[5]
        test2 = [run_safe(c_expr, x, REG) for x in t.test_in]
        if any(v is None for v in test2):
            continue
        clear_cache()
        r2 = enumerate_programs(list(c_vals), t.demo_out, test2, G, a.b2)
        if not r2.found:
            continue
        f = r2.found[0]
        comp = subst(f.expr, c_expr)
        if not ok_on(comp, list(zip(t.demo_in, t.demo_out))):
            continue                                   # c's demo outputs were cached; re-check end to end
        res["two_solved"] = True
        res["two_correct"] = correct(f.preds, outs)
        res["two_verified"] = all(ok_on(comp, sup) for sup in t.alt_demos) if t.alt_demos else None
        res["two_via"] = f"nearmiss{k}"
        res["repair_size"] = len(to_str(f.expr).split())
        break
    return res


def main():
    global _S, _A
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="exp_failed", choices=["exp_failed", "evalc"])
    ap.add_argument("--run", default="L1_main")
    ap.add_argument("--b1", type=int, default=2000)
    ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--b2", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    _A = a = ap.parse_args()
    _S = TaskStore()
    if a.set == "exp_failed":
        rows = [json.loads(l) for l in open(NG / f"failed_{a.run}_b2000.jsonl")]
        tids = [r["tid"] for r in rows if not r["solved_at_b"]]
    else:
        tids = list(_S.split["EVAL_C"])
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as p:
        res = list(p.imap(one, tids, chunksize=1))
    tag = f"{a.set}_b1{a.b1}_m{a.m}_b2{a.b2}"
    (NG / f"residual_{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
    two = {r["tid"] for r in res if r["two_correct"]}
    pl = {r["tid"] for r in res if r["plain_correct"]}
    summ = {"set": a.set, "n": len(res), "budget_total": a.b1 + a.m * a.b2,
            "plain_solved": sum(r["plain_solved"] for r in res), "plain_correct": len(pl),
            "two_solved": sum(r["two_solved"] for r in res), "two_correct": len(two),
            "two_verified_on_alt": sum(1 for r in res if r.get("two_verified")),
            "two_only": len(two - pl), "plain_only": len(pl - two), "both": len(two & pl),
            "via_nearmiss_correct": sum(1 for r in res if r["two_correct"] and str(r.get("two_via", "")).startswith("near")),
            "wall": time.time() - t0}
    if a.set == "evalc":
        reach = {x["tid"]: x["class"] for x in map(json.loads, open(WS / "main" / "diagnose_E1071_B20000.jsonl"))}
        unreach = [r for r in res if reach.get(r["tid"], "").startswith("dsl_reach")]
        summ["unreachable_at_100k"] = len(unreach)
        summ["unreachable_two_correct"] = sum(r["two_correct"] for r in unreach)
        summ["unreachable_two_solved"] = sum(r["two_solved"] for r in unreach)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"ng_residual_{tag}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
