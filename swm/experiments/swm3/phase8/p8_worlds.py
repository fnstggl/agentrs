"""Controlled continual streams: fixed writers, learned writers and readers, all on the same worlds.

    python p8_worlds.py prepare            # training and held-out worlds (disjoint operator pairs), cached
    python p8_worlds.py base               # exact innate search per task (10k), cached
    python p8_worlds.py fixed              # fixed writers x practice amount, frozen independent queries
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import pickle
import time
from collections import defaultdict

import numpy as np

import p8common as C
from p8common import P8, RES, paired, run_jobs

from swm2.sl.enum import Language
from swm2.sl.learner import Policy, StructureLearner
from swm2.sl.solver import SolverConfig, base_record
from swm2.sl.worlds import input_pool, make_world
from swm2.ws.data import TaskStore

KINDS = ("rebind", "compose", "change", "negative")
N = {"train": 6, "test": 8}
SEED = {"train": 100, "test": 200}
BP = 10000                                              # practice budget per task
_G: dict = {}


def wpath(split):
    return P8 / f"worlds_{split}.pkl.gz"


def cmd_prepare(a):
    pool = input_pool(TaskStore())
    used: set = set()
    for split in ("train", "test"):
        ws = []
        for kind in KINDS:
            for i in range(N[split]):
                w = make_world(kind, i, SEED[split], pool, forbid=frozenset(used) if split == "test" else frozenset())
                ws.append(w)
        if split == "train":
            used = {frozenset(f) for w in ws for f in w.info["families"]}
        else:
            assert not {frozenset(f) for w in ws if w.kind != "negative" for f in w.info["families"]} & used
        with gzip.open(wpath(split), "wb") as f:
            pickle.dump(ws, f, protocol=4)
        print(split, len(ws), "worlds;", sum(len(w.tasks) for w in ws), "tasks; exact repeats",
              sum(t.repeat for w in ws for t in w.tasks), "distinct latent pairs", len({frozenset(f) for w in ws for f in w.info["families"]}))


def worlds(split):
    if split not in _G:
        with gzip.open(wpath(split), "rb") as f:          # written by this script
            _G[split] = {w.wid: w for w in pickle.load(f)}
        for w in _G[split].values():                       # ids unique over all worlds (they key the search cache)
            for i, t in enumerate(w.tasks):
                t.task.uid = f"{w.wid}#{i}"
    return _G[split]


def base_one(j):
    t = worlds(j["split"])[j["wid"]].tasks[j["i"]]
    return {"uid": t.task.uid, **base_record(t.task, Language(), BP)}


def cmd_base(a):
    jobs = [{"split": s, "wid": w, "i": i} for s in ("train", "test") for w in worlds(s) for i in range(len(worlds(s)[w].tasks))]
    rows = run_jobs(P8 / "worlds_base.jsonl", jobs, base_one, a.workers, 4)
    c = defaultdict(list)
    for r in rows:
        w = worlds(r["split"])[r["wid"]]
        c[(r["split"], w.kind, w.tasks[r["i"]].phase)].append(any(g for _, _, g in r["found"]))
    for k, v in sorted(c.items()):
        print(k, f"innate solves {sum(v)}/{len(v)}")


def base_cache() -> dict:
    if "cache" not in _G:
        _G["cache"] = {f"{r['wid']}#{r['i']}": {k: r[k] for k in ("budget", "evals", "found", "cpu")}
                       for r in map(json.loads, (P8 / "worlds_base.jsonl").open())}
    return _G["cache"]


FIXED = {"none": ("ignore", dict(tpl_share=0.0, macro_share=0.0)), "exact": ("exact", {}), "template": ("template", {}),
         "counts tuned": ("ignore", dict(tpl_share=0.0, macro_share=0.0)), "generalize+counts tuned": ("generalize", {}),
         "generalize": ("generalize", {}), "fragments": ("fragments", {}), "template+fragments": ("template+fragments", {})}
KS = (0, 4, 8, 16, 24)


def right(A, outs) -> bool:
    return A.preds is not None and all(p is not None and p.shape == o.shape and bool((p == o).all()) for p, o in zip(A.preds, outs))


def practise(L, w, upto: int, start: int = 0, log=None):
    for t in w.tasks[start:upto]:
        A = L.solve(t.task, BP, verify=True)
        r = L.observe(t.task, A)
        if log is not None:
            log.append({"verified": A.verified, "evals": A.evals, "source": A.source, "write": r["success"], "conflicts": len(A.conflicts)})


def frozen_queries(L, w, budgets) -> list:
    out = []
    for i, t in enumerate(w.tasks):
        if t.phase != "test":
            continue
        for B in budgets:
            A = L.solve(t.task, B)                       # no update: every query sees the same frozen state
            out.append({"i": i, "B": B, "correct": right(A, t.test_out), "evals": A.evals, "source": A.source,
                        "family": t.family, "repeat": t.repeat})
    return out


def fixed_one(j):
    w = worlds(j["split"])[j["wid"]]
    act, sc = FIXED[j["arm"]]
    counts = "counts" in j["arm"]
    L = StructureLearner(SolverConfig(**sc), Policy(act, j.get("conflict", "keep")), count_read=counts)
    if counts:
        L.solver.count_a = 0.25                              # as tuned on the source stream (cycle 8), not on worlds
    else:
        L.solver.cache = base_cache()                        # the base search depends on what was learned only through counts
    out, log, prev, t0 = [], [], 0, time.process_time()
    for K in KS:
        practise(L, w, K, prev, log)
        prev = K
        out.append({"K": K, "q": frozen_queries(L, w, (1000, 5000)) if (K or j["arm"] == "none") else [], "store": len(L.store)})
    return {"curve": out, "practice": log, "cpu": round(time.process_time() - t0, 1)}


def cmd_fixed(a):
    worlds("test"), worlds("train"), base_cache()
    arms = a.arms.split(",") if a.arms else list(FIXED)
    jobs = [{"split": a.split, "wid": w, "arm": arm} for arm in arms for w in worlds(a.split)]
    rows = run_jobs(P8 / "worlds_fixed.jsonl", jobs, fixed_one, a.workers, 1)
    base0 = {r["wid"]: r["curve"][0]["q"] for r in rows if r["arm"] == "none"}
    out = {}
    for B in (1000, 5000):
        for kind in KINDS:
            print(f"-- {a.split} {kind} B={B} (family queries, exact repeats excluded; K = {KS})")
            for arm in arms:
                rr = [r for r in rows if r["arm"] == arm and worlds(a.split)[r["wid"]].kind == kind]
                sel = (lambda q: q["B"] == B and not q["repeat"] and (q["family"] >= 0 or kind == "negative"))
                cur = [sum(q["correct"] for r in rr for q in (r["curve"][k]["q"] or base0.get(r["wid"], [])) if sel(q)) for k in range(len(KS))]
                n = sum(1 for r in rr for q in r["curve"][-1]["q"] if sel(q))
                pv = sum(p["verified"] for r in rr for p in r["practice"])
                pe = sum(p["evals"] for r in rr for p in r["practice"])
                out[f"{kind}|B{B}|{arm}"] = {"curve": cur, "n": n, "practice_verified": pv, "practice_Mevals": round(pe / 1e6, 2)}
                print(f"   {arm:20s} {cur} of {n}   practice verified {pv}, {pe / 1e6:.2f}M evals")
    (RES / f"worlds_fixed_{a.split}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--split", default="train")
    ap.add_argument("--arms", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "base": cmd_base, "fixed": cmd_fixed}[a.cmd](a)
