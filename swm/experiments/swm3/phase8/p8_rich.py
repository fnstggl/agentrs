"""Cycle 3B-1: autonomous acquisition of operations in a richer language, with charged deep investments.

    python p8_rich.py run --arms untrained,exact,template,generalize --workers 4
    python p8_rich.py report
"""
from __future__ import annotations

import argparse
import fcntl
import json
import multiprocessing as mp
import time

import numpy as np

import p8common as C
from p8common import P8, RES, Stream, paired
from p8_base import load_two_queues

from swm2.sl.learner import Policy, StructureLearner, apply_success
from swm2.sl.solver import Attempt, SolverConfig, base_record
from swm2.sl.store import color_roles
from swm2.sl.substrate import EXTRA, rich_language, substrate_language
from swm2.ws.data import TaskStore
from swm2.ws.program import names, to_str

B, DEEP, EVERY, N_DEEP, REPLAY = 5000, 100000, 64, 2, 40
ARMS = {"untrained": "ignore", "exact": "exact", "template": "template", "generalize": "generalize"}
DEEPF = P8 / f"deep_sub_B{DEEP}.jsonl"


def deep_record(task) -> dict:
    """Exact deep base search, shared between arms through a locked file (the result does not depend on the arm)."""
    if DEEPF.exists():
        for l in DEEPF.open():
            r = json.loads(l)
            if r["uid"] == task.uid:
                return r
    r = {"uid": task.uid, **base_record(task, substrate_language(), DEEP)}
    with DEEPF.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(r) + "\n")
    return r


def right(A, outs) -> bool:
    return A.preds is not None and all(p is not None and p.shape == o.shape and bool((p == o).all()) for p, o in zip(A.preds, outs))


def pick(F: np.ndarray, unsolved: list, tried: set, scale: np.ndarray, k: int) -> list:
    """Unsolved tasks with the densest neighbourhood of other unsolved tasks (recurring failures), not yet invested in;
    the second pick must be far from the first."""
    U = [i for i in unsolved]
    if len(U) < 3:
        return []
    X = F[U] * scale
    D = ((X[:, None] - X[None]) ** 2).mean(-1)
    dens = np.exp(-D / 0.1).sum(1) - 1
    out = []
    for i in np.argsort(-dens, kind="stable"):
        if U[i] in tried or any(D[i, U.index(j)] < 0.3 for j in out):
            continue
        out.append(U[i])
        if len(out) == k:
            break
    return out


def run_arm(job):
    order, arm = job
    path = P8 / "rich" / f"{order}_{arm}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and sum(1 for l in path.open() if '"pos"' in l) == 1071:
        return str(path)
    S = TaskStore()
    ids = Stream(order, S).tids
    L = StructureLearner(SolverConfig(macro_share=0.0), Policy(ARMS[arm], "keep"), lang=rich_language)
    cache = load_two_queues()
    L.solver.cache = cache
    tasks, unsolved, tried = [], [], set()
    with path.open("w") as f:
        def log(d):
            f.write(json.dumps(d) + "\n")
            f.flush()
        for i, tid in enumerate(ids, 1):
            t = S.task(tid, with_alt=True)
            tasks.append(t)
            t0 = time.process_time()
            before = {h.tree for h in L.store.items if h.kind in ("template", "exact")}
            A = L.solve(t, B, verify=True)
            L.observe(t, A)
            if not A.verified:
                unsolved.append(i - 1)
            sub = A.expr is not None and any(n in EXTRA for n in names(A.expr))
            log({"pos": i, "verified": A.verified, "correct": right(A, S.test_outputs(tid)), "source": A.source, "evals": A.evals,
                 "substrate": sub, "store": len(L.store), "hid": A.hid, "new_store_entry": len(before) != len(L.store),
                 "prog": to_str(A.expr) if A.verified else None, "cpu": round(time.process_time() - t0, 3)})
            if i % EVERY:
                continue
            # investment: deep search on recurring failures, then test every discovery on other failures
            Fm, sc = np.array(L.F), L.scale()
            for u in pick(Fm, unsolved, tried, sc, N_DEEP):
                tried.add(u)
                t = tasks[u]
                L.solver.cache = {t.uid: deep_record(t)}
                share, L.solver.cfg.tpl_share = L.solver.cfg.tpl_share, 0.02
                A = L.solve(t, DEEP, verify=True)
                L.solver.cfg.tpl_share, L.solver.cache = share, cache
                ev = {"invest": i, "task": u + 1, "verified": A.verified, "evals": A.evals, "correct": right(A, S.test_outputs(ids[u])),
                      "prog": to_str(A.expr) if A.verified else None, "replayed": 0, "replay_solved": [], "replay_evals": 0}
                if A.verified:
                    unsolved.remove(u)
                    act = L.policy.on_success(L.store, A, {})
                    touched = apply_success(L.store, act, A.expr, t.uid, A.feats, color_roles(t), {"source": "deep", "evals": A.evals}, L.types)
                    d = ((((Fm - Fm[u]) * sc) ** 2).mean(1))
                    for v in sorted((x for x in unsolved), key=lambda x: d[x])[:REPLAY] if touched else []:
                        L.solver.cache = {tasks[v].uid: {"budget": 10 ** 9, "found": []}}
                        keep = [h.status for h in L.store.items]
                        for h in L.store.items:
                            if h not in touched:
                                h.status = "inactive"
                        R = L.solver.solve(tasks[v], 1500, verify=True)
                        for h, s0 in zip(L.store.items, keep):
                            h.status = s0 if h not in touched else h.status
                        L.solver.cache = cache
                        ev["replayed"] += 1
                        ev["replay_evals"] += R.spent.get("template", 0)
                        if R.verified:
                            unsolved.remove(v)
                            ev["replay_solved"].append(v + 1)
                            h = L.store.items[R.hid]
                            h.hits += 1
                            if h.values and h.status == "probation" and tasks[v].uid not in h.proposers:
                                h.status = "active"
                                L.store.note("promote", h, uid=tasks[v].uid, how="replay on an independent failure")
                            touched += [x for x in apply_success(L.store, act, R.expr, tasks[v].uid, Fm[v], color_roles(tasks[v]),
                                                                 {"source": "replay"}, L.types) if x not in touched]
                log(ev)
        with path.with_suffix(".log.json").open("w") as g:
            json.dump({"log": L.store.log, "items": [{"hid": h.hid, "tree": to_str(h.tree), "support": len(h.support), "hits": h.hits,
                       "status": h.status, "values": {k: [to_str(x) for x in v] for k, v in h.values.items()}, "prov": str(h.prov)} for h in L.store.items]}, g)
    return str(path)


def load(order, arm):
    p = P8 / "rich" / f"{order}_{arm}.jsonl"
    if not p.exists():
        return None
    r = [json.loads(l) for l in p.open()]
    s = {x["pos"]: x for x in r if "pos" in x}
    return (s, [x for x in r if "invest" in x]) if len(s) == 1071 else None


def cmd_report(a):
    out = {}
    for o in ("L1_main", "L1_shuf"):
        st = Stream(o)
        R = {arm: load(o, arm) for arm in ARMS}
        R = {k: v for k, v in R.items() if v}
        for arm, (s, inv) in R.items():
            seen, rep = set(), set()
            for p in sorted(s):
                if s[p]["prog"]:
                    if s[p]["prog"] in seen:
                        rep.add(p)
                    seen.add(s[p]["prog"])
            late = [s[p] for p in range(513, 1072)]
            out[f"{o}|{arm}"] = q = {
                "verified all": sum(x["verified"] for x in s.values()), "verified later": sum(x["verified"] for x in late),
                "correct later": sum(x["correct"] for x in late), "later, substrate programs": sum(x["verified"] and x["substrate"] for x in late),
                "later, not an exact repeat": sum(s[p]["verified"] and p not in rep for p in range(513, 1072)),
                "stream Mevals": round(sum(x["evals"] for x in s.values()) / 1e6, 2),
                "investments": len(inv), "discoveries": sum(x["verified"] for x in inv), "investment Mevals": round(sum(x["evals"] + x["replay_evals"] for x in inv) / 1e6, 2),
                "replay solved": sum(len(x["replay_solved"]) for x in inv),
                "by_quarter": [sum(s[p]["verified"] for p in range(lo + 1, hi + 1)) for lo, hi in ((0, 268), (268, 536), (536, 804), (804, 1071))]}
            print(o, arm, json.dumps(q))
        clus = {p: st.fam[p - 1] for p in range(1, 1072)}
        for x, y in (("generalize", "untrained"), ("template", "untrained"), ("generalize", "template"), ("generalize", "exact"), ("exact", "untrained")):
            if x in R and y in R:
                for m in ("verified", "correct"):
                    d = paired({p: R[x][0][p][m] for p in range(513, 1072)}, {p: R[y][0][p][m] for p in range(513, 1072)}, clus)
                    out[f"{o}|{x} - {y}|{m}"] = d
                    print(f"  later {m:8s} {x} - {y}: {C.fmt(d)}")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "rich_acquisition.json").write_text(json.dumps(out, indent=1))


def cmd_run(a):
    jobs = [(o, arm) for arm in a.arms.split(",") for o in ("L1_main", "L1_shuf")]
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as p:
        for r in p.imap_unordered(run_arm, jobs):
            print("done", r, round(time.time() - t0), flush=True)
    cmd_report(a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)
