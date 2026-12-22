"""Cycle 4R: learn how far to generalise from ONE verified example (pre-registered in P8_LEDGER.md).

    python p8_general.py run --run L1_main --workers 2        # reward table: program x opened types x other tasks
    python p8_general.py report

The evidence stream is fixed (programs the untrained two-queue learner verified itself at 10k evaluations), so every rule
sees exactly the same new evidence in the same state. Rewards use the tasks' alternative supports (permitted feedback).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict

import numpy as np

import p8common as C
from p8common import P8, RES, Stream, run_jobs
from p8_base import load_two_queues

from swm2.sl import generalise as G
from swm2.sl import templates as T
from swm2.sl.store import color_roles
from swm2.ws.data import opaque
from swm2.ws.grid import EvalError
from swm2.ws.program import parse

CAP, HALF, EASY = 300, 512, 0.1
ERR = (EvalError, IndexError, ValueError, KeyError, ZeroDivisionError, TypeError, AttributeError, OverflowError)
W: dict = {}


class Lazy:
    """Values per example, computed only when needed; charging is per sub-expression, as in the enumerator."""

    def __init__(self, xs):
        self.xs, self.memo = xs, [{("x",): x} for x in xs]

    def val(self, e, i):
        m = self.memo[i]
        if e in m:
            return m[e]
        p = G.ALL[e[0]]
        try:
            kids = [self.val(c, i) for c in e[1:]]
            v = None if any(k is None for k in kids) else p.fn(*kids)
            if v is not None and p.ret == "G" and (v.ndim != 2 or not (1 <= v.shape[0] <= 30 and 1 <= v.shape[1] <= 30)):
                v = None
        except ERR:
            v = None
        m[e] = v
        return v


def charge(e, seen: set) -> int:
    n = 0
    for s in T.subtrees(e):
        if len(s) > 1 and G.ALL[s[0]].ret != "A" and s not in seen:
            seen.add(s)
            n += 1
    return n


def setup(run: str):
    st = Stream(run)
    cache = load_two_queues()
    uid = [opaque(t) for t in st.tids]
    hard = [not any(g and e <= 5000 for e, _, g in cache[u]["found"]) for u in uid]
    stats, progs, seen = G.LeafStats(), [], set()
    import copy
    for pos, u in enumerate(uid, 1):
        p = next((t for _, t, g in cache[u]["found"] if g), None)
        if p is None:
            continue
        e = parse(p)
        if e not in seen:
            seen.add(e)
            vs = G.variants(e)
            progs.append({"pos": pos, "e": e, "vars": vs, "stats": copy.deepcopy(stats),
                          "X": [G.features(e, n, k, stats).tolist() for n, k in vs]})
        stats.add(e)
    W.update(run=run, st=st, hard=hard, progs=progs, fixed={})
    return W


def job(j):
    """All programs of the same half of the stream executed on one task."""
    pos = j["pos"]
    t = W["st"].S.task(W["st"].tids[pos - 1], with_alt=True)
    alts = [(x, y) for sup in t.alt_demos for x, y in sup]
    xs, ys = list(t.demo_in) + [x for x, _ in alts], list(t.demo_out) + [y for _, y in alts]
    nd = len(t.demo_in)
    L, dom, roles, out, t0 = Lazy(xs), T.domains(t), color_roles(t), [], time.process_time()

    def fits(e, lo, hi):
        for i in range(lo, hi):
            v = L.val(e, i)
            if v is None or v.shape != ys[i].shape or not bool((v == ys[i]).all()):
                return False
        return True
    for pi, P in enumerate(W["progs"]):
        if P["pos"] == pos or (P["pos"] <= HALF) != (pos <= HALF):
            continue
        row = []
        for vi, (name, kinds) in enumerate(P["vars"]):
            tree, first = G.open_types(P["e"], kinds) if kinds else (P["e"], {})
            ck = (pi, vi)
            if any(s[1] == "C" for s in T.slots(tree)):
                it = (T.fill(tree, b) for b in G.ranked_bindings(tree, first, dom, P["stats"], roles, cap=CAP))
            else:
                if ck not in W["fixed"]:
                    W["fixed"][ck] = [T.fill(tree, b) for b in G.ranked_bindings(tree, first, dom, P["stats"], None, cap=CAP)]
                it = W["fixed"][ck]
            used, seen, hit = 0, set(), False
            for e in it:
                used += charge(e, seen)
                if used > CAP:
                    used = CAP
                    break
                if fits(e, 0, nd) and fits(e, nd, len(xs)):
                    hit = True
                    break
            row.append([int(hit), used])
        out.append([pi, row])
    return {"cpu": round(time.process_time() - t0, 2), "rows": out}


def cmd_run(a):
    setup(a.run)
    print(a.run, "distinct programs", len(W["progs"]), "in first half", sum(p["pos"] <= HALF for p in W["progs"]),
          "variants", sum(len(p["vars"]) for p in W["progs"]), flush=True)
    jobs = [{"pos": p} for p in range(1, len(W["st"].tids) + 1)]
    random.Random(0).shuffle(jobs)
    if a.limit:
        jobs = jobs[:a.limit]
    r = run_jobs(P8 / f"general_{a.run}.jsonl", jobs, job, a.workers)
    print("cpu", sum(x["cpu"] for x in r))


def table(run: str):
    """utility[program][variant][task position] and hits, evaluations."""
    setup(run)
    rows = [json.loads(l) for l in (P8 / f"general_{run}.jsonl").open()]
    U = [defaultdict(dict) for _ in W["progs"]]
    for r in rows:
        j = r["pos"]
        w = 1.0 if W["hard"][j - 1] else EASY
        for pi, row in r["rows"]:
            for v, (h, n) in enumerate(row):
                U[pi][v][j] = (h * w - n / 5000, h, h and W["hard"][j - 1], n)
    return U


FIXED = ("exact", "CDI", "CDI+S+K", "all")


def fixed_choice(P, name):
    vs = [n for n, _ in P["vars"]]
    if name == "exact":
        return 0
    if name == "all":
        return len(vs) - 1
    if name == "CDI":
        c = [i for i, n in enumerate(vs) if n == "CDI"]
        return c[0] if c else 0
    ok = [i for i, (n, k) in enumerate(P["vars"]) if n != "exact" and set(k) <= set("CDISK")]
    return max(ok, key=lambda i: len(P["vars"][i][1])) if ok else 0


def cmd_report(a):
    res = {}
    for run in a.run.split(","):
        U = table(run)
        PR = W["progs"]

        def util(i, v, lo, hi, k=0, parity=None):
            return sum(x[k] for j, x in U[i][v].items() if lo < j <= hi and (parity is None or j % 2 == parity))
        test = [i for i, P in enumerate(PR) if P["pos"] > HALF]
        N = len(W["st"].tids)
        for E in (128, 256, 512):
            tr = [i for i, P in enumerate(PR) if P["pos"] <= E]
            X = [x for i in tr for x in PR[i]["X"]]
            r = [util(i, v, 0, E) for i in tr for v in range(len(PR[i]["vars"]))]
            if len(tr) < 5:
                continue
            fx = {n: sum(util(i, fixed_choice(PR[i], n), 0, E) for i in tr) for n in FIXED}
            best = max(fx, key=fx.get)
            rule = G.GeneralisationRule().fit(X, r)
            sel = {n: {i: fixed_choice(PR[i], n) for i in test} for n in FIXED}

            def pick(rl):
                return {i: int(np.argmax([float((np.array(x) - rl.mu) / rl.sd @ rl.w) for x in PR[i]["X"]])) for i in test}
            sel["learned"] = pick(rule)
            for s in range(5):
                rr = list(r)
                random.Random(s).shuffle(rr)
                sel[f"shuffled{s}"] = pick(G.GeneralisationRule().fit(X, rr))
            sel["hindsight"] = {i: int(np.argmax([util(i, v, HALF, N) for v in range(len(PR[i]["vars"]))])) for i in test}
            tot = {n: {"utility": round(sum(util(i, v, HALF, N) for i, v in c.items()), 2), "solutions": sum(util(i, v, HALF, N, 1) for i, v in c.items()),
                       "new": sum(util(i, v, HALF, N, 2) for i, v in c.items()), "Kevals": round(sum(util(i, v, HALF, N, 3) for i, v in c.items()) / 1e3)}
                   for n, c in sel.items()}
            cross = sum(util(i, int(np.argmax([util(i, v, HALF, N, 0, p) for v in range(len(PR[i]["vars"]))])), HALF, N, 0, 1 - p) for i in test for p in (0, 1))
            d = np.array([util(i, sel["learned"][i], HALF, N) - util(i, sel[best][i], HALF, N) for i in test])
            rng = np.random.default_rng(0)
            bs = np.sort([d[rng.integers(0, len(d), len(d))].sum() for _ in range(4000)])
            sk = {G.skeleton(PR[i]["e"]) for i in tr}
            new = [k for k, i in enumerate(test) if G.skeleton(PR[i]["e"]) not in sk]
            res[f"{run}|E{E}"] = q = {"train programs": len(tr), "test programs": len(test), "best fixed on training": best, "fixed on training": {k: round(v, 2) for k, v in fx.items()},
                                      "test": tot, "hindsight, cross-fitted": round(cross, 2), "learned - best fixed": round(float(d.sum()), 2),
                                      "ci95": [round(float(bs[100]), 2), round(float(bs[-101]), 2)], "new shapes": len(new), "learned - best fixed, new shapes": round(float(d[new].sum()), 2),
                                      "weights": dict(zip(G.F_NAMES, np.round(rule.w, 3).tolist()))}
            print(run, "E", E, "train", len(tr), "test", len(test), "| best fixed:", best, "| learned - best", q["learned - best fixed"], q["ci95"],
                  "| new shapes", len(new), q["learned - best fixed, new shapes"], "| hindsight cross-fit", q["hindsight, cross-fitted"])
            for n, t in tot.items():
                if not n.startswith("shuffled") or n == "shuffled0":
                    print(f"    {n:10s}", t)
            print("     shuffled mean utility", round(float(np.mean([tot[f'shuffled{s}']['utility'] for s in range(5)])), 2))
    (RES / "generalise_one_example.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--run", default="L1_main,L1_shuf")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)
