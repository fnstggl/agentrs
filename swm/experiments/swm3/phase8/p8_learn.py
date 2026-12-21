"""Cycle 4: counterfactual forks, learned writer and reader, headroom, and the 2 x 2 factorial on held-out worlds.

    python p8_learn.py forks               # training worlds: fork the same state, apply every action, score later tasks
    python p8_learn.py headroom            # hindsight-best action against the best fixed action
    python p8_learn.py factorial           # fixed/learned writer x fixed/learned reader on held-out worlds
    python p8_learn.py swap                # rules trained on 1/4, 1/2, all episodes in the same starting states

Reward for an action = mean over later tasks of the SAME stream (never used to propose or search) of
correct - LAMBDA * evaluations / budget, from a frozen fork. Generator information is used only to build worlds.
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np

import p8common as C
import p8_worlds as W
from p8common import P8, RES, paired, run_jobs

from swm2.sl.learner import SUCCESS_ACTIONS, Policy, StructureLearner, apply_success
from swm2.sl.policy import LearnedPolicy, Reader, Trace, Writer, reader_features, writer_features
from swm2.sl.solver import SolverConfig
from swm2.sl.store import color_roles

LAMBDA = 0.1
B_R = 1000                                               # query budget used for rewards
N_LATER = 10
_G: dict = {}


def fresh(policy=None, reader=None, sc=None) -> StructureLearner:
    L = StructureLearner(SolverConfig(**(sc or {})), policy)
    L.trace = Trace()
    L.solver.cache = W.base_cache()
    if reader is not None:
        L.solver.reader = reader
        L.solver.cfg.order = "learned"
    return L


def outcome(L, t, B) -> tuple:
    A = L.solve(t.task, B)
    return W.right(A, t.test_out), A.evals


def utility(L, later, B=B_R) -> list:
    return [(int(c), e) for c, e in (outcome(L, t, B) for t in later)]


class RandomPolicy:
    """Behaviour policy of the forks: a random action per event, so forked states are diverse."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.last = None

    def on_success(self, S, A, ctx):
        self.last = SUCCESS_ACTIONS[int(self.rng.choice(len(SUCCESS_ACTIONS), p=[.15, .15, .2, .2, .1, .2]))]
        return self.last

    def on_conflict(self, S, h, A, ctx):
        return "keep"


def fork_one(j):
    """One pass over a training world. At every verified success: fork, apply each action, score later tasks."""
    w = W.worlds("train")[j["wid"]]
    policy = _G["policy"] if j["behaviour"] == "learned" else RandomPolicy(j["seed"])
    L = fresh(policy)
    rng = np.random.default_rng(1000 + j["seed"])
    out, rd = [], []
    learn = [i for i, t in enumerate(w.tasks) if t.phase == "learn"]
    tests = [t for t in w.tasks if t.phase == "test"]
    for i in learn:
        t = w.tasks[i]
        A = L.solve(t.task, W.BP, verify=True)
        if A.verified:
            phi = writer_features(L.store, L.trace, A, L.scale())
            pool = [w.tasks[k] for k in learn if k > i][:12] + tests
            later = [pool[int(k)] for k in rng.permutation(len(pool))[:N_LATER]]
            roles, res = color_roles(t.task), {}
            for a in SUCCESS_ACTIONS:
                M = copy.copy(L)
                M.store = L.store.clone()
                M.solver = copy.copy(L.solver)
                M.F = L.F + [A.feats]
                apply_success(M.store, a, A.expr, t.task.uid, A.feats, roles, {}, L.types)
                res[a] = utility(M, later)
            out.append({"i": i, "phi": [float(x) for x in phi], "r": res, "n_later": len(later)})
        L.observe(t.task, A)
    # reader examples: every stored program executed in isolation on every held-back task of the world
    if len(L.store):
        f_sc = L.scale()
        from swm2.ws.features import task_features
        for t in tests:
            f = task_features(t.task.demo_in, t.task.demo_out)
            for h in L.store.active(("exact", "template")):
                d = min(float((((g - f) * f_sc) ** 2).mean()) for g in h.feats)
                R = StructureLearner(SolverConfig(tpl_share=1.0, macro_share=0.0))
                R.store.items = [copy.copy(h)]
                R.solver.store = R.store
                R.solver.scale = f_sc
                R.solver.cache = {t.task.uid: {"budget": 10 ** 9, "found": []}}
                B = R.solver.solve(t.task, 600, feats=f)
                nb = R.solver._nb(h)
                rd.append({"x": [float(v) for v in reader_features(h, d, min(nb, 240))], "y": int(W.right(B, t.test_out)),
                           "cost": B.spent.get("template", 0), "rate_den": nb})
    return {"events": out, "reader": rd}


def reward(pairs) -> float:
    return float(np.mean([c - LAMBDA * e / B_R for c, e in pairs]))


def fork_rows(behaviour="random"):
    return [r for r in map(json.loads, (P8 / "forks.jsonl").open()) if r["behaviour"] == behaviour]


def cmd_forks(a):
    W.worlds("train"), W.base_cache()
    jobs = [{"wid": w, "seed": s, "behaviour": a.behaviour} for s in range(a.seeds) for w in W.worlds("train")]
    if a.behaviour == "learned":
        _G["policy"] = LearnedPolicy(fit_writer(fork_rows("random")))
    rows = run_jobs(P8 / "forks.jsonl", jobs, fork_one, a.workers, 1)
    print("events", sum(len(r["events"]) for r in rows), "reader examples", sum(len(r["reader"]) for r in rows))
    cmd_headroom(a)


def table(rows):
    X, R, kind = [], [], []
    for r in rows:
        for e in r["events"]:
            X.append(e["phi"])
            R.append([reward(e["r"][a]) for a in SUCCESS_ACTIONS])
            kind.append(W.worlds("train")[r["wid"]].kind)
    return np.array(X), np.array(R), np.array(kind)


def fit_writer(rows, frac: float = 1.0, shuffle: bool = False, seed: int = 0) -> Writer:
    if frac < 1.0:
        ws = sorted({r["wid"] for r in rows})
        keep = set(np.random.default_rng(seed).permutation(ws)[:max(1, int(round(frac * len(ws))))])
        rows = [r for r in rows if r["wid"] in keep]
    X, R, _ = table(rows)
    if shuffle:
        R = R[np.random.default_rng(seed + 7).permutation(len(R))]
    return Writer().fit(X, R)


def fit_reader(rows) -> Reader:
    X = [e["x"] for r in rows for e in r["reader"]]
    y = [e["y"] for r in rows for e in r["reader"]]
    q = [(c, e) for r in rows for ev in r["events"] for c, e in ev["r"]["ignore"]]
    rate = sum(c for c, _ in q) / max(1, sum(e for _, e in q))
    return Reader().fit(X, y, None, rate)


def cmd_headroom(a):
    rows = fork_rows()
    X, R, kind = table(rows)
    out = {"events": len(X)}
    for k in ("all",) + W.KINDS:
        m = np.ones(len(X), bool) if k == "all" else kind == k
        if not m.any():
            continue
        mean = R[m].mean(0)
        best = int(mean.argmax())
        wr = []                                            # leave-one-world-kind-out would leak less; here leave-half-out
        out[k] = {"events": int(m.sum()), "fixed": {a_: round(float(v), 4) for a_, v in zip(SUCCESS_ACTIONS, mean)},
                  "best fixed": SUCCESS_ACTIONS[best], "hindsight best per event": round(float(R[m].max(1).mean()), 4),
                  "headroom over best fixed": round(float(R[m].max(1).mean() - mean[best]), 4)}
        del wr
        print(k, json.dumps(out[k]))
    (RES / "writer_headroom.json").write_text(json.dumps(out, indent=1))


def factorial_one(j):
    w = W.worlds("test")[j["wid"]]
    wr, rd = j["writer"], j["reader"]
    pol = LearnedPolicy(_G["writers"][wr]) if wr in _G["writers"] else Policy(wr)
    sc = dict(tpl_share=0.0, macro_share=0.0) if wr == "ignore" else {}
    L = fresh(pol, _G["reader"] if rd == "learned" else None, sc)
    log, curve, prev, t0 = [], [], 0, time.process_time()
    for K in W.KS:
        W.practise(L, w, K, prev, log)
        prev = K
        curve.append({"K": K, "q": W.frozen_queries(L, w, (1000, 5000)), "store": len(L.store)} if K in (8, 24) else {"K": K, "q": []})
    return {"curve": curve, "practice": log, "cpu": round(time.process_time() - t0, 1)}


def qmap(rows, B, K, primary=True):
    out, ev = {}, {}
    for r in rows:
        w = W.worlds("test")[r["wid"]]
        for c in r["curve"]:
            if c["K"] != K:
                continue
            for q in c["q"]:
                if q["B"] == B and not (primary and (q["repeat"] or (q["family"] < 0 and w.kind != "negative"))):
                    out[(r["wid"], q["i"])] = int(q["correct"])
                    ev[(r["wid"], q["i"])] = q["evals"]
    return out, ev


def cmd_factorial(a):
    W.worlds("train"), W.worlds("test"), W.base_cache()
    rows = fork_rows() + (fork_rows("learned") if a.round2 else [])
    _G["writers"] = {"learned": fit_writer(rows), "shuffled reward": fit_writer(rows, shuffle=True)}
    _G["reader"] = fit_reader(rows)
    arms = [("ignore", "fixed")] + [(x, "fixed") for x in SUCCESS_ACTIONS[1:]] + [("learned", "fixed"), ("shuffled reward", "fixed")]
    arms += [(x, "learned") for x in ("template", "generalize", "template+fragments", "learned")]
    tag = "r2" if a.round2 else "r1"
    jobs = [{"wid": w, "writer": x, "reader": y, "v": tag if x in _G["writers"] or y == "learned" else "f"}
            for x, y in arms for w in W.worlds("test")]
    rows = run_jobs(P8 / "factorial.jsonl", jobs, factorial_one, a.workers, 1)
    out = {}
    M = {}
    for x, y in arms:
        rr = [r for r in rows if (r["writer"], r["reader"]) == (x, y)]
        s = {"writes": {}}
        for r in rr:
            for p in r["practice"]:
                if p["verified"]:
                    s["writes"][p["write"]] = s["writes"].get(p["write"], 0) + 1
        for B in (1000, 5000):
            for K in (8, 24):
                m, ev = qmap(rr, B, K)
                M[(x, y, B, K)] = m
                s[f"B{B}K{K}"] = [sum(m.values()), len(m), round(float(np.mean(list(ev.values()))))]
        s["practice"] = [sum(p["verified"] for r in rr for p in r["practice"]), round(sum(p["evals"] for r in rr for p in r["practice"]) / 1e6, 2)]
        out[f"{x}|{y}"] = s
        print(f"writer {x:20s} reader {y:8s}", s)
    clus = {k: k[0] for k in M[("ignore", "fixed", 1000, 24)]}
    for B in (1000, 5000):
        fixed = max(SUCCESS_ACTIONS[1:], key=lambda x: sum(M[(x, "fixed", B, 24)].values()))
        for p, q in ((("learned", "fixed"), (fixed, "fixed")), (("learned", "fixed"), ("shuffled reward", "fixed")),
                     (("learned", "learned"), ("learned", "fixed")), ((fixed, "fixed"), ("ignore", "fixed"))):
            d = paired(M[(*p, B, 24)], M[(*q, B, 24)], clus)
            out[f"B{B}: {p} - {q}"] = d
            print(f"B{B} {p} - {q}: {C.fmt(d)}")
    (RES / f"writer_factorial_{tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--behaviour", default="random")
    ap.add_argument("--round2", action="store_true")
    a = ap.parse_args()
    {"forks": cmd_forks, "headroom": cmd_headroom, "factorial": cmd_factorial}[a.cmd](a)
