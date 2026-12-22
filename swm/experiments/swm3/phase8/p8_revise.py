"""Cycle 5R: learning how to revise an open choice when evidence changes (pre-registered in P8_LEDGER.md).

    python p8_revise.py make --workers 2        # worlds, the learner's own practice, and one-example ambiguous queries
    python p8_revise.py report

Generator information builds the worlds and scores them; the learner sees Task objects only. The learner acquires the
operation by its own search on practice tasks. All update rules are scored on identical histories.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict

import numpy as np

import p8common as C
from p8common import P8, RES, paired, run_jobs
from p8_general import Lazy, charge

from swm2.sl import generalise as G
from swm2.sl import revise as R
from swm2.sl import templates as T
from swm2.sl.enum import Language
from swm2.sl.solver import base_record
from swm2.sl.worlds import REG, SEL, draw, input_pool, realise, step
from swm2.ws.data import Task, TaskStore
from swm2.ws.features import NAMES, pair_features, task_features
from swm2.ws.grid import segment
from swm2.ws.program import parse, run_safe, to_str

KINDS = ("steady", "switch", "context")
OPS = {"train": (("grow", ("P",)), ("move", ("P", "D")), ("del", ("P",))),
       "test": (("crop", ("P",)), ("ray", ("P", "D")), ("keep", ("P",)))}
CTX = {"train": ("in_cells", "n_col_in", "fg_frac_in"), "test": ("n_obj_in", "largest_obj_frac", "obj_size_in")}
N_WORLDS = {"train": 48, "test": 60}
N, Q_FROM, N_Q, BP, TCAP = 24, 4, 2, 10000, 4000
VALUES = [v for v in G.NULLARY["P"] if v in Language().prims]
OPEN = ("C", "D", "I", "P")
_G: dict = {}


def build(op, args):
    if op == "grow":
        return ("apply", ("x",), ("s_cc8",), (args[0],), ("a_grow",))
    if op == "crop":
        return ("crop_sel", ("x",), ("s_cc8",), (args[0],))
    return step(op, args, ("x",))


def feat_of(x, name):
    return float(pair_features(x, x)[NAMES.index(name)])


def make_tasks(split, idx, attempt=0):
    """Practice tasks and queries of one world. Returns (practice [(Task, value)], queries [(t, Task, outputs, value)])."""
    kind = KINDS[idx % 3]
    rng = np.random.default_rng([77, idx, split == "test", attempt])
    pool = _G["pool"]
    op = OPS[split][(idx // 3) % 3]
    a, b = (SEL[int(i)] for i in rng.choice(len(SEL), 2, replace=False))
    t1, t2 = int(rng.integers(7, 11)), int(rng.integers(15, 19))
    ctx = CTX[split][int(rng.integers(3))]

    def value(t):
        """(selector, required side of the context feature or None)"""
        if kind == "steady":
            return (a if rng.random() < 0.8 else SEL[int(rng.integers(len(SEL)))]), None
        if kind == "switch":
            return (b if t1 <= t < t2 else a), None
        s = bool(rng.random() < 0.5)
        return (a if s else b), s

    def pick(s, k):
        """Random input set whose first k grids lie on the required side of the visible condition."""
        ids = _G["side"][(ctx, s, k)] if s is not None else range(len(pool))
        return pool[ids[int(rng.integers(len(ids)))]]

    def program(v, grids):
        pal = sorted(set().union(*(set(np.unique(g).tolist()) for g in grids[:3])) - {0}) or [1]
        return build(op[0], draw(rng, op[1], pal, {0: v}))
    practice, queries = [], []
    for t in range(N):
        v, s = value(t)
        for _ in range(600):
            grids = pick(s, 3)
            e = program(v, grids)
            r = realise(e, grids, f"rv{split}{idx}p{t}")
            if r is not None and identified(e, v, r[0]):
                practice.append((r[0], v))
                break
        else:
            return None
        if t + 1 < Q_FROM or t + 1 >= N + 1:
            continue
        for q in range(N_Q):
            v, s = value(t + 1 if t + 1 < N else t)
            for _ in range(300):
                grids = pick(s, 1)
                e = program(v, grids)
                r = realise(e, grids, f"rv{split}{idx}q{t}{q}")
                if r is None:
                    continue
                task, outs = r
                y0 = task.demo_out[0]
                amb = 0
                for u in SEL:
                    if u == v:
                        continue
                    z = run_safe(_swap(e, v, u), task.demo_in[0], REG)
                    if z is not None and z.shape == y0.shape and bool((z == y0).all()):
                        w = [run_safe(_swap(e, v, u), x, REG) for x in task.test_in]
                        amb += any(p is None or p.shape != o.shape or not bool((p == o).all()) for p, o in zip(w, outs))
                if amb >= 2:
                    queries.append((t + 1, Task(task.uid, task.demo_in[:1], task.demo_out[:1], task.test_in, []), outs, v))
                    break
    if len(queries) < 30:                                    # a pair of choices that one example rarely confuses
        return None
    info = {"kind": kind, "op": op[0], "a": a, "b": b, "t1": t1, "t2": t2, "ctx": ctx}
    return practice, queries, info


def identified(e, v, task) -> bool:
    """The supports of a practice task leave no other choice open (generator side)."""
    ex = list(zip(task.demo_in, task.demo_out)) + [xy for sup in task.alt_demos for xy in sup]
    for u in SEL + ("p_true",):
        if u != v and all((z := run_safe(_swap(e, v, u), x, REG)) is not None and z.shape == y.shape and bool((z == y).all()) for x, y in ex):
            return False
    return True


def _swap(e, v, u):
    return (u,) if e == (v,) else (e[0],) + tuple(_swap(c, v, u) for c in e[1:])


def fits(L, e, ys, lo, hi):
    for i in range(lo, hi):
        z = L.val(e, i)
        if z is None or z.shape != ys[i].shape or not bool((z == ys[i]).all()):
            return False
    return True


def world(j):
    r = next((r for k in range(20) if (r := make_tasks(j["split"], j["idx"], k)) is not None), None)
    if r is None:
        return {"ok": False}
    practice, queries, info = r
    t0 = time.process_time()
    ops: dict = {}                                                      # opened tree -> first binding
    hist, evals = [], 0
    for t, (task, v) in enumerate(practice):
        alts = [xy for sup in task.alt_demos for xy in sup]
        L, ys = Lazy(list(task.demo_in) + [x for x, _ in alts]), list(task.demo_out) + [y for _, y in alts]
        f = task_features(task.demo_in, task.demo_out)
        dom, seen, used, got = {**T.domains(task), "P": VALUES}, set(), 0, None
        for tree, first in ops.items():
            for b in T.bindings(tree, dom, cap=4000):
                e = T.fill(tree, b)
                used += charge(e, seen)
                if fits(L, e, ys, 0, len(ys)):
                    got = e
                    break
                if used > TCAP:
                    break
            if got is not None:
                break
        if got is None:
            rec = base_record(task, Language(), BP)
            used += rec["evals"]
            p = next((p for _, p, g in rec["found"] if g), None)
            got = parse(p) if p else None
        evals += used
        row = {"t": t, "true": v, "evals": used, "op": None, "value": None, "f": [round(float(x), 5) for x in f]}
        if got is not None:
            tree, b = G.open_types(got, OPEN)
            ps = [s for s in T.slots(tree) if s[1] == "P"]
            if len(ps) == 1:
                ops.setdefault(tree, b)
                row.update(op=to_str(tree), value=b[ps[0]])
        hist.append(row)
    qs = []
    for t, task, outs, v in queries:
        L, dom = Lazy(list(task.demo_in) + list(task.test_in)), T.domains(task)
        f = task_features(task.demo_in, task.demo_out)
        tab = {}
        for tree in ops:
            p = next(s for s in T.slots(tree) if s[1] == "P")
            tab[to_str(tree)] = d = {}
            for u in VALUES:
                for b in T.bindings(tree, {**dom, "P": [u]}, cap=200):
                    e = T.fill(tree, b)
                    if fits(L, e, task.demo_out, 0, 1):
                        z = [L.val(e, i) for i in range(1, 1 + len(outs))]
                        d[u] = int(all(x is not None and x.shape == o.shape and bool((x == o).all()) for x, o in zip(z, outs)))
                        break
            del p
        qs.append({"t": t, "true": v, "tab": tab, "f": [round(float(x), 5) for x in f]})
    return {"ok": True, "info": info, "hist": hist, "queries": qs, "evals": evals, "cpu": round(time.process_time() - t0, 1)}


def setup():
    _G["pool"] = [p for p in input_pool(TaskStore()) if min(len(segment(g, "cc8").objs) for g in p) >= 3]
    X = {n: np.array([[feat_of(g, n) for g in p[:3]] for p in _G["pool"]]) for s in CTX.values() for n in s}
    _G["side"] = {}
    for n, x in X.items():
        hi = x > np.median(x)
        for k in (1, 3):
            _G["side"][(n, True, k)] = np.nonzero(hi[:, :k].all(1))[0].tolist()
            _G["side"][(n, False, k)] = np.nonzero((~hi[:, :k]).all(1))[0].tolist()


def explain(j):
    """5R-2: which choice of each stored operation explains each practice task (verified examples only, all charged)."""
    w = _G["rows"][(j["split"], j["idx"])]
    practice = next(r for k in range(20) if (r := make_tasks(j["split"], j["idx"], k)) is not None)[0]
    created: dict = {}
    for h in w["hist"]:
        if h["op"]:
            created.setdefault(h["op"], h["t"])
    fit, evals = {op: [] for op in created}, 0
    for t, (task, _) in enumerate(practice):
        alts = [xy for sup in task.alt_demos for xy in sup]
        L, ys, seen = Lazy(list(task.demo_in) + [x for x, _ in alts]), list(task.demo_out) + [y for _, y in alts], set()
        for op in created:
            tree, ok = parse(op), []
            for u in VALUES:
                for b in T.bindings(tree, {**T.domains(task), "P": [u]}, cap=200):
                    e = T.fill(tree, b)
                    evals += charge(e, seen)
                    if fits(L, e, ys, 0, len(ys)):
                        ok.append(u)
                        break
            fit[op].append(ok)
    return {"created": created, "fit": fit, "evals": evals}


def cmd_explain(a):
    setup()
    _G["rows"] = {(r["split"], r["idx"]): r for r in map(json.loads, (P8 / "revise.jsonl").open()) if r["ok"]}
    r = run_jobs(P8 / "revise_explain.jsonl", [{"split": s, "idx": i} for s, i in sorted(_G["rows"])], explain, a.workers)
    print("worlds", len(r), "extra evaluations per practice task", round(sum(x["evals"] for x in r) / sum(len(next(iter(x["fit"].values()))) for x in r), 1),
          "practice search per task", round(sum(w["evals"] for w in _G["rows"].values()) / (N * len(_G["rows"]))))


def cmd_make(a):
    setup()
    jobs = [{"split": s, "idx": i} for i in range(max(N_WORLDS.values())) for s in ("train", "test") if i < N_WORLDS[s]]
    if a.fresh:                                                             # 5R-2 confirmation worlds
        jobs = [{"split": "test", "idx": i} for i in range(60, 120)]
    if a.limit:
        jobs = jobs[:a.limit]
    r = run_jobs(P8 / "revise.jsonl", jobs, world, a.workers)
    for x in r[:a.limit or 0]:
        if x["ok"]:
            print(x["split"], x["info"], "practice solved", sum(h["value"] is not None for h in x["hist"]), "value as generated",
                  sum(h["value"] == h["true"] for h in x["hist"]), "queries", len(x["queries"]), "evals", x["evals"], "cpu", x["cpu"], {h["op"] for h in x["hist"]})
    print("worlds", len(r), "ok", sum(x["ok"] for x in r), "cpu", round(sum(x.get("cpu", 0) for x in r)))


# ------------------------------------------------------------------------------------------------- evaluation


def histories(w):
    """operation -> [(t, features, value)] in order, from the learner's own verified practice."""
    H = defaultdict(list)
    x = w.get("explain")
    if x:                                                                   # 5R-2: credit every operation that explains the task
        for op, t0 in x["created"].items():
            for h, ok in zip(w["hist"], x["fit"][op]):
                if h["t"] < t0 and not x["replay"]:
                    continue
                v = h["value"] if h["op"] == op else ok[0] if len(ok) == 1 else None
                if v is not None:
                    H[op].append((h["t"], np.array(h["f"]), v))
        return H
    for h in w["hist"]:
        if h["value"] is not None:
            H[h["op"]].append((h["t"], np.array(h["f"]), h["value"]))
    return H


def train_rows(ws):
    out = []
    for w in ws:
        for H in histories(w).values():
            F, V = [x[1] for x in H], [x[2] for x in H]
            S = R.history_scores(F, V, len(VALUES))
            out += [(S[:t - 1], np.exp(S[t - 1])) for t in range(2, len(V))]
    return out


def answer(w, q, rule, oracle=None):
    """1 if the first demonstration-consistent choice under the rule is right. Same operations and data for every rule."""
    born = w["explain"]["created"] if "explain" in w else {}
    H = {op: [x for x in h if x[0] < q["t"]] if born.get(op, -1) < q["t"] else [] for op, h in histories(w).items()}
    for op, h in sorted(H.items(), key=lambda z: -len(z[1])):
        tab = q["tab"].get(op, {})
        if not h or not tab:
            continue
        if oracle is not None:
            o = [oracle] + VALUES
        elif rule == "uninformed":
            o = VALUES
        else:
            key = (w["split"], w["idx"], op, w.get("filing"))
            if (key, id(q)) not in _G:                       # shared by all rules: same history, same predictions
                F, V = [x[1] for x in h], [x[2] for x in h]
                if key not in _G:
                    A = histories(w)[op]
                    _G[key] = R.history_scores([x[1] for x in A], [x[2] for x in A], len(VALUES))
                _G[(key, id(q))] = (R.experts(F, V, np.array(q["f"]), R.prefix_scale(F), len(VALUES)), _G[key][:len(V) - 1])
            ds, S = _G[(key, id(q))]
            o = R.order(ds[R.EXPERTS.index(rule)] if isinstance(rule, str) else rule.predict(ds, S), VALUES)
        return tab[next(u for u in o if u in tab)]
    return 0


FILINGS = ("as before", "shared", "shared + replay")


def cmd_filing(a):
    """5R-2: the same update rules, worlds and queries under three ways of filing verified evidence."""
    X = {(r["split"], r["idx"]): r for r in map(json.loads, (P8 / "revise_explain.jsonl").open())}
    rows = [r for r in map(json.loads, (P8 / "revise.jsonl").open()) if r["ok"]]
    A, out, info = {}, {}, {}
    for fl in FILINGS:
        ws = [{**r, "filing": fl, **({} if fl == "as before" else {"explain": {**X[(r["split"], r["idx"])], "replay": fl == "shared + replay"}})} for r in rows]
        tr = [w for w in ws if w["split"] == "train"]
        rules = {**{e: e for e in R.EXPERTS}, "untrained mixture": R.Mixture(), "learned": R.Mixture().fit(train_rows(tr)), "oracle": None}
        for w in ws:
            if w["split"] == "test":
                for i, q in enumerate(w["queries"]):
                    info[(w["idx"], i)] = (w["info"], q["t"])
                    for n, r in rules.items():
                        A.setdefault((fl, n), {})[(w["idx"], i)] = answer(w, q, r, q["true"] if n == "oracle" else None)
    sets = {"development (0-59)": lambda k: k[0] < 60, "fresh (60-119)": lambda k: k[0] >= 60}
    after = lambda k: info[k][0]["kind"] == "switch" and info[k][0]["t1"] + 3 <= info[k][1] < info[k][0]["t2"]
    names = [*R.EXPERTS, "untrained mixture", "learned", "oracle"]
    best = max(names[:-2], key=lambda n: sum(v for k, v in A[("shared + replay", n)].items() if k[0] < 60))
    for lab, sel in sets.items():
        ks = [k for k in info if sel(k)]
        if not ks:
            continue
        print(f"== {lab}: {len({k[0] for k in ks})} worlds, {len(ks)} queries; strongest fixed on development: {best}")
        for fl in FILINGS:
            r = out[f"{lab}|{fl}"] = {n: [round(100 * float(np.mean([A[(fl, n)][k] for k in ks if s(k)])), 1) for s in (lambda k: True, after)] for n in names}
            print(f"  {fl:16s} " + "  ".join(f"{n} {r[n][0]}/{r[n][1]}" for n in names))
        for what, x, y in (("primary", ("shared + replay", "untrained mixture"), ("as before", "untrained mixture")), ("shared only", ("shared", "untrained mixture"), ("as before", "untrained mixture")),
                           ("learned - strongest fixed", ("shared + replay", "learned"), ("shared + replay", best)), ("cumulative", ("shared + replay", "cumulative"), ("as before", "cumulative"))):
            for part, s in (("all", lambda k: True), ("after change, 4+", after)):
                kk = [k for k in ks if s(k)]
                d = out[f"{lab}|{what}|{part}"] = paired({k: A[x][k] for k in kk}, {k: A[y][k] for k in kk}, {k: k[0] for k in kk})
                print(f"    {what} [{part}]: {C.fmt(d)}")
    out["strongest fixed"] = best
    (RES / "revise_filing.json").write_text(json.dumps(out, indent=1))


def cmd_report(a):
    rows = [r for r in map(json.loads, (P8 / "revise.jsonl").open()) if r["ok"] and r["idx"] < 60]     # the 5R set
    tr, te = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "test"]
    tr.sort(key=lambda r: r["idx"])
    rules = {"uninformed": "uninformed", **{e: e for e in R.EXPERTS}, "untrained mixture": R.Mixture()}
    for n in (3, 12, 48):
        for s in range(5 if n < 48 else 1):
            by = {k: [r for r in tr if r["info"]["kind"] == k] for k in KINDS}
            sub = [r for k in KINDS for r in random.Random(s).sample(by[k], min(len(by[k]), n // 3))]
            rules[f"learned {n}" + (f" s{s}" if n < 48 else "")] = R.Mixture().fit(train_rows(sub))
    X = train_rows(tr)
    pr = [p for _, p in X]
    random.Random(0).shuffle(pr)
    rules["shuffled targets"] = R.Mixture().fit([(S, p) for (S, _), p in zip(X, pr)])
    res, A = {}, {}
    for name, rule in list(rules.items()) + [("oracle", None)]:
        A[name] = {(w["idx"], i): answer(w, q, rule, q["true"] if name == "oracle" else None) for w in te for i, q in enumerate(w["queries"])}
    info = {(w["idx"], i): (w["info"], q["t"]) for w in te for i, q in enumerate(w["queries"])}

    def acc(m, sel=lambda k: True):
        x = [v for k, v in m.items() if sel(k)]
        return round(100 * float(np.mean(x)), 1) if x else None
    grp = {"learned 3": [f"learned 3 s{s}" for s in range(5)], "learned 12": [f"learned 12 s{s}" for s in range(5)]}
    for g, ms in grp.items():
        A[g] = {k: float(np.mean([A[m][k] for m in ms])) for k in A[ms[0]]}
    names = ["uninformed", *R.EXPERTS, "untrained mixture", "shuffled targets", "learned 3", "learned 12", "learned 48", "oracle"]

    def stage(k):
        i, t = info[k]
        return None if i["kind"] != "switch" else ("before" if t < i["t1"] else f"new rule, {'1-3' if t < i['t1'] + 3 else '4+'} seen" if t < i["t2"] else f"restored, {'1-3' if t < i['t2'] + 3 else '4+'} seen")
    st = ["before", "new rule, 1-3 seen", "new rule, 4+ seen", "restored, 1-3 seen", "restored, 4+ seen"]
    print(f"train worlds {len(tr)} test worlds {len(te)} queries {len(info)}; practice solved",
          sum(h["value"] is not None for w in te for h in w["hist"]), "of", sum(len(w["hist"]) for w in te))
    print(f"{'rule':20s} all   " + " ".join(f"{k:>8s}" for k in KINDS) + "  | t=4-8  9-14  15-19 20-24 | switch stages")
    for n in names:
        m = A[n]
        res[n] = r = {"all": acc(m), **{k: acc(m, lambda x, k=k: info[x][0]["kind"] == k) for k in KINDS},
                      "by practice": [acc(m, lambda x, lo=lo, hi=hi: lo <= info[x][1] <= hi) for lo, hi in ((4, 8), (9, 14), (15, 19), (20, 24))],
                      "switch stages": {s: acc(m, lambda x, s=s: stage(x) == s) for s in st}}
        print(f"{n:20s} {r['all']:5.1f} " + " ".join(f"{r[k]:8.1f}" for k in KINDS) + "  | " + " ".join(f"{x:5.1f}" for x in r["by practice"]) + " | " + " ".join(f"{r['switch stages'][s]:5.1f}" for s in st))
    cl = {k: k[0] for k in info}
    best = max(["uninformed", *R.EXPERTS, "untrained mixture"], key=lambda n: sum(A[n].values()))
    single = max(R.EXPERTS, key=lambda n: sum(A[n].values()))
    pairs = [("learned 48", best), ("learned 48", single), ("untrained mixture", single), ("learned 48", "shuffled targets"), ("learned 48", "learned 3"), ("learned 48", "learned 12"), ("oracle", "learned 48")]
    for x, y in dict.fromkeys(pairs):
        d = paired(A[x], A[y], cl)
        res[f"{x} - {y}"] = d
        print(f"{x} - {y}: {C.fmt(d)}")
        for lo, hi in ((4, 11), (12, 24)):
            ks = [k for k in info if lo <= info[k][1] <= hi]
            e = paired({k: A[x][k] for k in ks}, {k: A[y][k] for k in ks}, cl)
            res[f"{x} - {y} | practice {lo}-{hi}"] = e
    res["strongest fixed"], res["theta"] = best, np.round(rules["learned 48"].theta, 2).tolist()
    (RES / "revise.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    {"make": cmd_make, "report": cmd_report, "explain": cmd_explain, "filing": cmd_filing}[a.cmd](a)
