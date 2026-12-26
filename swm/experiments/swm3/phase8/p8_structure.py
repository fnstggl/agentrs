"""Cycle 2 diagnostics: where could reusable structure help? (source stream only)

    python p8_structure.py overlap     # exact / template / ordered-fragment recurrence of later verified programs
    python p8_structure.py execute     # run the prefix's templates directly on EVERY later task, charged
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from p8common import P8, RES, Stream, run_jobs

from swm2.sl import templates as T
from swm2.ws.program import names, parse, run_safe, size, subtrees
from swm2.ws.program import Registry

REG = Registry()
_G: dict = {}


def multiset(e):
    return tuple(sorted(Counter("LIT" if T.slot_type(n) == "C" else n for n in names(e)).items()))


def overlap(run):
    st = Stream(run)
    pre = [(p, parse(t)) for p, t in st.corpus(1, 512)]
    post = [(p, parse(t)) for p, t in st.corpus(513, 1071)]
    ex = {e for _, e in pre}
    tp = {T.abstract(e)[0] for _, e in pre}
    ms = {multiset(T.abstract(e)[0]) for _, e in pre}
    frag = defaultdict(set)
    for p, e in pre:
        for ctx, _ in T.fragments(e):
            frag[T.abstract(ctx)[0]].add(p)
    pairs = {(s[0], i, c[0]) for _, e in pre for s in subtrees(T.abstract(e)[0]) for i, c in enumerate(s[1:])}
    ops = {n for _, e in pre for n in names(T.abstract(e)[0])}
    c = Counter()
    for p, e in post:
        t = T.abstract(e)[0]
        c["n"] += 1
        c["exact program seen"] += e in ex
        c["template seen (constants re-bound)"] += t in tp
        c["same operation counts seen"] += multiset(t) in ms
        c["counts seen but order or roles new"] += multiset(t) in ms and t not in tp
        c["not a seen template"] += t not in tp
        if t not in tp:
            fr = [T.abstract(ctx)[0] for ctx, inner in T.fragments(e) if ctx[0] != "?G"]
            split = any(T.abstract(ctx)[0] in frag and T.abstract(inner)[0] in tp | {("x",)}
                        for ctx, inner in T.fragments(e) if size(ctx) < size(e) or inner != ("x",))
            c["new template: composition of seen ordered fragments"] += split
            c["new template: all parent-child pairs seen"] += all((s[0], i, k[0]) in pairs for s in subtrees(t)
                                                                 for i, k in enumerate(s[1:]))
            c["new template: all operations seen"] += all(n in ops for n in names(t))
            del fr
    c["templates in prefix"] = len(tp)
    c["programs in prefix"] = len(pre)
    # how often are the operation counts ambiguous about structure?
    by = defaultdict(set)
    for _, e in pre + post:
        t = T.abstract(e)[0]
        by[multiset(t)].add(t)
    c["count signatures"] = len(by)
    c["count signatures with >1 real structure"] = sum(len(v) > 1 for v in by.values())
    print(run, json.dumps(c, indent=1))
    return dict(c)


def execute_one(job):
    st, lib = _G["st"], _G["lib"]
    task = st.S.task(st.tids[job["pos"] - 1])
    outs = st.S.test_outputs(st.tids[job["pos"] - 1])
    ex = T.Exec(task.demo_in)
    dom = T.domains(task)
    f = st.F[job["pos"] - 1]
    order = range(len(lib))
    if job["order"] == "near":
        d = [min(float(((((st.F[p - 1] - f) * _G["scale"]) ** 2).sum())) for p in it["src"]) for it in lib]
        order = np.argsort(d, kind="stable")
    elif job["order"] == "freq":
        order = sorted(order, key=lambda i: -len(lib[i]["src"]))
    first = hit = None
    correct = False
    found = 0
    for i in order:
        it = lib[i]
        for b in T.bindings(it["t"], dom, it["b"]):
            e = T.fill(it["t"], b)
            if T.same(ex.vals(e), task.demo_out):
                found += 1
                if first is None:
                    first = ex.evals
                    preds = [run_safe(e, x, REG) for x in task.test_in]
                    correct = all(p is not None and p.shape == o.shape and bool((p == o).all())
                                  for p, o in zip(preds, outs))
                    hit = int(i)
            if ex.evals >= job["B"]:
                break
        if ex.evals >= job["B"] or first is not None:
            break
    return {"solved": first is not None, "correct": bool(correct), "first": first, "evals": ex.evals, "tpl": hit}


def execute(run, B, workers):
    st = Stream(run)
    from p8common import prefix_scale
    lib: dict = {}
    for p, t in st.corpus(1, 512):
        tpl, b = T.abstract(parse(t))
        lib.setdefault(tpl, {"t": tpl, "b": b, "src": []})["src"].append(p)
    _G.update(st=st, lib=list(lib.values()), scale=prefix_scale(st.F[:512]))
    out = {"templates": len(lib)}
    ver = {r["pos"] for r in st.rows if r.get("corpus") and r["pos"] > 512}
    for order in ("near", "freq"):
        rows = run_jobs(P8 / f"tplexec_{run}.jsonl", [{"pos": p, "order": order, "B": B} for p in range(513, 1072)],
                        execute_one, workers, 8)
        for scope, k in (("all", lambda p: True), ("L1-verified", lambda p: p in ver), ("others", lambda p: p not in ver)):
            rr = [r for r in rows if k(r["pos"])]
            fs = [r["first"] for r in rr if r["correct"]]
            out[f"{order}|{scope}"] = {"n": len(rr), "solved": sum(r["solved"] for r in rr),
                                       "correct": sum(r["correct"] for r in rr),
                                       "median evals to solution": float(np.median(fs)) if fs else None,
                                       "correct within 100": sum(r["correct"] and r["first"] <= 100 for r in rr),
                                       "correct within 300": sum(r["correct"] and r["first"] <= 300 for r in rr),
                                       "median evals if unsolved": float(np.median([r["evals"] for r in rr if not r["solved"]] or [0]))}
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--run", default="L1_main,L1_shuf")
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    res = {r: overlap(r) if a.cmd == "overlap" else execute(r, a.B, a.workers) for r in a.run.split(",")}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"structure_{a.cmd}.json").write_text(json.dumps(res, indent=1))
