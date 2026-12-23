"""Cycle 12: logic circuits as a benchmark nobody built for this learner.

    python p8_circ.py data                # two-level: Espresso examples (ptolemy.berkeley.edu, espresso-book-examples.tar.gz) unpacked in cand/esp
    python p8_circ.py data --set ml       # multi-level: LGSynth91 BLIF files (ddd.fit.cvut.cz, LGSynth91.7z) unpacked in cand/mcnc/x
    python p8_circ.py screen              # design circuits only: does another output, taken as a part, open a hard output?
    python p8_circ.py ladder [--set ml]   # design circuits (test circuits only after the runs): how many outputs can be reached step by step from those learnable alone?
    python p8_circ.py stream ...          # the learner on a stream of outputs; see P8_LEDGER.md, cycle 12

A circuit is a set of input vectors; every output is one task: for some vectors the learner sees whether the output is on. Outputs keep the
order of the file. Circuits are the units of splitting and of every interval. Raw tables stay outside the repository.
"""
import argparse
import functools
import json
import math
import multiprocessing as mp
import pickle
import re
import time

import p8common as C                                                           # noqa: F401  (puts swm/src on the path, one thread per process: before numpy)

import numpy as np

from p8common import P8, RES                                                   # noqa: F401
from swm2.sl import bools as B
from swm2.sl.setlearn import SetLearner, make_case, ok
from swm2.sl.sets import Domain

SRC, OUT = P8.parent / "cand" / "esp" / "espresso-book-examples" / "examples", P8 / "circ"
LO, HI = 6, 14                                                                # inputs


def make_data():
    raw, why = {}, {}
    for f in sorted(p for p in SRC.rglob("*") if p.is_file()):
        t = f.read_text(errors="replace")
        i = re.search(r"^\.i\s+(\d+)", t, re.M)
        if not i or not LO <= int(i[1]) <= HI:
            continue
        try:
            n, outs = B.read_pla(t)
        except ValueError as e:
            why[f.name] = str(e)
            continue
        full, seen, keep = B.domain(n).FULL, set(), []
        for on, dc in outs:                                                   # one task per distinct output with something to learn
            care = full & ~dc
            on &= care
            if min(bin(on).count("1"), bin(care & ~on).count("1")) >= 4 and (on, care) not in seen:
                seen.add((on, care))
                keep.append((on, care))
        if len(keep) >= 4:
            raw[f.name] = (n, keep)
    groups = []                                                               # the same circuit under two names counts once
    for k, (n, o) in sorted(raw.items(), key=lambda z: (-len(z[1][1]), z[0])):
        for g in groups:
            m, q = raw[g]
            if m == n and len(set(o) & set(q)) * 2 >= len(o):
                why[k] = "same as " + g
                break
        else:
            groups.append(k)
    names = sorted(groups)
    names = [names[i] for i in np.random.default_rng(20261224).permutation(len(names))]
    d = {"design": {k: raw[k] for k in names[:len(names) // 3]}, "test": {k: raw[k] for k in names[len(names) // 3:]}}
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "splits.pkl").open("wb") as h:
        pickle.dump(d, h)
    print("left out", why)
    print({s: (len(v), sum(len(o) for _, o in v.values())) for s, v in d.items()}, "design:", {k: (n, len(o)) for k, (n, o) in d["design"].items()})


ML, NVEC, CAP = P8.parent / "cand" / "mcnc" / "x" / "LGSynth91" / "blif", 2048, 24


def make_ml():
    """Combinational multi-level circuits with at least four usable outputs; 2,048 random input vectors where a full table would be too large."""
    raw, why, esp = {}, {}, {s: {k.split(".")[0] for k in split(s)} for s in ("design", "test")}
    for f in sorted(ML.glob("*.blif")):
        try:
            net = B.read_blif(f.read_text(errors="replace"))
        except ValueError as e:
            why[f.stem] = str(e)
            continue
        n = len(net[0])
        N = 1 << n if n <= 11 else NVEC
        r = np.random.default_rng([41, n])
        cols = [B.domain(n).ATOMS[f"x{i + 1}"] for i in range(n)] if n <= 11 else [int.from_bytes(r.bytes(N // 8), "little") for _ in range(n)]
        full, keep = (1 << N) - 1, []
        seen = set(cols) | {full & ~c for c in cols}
        for o in B.simulate(net, cols, full):
            k = bin(o).count("1")
            if min(k, N - k) >= (4 if n <= 11 else 16) and o not in seen:
                seen |= {o, full & ~o}
                keep.append(o)
        if len(keep) >= 4:
            raw[f.stem] = (n, N, cols, keep, net)
        else:
            why[f.stem] = "too few usable outputs"
    names = sorted(raw)
    fixed = {s: [k for k in names if k in esp[s]] for s in esp}               # a circuit of the first set keeps its side
    rest = [k for k in names if k not in fixed["design"] + fixed["test"]]
    rest = [rest[i] for i in np.random.default_rng(20261225).permutation(len(rest))]
    c = max(0, len(names) // 3 - len(fixed["design"]))
    d = {"design": {k: raw[k] for k in sorted(fixed["design"] + rest[:c])}, "test": {k: raw[k] for k in sorted(fixed["test"] + rest[c:])}}
    with (OUT / "ml.pkl").open("wb") as h:
        pickle.dump(d, h)
    print("left out", why)
    print({s: (len(v), sum(len(o[3]) for o in v.values())) for s, v in d.items()}, "design:", {k: (v[0], len(v[3])) for k, v in d["design"].items()})


def split(name, which="esp") -> dict:
    with (OUT / {"esp": "splits.pkl", "ml": "ml.pkl"}[which]).open("rb") as h:
        return pickle.load(h)[name]


def circuit(name) -> tuple:
    """(domain, [(on set, set of vectors that count)]) of a loaded circuit; at most CAP neighbouring outputs of the multi-level ones."""
    v = _G["d"][name]
    if len(v) == 2:
        return B.domain(v[0]), v[1]
    n, N, cols, outs, _ = v
    s = int(np.random.default_rng([42, n]).integers(max(1, len(outs) - CAP + 1)))
    return B.sampled(cols, N), [(o, (1 << N) - 1) for o in outs[s:s + CAP]]


def moved(s: int, n: int, m: int) -> int:
    """A function of n inputs as a function of m inputs: extra inputs are ignored, missing ones are 0."""
    size = 1 << min(n, m)
    s &= (1 << size) - 1
    while size < 1 << m:
        s |= s << size
        size *= 2
    return s


def _screen(j):
    name, other, budget = j
    n, outs = _G["d"][name]
    m, alien = _G["d"][other]
    D, t0 = B.domain(n), time.process_time()
    todo, got = dict(enumerate(outs)), {}

    def hit(e, v, ev):
        for k in [k for k, (on, care) in todo.items() if not (v[0] ^ on) & care]:
            got[k] = (ev, D.size(e))
            todo.pop(k)
        return not todo
    D.search([D.View()], D.costs(D.INNATE, {}), {}, budget, hit)
    hard, res = sorted(todo), {}
    alien = [moved(on, m, n) for on, _ in alien]
    for lab, sets in (("same circuit", None), ("other circuit", alien)):
        ok = []
        for k in hard:
            parts = [on for i, (on, _) in enumerate(outs) if i != k] if sets is None else sets[:len(outs) - 1]
            X = Domain({**D.ATOMS, **{f"p{i}": s for i, s in enumerate(parts)}}, D.UN, D.BI, D.SYM, D.INNATE, D.FULL, D.n)
            on, care = outs[k]
            ev, done = X.search([X.View()], X.costs(X.INNATE, {}), {}, 5000, lambda e, v, ev: not (v[0] ^ on) & care)
            ok.append(ev if done else None)
        res[lab] = ok
    return {"name": name, "inputs": n, "outputs": len(outs), "solved": sorted(v[0] for v in got.values()), "hard": len(hard), **res, "cpu": round(time.process_time() - t0, 1)}


_G: dict = {}


def screen(a):
    d = _G["d"] = split("design")
    ks = sorted(d)
    with mp.get_context("fork").Pool(a.workers) as p:
        R = p.map(_screen, [(k, ks[(i + 1) % len(ks)], a.B) for i, k in enumerate(ks)], chunksize=1)
    for r in R:
        print(f"{r['name']:14s} inputs {r['inputs']:2d} outputs {r['outputs']:3d} solved at 5k/100k {sum(e <= 5000 for e in r['solved']):3d} {len(r['solved']):3d} hard {r['hard']:3d} | "
              f"with the other outputs as parts {sum(x is not None for x in r['same circuit']):3d}, with another circuit's {sum(x is not None for x in r['other circuit']):3d} | cpu {r['cpu']}")
    T = lambda f: sum(f(r) for r in R)
    print("tasks", T(lambda r: r["outputs"]), "solved at 5k", T(lambda r: sum(e <= 5000 for e in r["solved"])), "at", a.B, T(lambda r: len(r["solved"])), "hard", T(lambda r: r["hard"]),
          "opened by the same circuit", T(lambda r: sum(x is not None for x in r["same circuit"])), "by another circuit", T(lambda r: sum(x is not None for x in r["other circuit"])))
    with (OUT / "screen.pkl").open("wb") as h:
        pickle.dump(R, h)


# ------------------------------------------------------------------------------------------------ learning


ARMS = {"no memory": dict(count_a=None), "counts": {}, "counts + stored": dict(store=True), "own operations": dict(store=True, build=True),
        "own operations + retry": dict(store=True, build=True, retry=6), "own operations + retry, random labels": dict(store=True, build=True, retry=6, permute=1)}
FIRST = list(ARMS)                                                            # the arms of the first registration
ARMS |= {"counts + stored, plain first": dict(store=True, plain_first=True), "own operations + retry, plain first": dict(store=True, build=True, retry=6, plain_first=True)}
SHAPE, RELATED = (8, 10), 4


def cases(name: str, frac: float, alien=None) -> tuple:
    """(domain, [(case, on set, hidden labels)]). One random split of the vectors per circuit, the same for all its outputs, so hidden values of one output
    are never shown through another. alien = name of another circuit: its outputs as functions of this circuit's inputs (control)."""
    D, outs = circuit(name)
    size, n0 = D.n, len(outs)
    if alien:
        v, inputs = _G["d"][alien], [D.ATOMS[k] for k in D.ATOMS]
        if len(v) == 2:
            m = len(inputs)
            outs = [(moved(on, v[0], m), moved(care, v[0], m)) for on, care in v[1]]
        else:
            outs = [(o, D.FULL) for o in B.simulate(v[4], [inputs[i % len(inputs)] for i in range(v[0])], D.FULL) if 0 < o < D.FULL]
    r = np.random.default_rng([31, int(math.log2(size)) if size != NVEC or len(D.ATOMS) == 11 else len(D.ATOMS), n0]).permutation(size)
    a = int(size * frac)
    b = (size + a) // 2
    m = np.zeros((3, size), dtype=np.uint8)
    m[0, r[:a]] = m[1, r[a:b]] = m[2, r[b:]] = 1
    F, G, H = [int.from_bytes(np.packbits(q, bitorder="little").tobytes(), "little") for q in m]
    pc, out, xs = lambda s: bin(s).count("1"), [], list(D.ATOMS.values())
    for i, (on, care) in enumerate(outs):
        f = F & care
        p = pc(on & f)
        fe = [p / max(1, pc(f))] + [pc(on & f & xs[k]) / max(1, p) - 0.5 if k < len(xs) else 0.0 for k in range(max(HI, len(xs)))]
        out.append((make_case(f"{alien or name}:{i}", on, f, G & care, fe), on, H & care))
    return D, out


def answer(L, c, on, hid, B_) -> dict:
    A = L.solve(c, B_)
    own = [s for s in L.R.symbols(A.expr) if s in L.ops] if A.solved else []
    return {"solved": A.solved, "right": bool(A.solved and ok(L.value_, (on & hid, hid & ~on))), "evals": A.evals, "own": len(own), "built": any(from_built(L, s) for s in own),
            "at query": L.built_at_query}, A


def from_built(L, s) -> bool:
    return L.ops[s].how == "built" or any(from_built(L, q) for q in L.R.symbols(L.ops[s].expr) if q in L.ops and q != s)


def _cells(j):
    """One query. Its circuit's other outputs in random order: the first four are the related evidence R, the rest is the other experience E.
    Cells: nothing, R, E, E then R. Control: E from another circuit of the same split, moved to these inputs."""
    name, q, arm, frac, B_, other = j["name"], j["q"], j["arm"], j["frac"], j["B"], j["other"]
    D, cs = cases(name, frac)
    order = [i for i in np.random.default_rng([32, q] + ([j["draw"]] if j.get("draw") else [])).permutation(len(cs)) if i != q]
    R_, E_ = [cs[i] for i in order[:RELATED]], [cs[i] for i in order[RELATED:]]
    t0, out = time.process_time(), {}
    new = lambda: SetLearner(D, shape=SHAPE, **ARMS[arm])

    def after(tasks, L):
        for c, on, hid in tasks:
            A = L.solve(c, B_)
            L.observe(c, A)
        return L

    def ask(L):
        r, A = answer(L, *cs[q], B_)
        r |= {"rules": len(L.ops), "build evals": L.build_evals + L.query_evals}
        return r | {"rule": rule_of(L, A.expr) if A.solved else None} if j.get("show") else r
    out["none"] = ask(new())
    if arm != "no memory":
        out["R"] = ask(after(R_, new()))
        L = after(E_, new())
        out["E"] = ask(L)
        out["E+R"] = ask(after(R_, L))
        if other:
            _, al = cases(name, frac, alien=other)
            L = after((al * 3)[:len(E_)], new())
            out["X"] = ask(L)
            out["X+R"] = ask(after(R_, L))
    return {"cells": out, "n_other": len(E_), "cpu": round(time.process_time() - t0, 1)}


def run(a):
    d = _G["d"] = split(a.split, a.set)
    ks, J = sorted(d), []
    for i, k in enumerate(ks):
        n = len(circuit(k)[1])
        qs = np.random.default_rng([33, i]).permutation(n)[:a.queries]
        J += [{"name": k, "q": int(q), "arm": m, "frac": a.frac, "B": a.B, "other": ks[(i + 1) % len(ks)] if a.control else None} | ({"draw": w} if w else {})
              for w in range(a.first, a.first + a.draws) for q in qs for m in (a.arms or FIRST)]
    from p8common import run_jobs
    J.sort(key=lambda j: -len(circuit(j["name"])[1]) * len(circuit(j["name"])[0].ATOMS))
    run_jobs(OUT / f"cells_{a.tag}.jsonl", J, _cells, a.workers)
    report(a)


def again(a):
    """Every --draws-th stored query is run again; the cells must repeat, and the rules are written out for p8_circ_recount.py --tag <tag>_again."""
    _G["d"] = split(a.split, a.set)
    rows, same, n = [json.loads(l) for l in (OUT / f"cells_{a.tag}.jsonl").open()], 0, 0
    rows = sorted(rows, key=lambda r: r["_k"])[::a.draws]
    with mp.get_context("fork").Pool(a.workers) as p, (OUT / f"stream_{a.tag}_again.jsonl").open("w") as f:
        for i, r in p.imap_unordered(functools.partial(C._numbered, _cells), [(i, {**r, "show": 1}) for i, r in enumerate(rows)], chunksize=1):
            for c, x in r["cells"].items():
                same, n = same + ({k: v for k, v in x.items() if k != "rule"} == rows[i]["cells"][c]), n + 1
                f.write(json.dumps({"name": rows[i]["name"], "arm": rows[i]["arm"], "frac": rows[i]["frac"], "cell": c, "rows": [{"out": rows[i]["q"], **x}]}) + "\n")
    print(json.dumps({"queries run again": len(rows), "cells": n, "identical": same}))


# ---- streams: every output of a circuit once, in random order; answered before it is learned from


def rule_of(L, e) -> list:
    """The answer and the own rules it needs, as they are now (kept outside the repository; p8_circ_recount.py scores it again)."""
    need, todo = {}, [e]
    while todo:
        for s in L.R.symbols(todo.pop()):
            if s in L.ops and s not in need:
                need[s] = L.ops[s].expr
                todo.append(need[s])
    return [e, need]


def _stream(j):
    name, arm, frac, B_ = j["name"], j["arm"], j["frac"], j["B"]
    D, cs = cases(name, frac)
    t0, rows, kw = time.process_time(), [], ARMS[arm] | ({"pool": j["pool"]} if j.get("pool") else {})
    L, order = SetLearner(D, shape=SHAPE, **kw), np.random.default_rng([34, j["order"]]).permutation(len(cs)).tolist()
    for i in order:
        c, on, hid = cs[i]
        r, A = answer(L, c, on, hid, B_)
        row = {"out": i, **r, "rules": len(L.ops), "rule": rule_of(L, A.expr) if A.solved else None}
        L.observe(c, A)
        rows.append(row)
    return {"rows": rows, "build evals": L.build_evals + L.query_evals, "revised": sum("revised" in q for q in L.log), "cpu": round(time.process_time() - t0, 1)}


def stream(a):
    d = _G["d"] = split(a.split, a.set)
    J = [{"name": k, "arm": m, "frac": a.frac, "B": a.B, "order": o, "pool": a.pool} for o in range(a.orders) for m in (a.arms or FIRST) for k in d if m != "no memory" or o == 0]
    J.sort(key=lambda j: -len(circuit(j["name"])[1]) * len(circuit(j["name"])[0].ATOMS))
    from p8common import run_jobs
    run_jobs(OUT / f"stream_{a.tag}.jsonl", J, _stream, a.workers)
    stream_report(a)


def stream_report(a) -> dict:
    from p8_frozen import cboot
    rows = [json.loads(l) for l in (OUT / f"stream_{a.tag}.jsonl").open()]
    val, res = {}, {}                                                         # arm -> (circuit, output) -> mean over orders
    for f in ("right", "solved"):
        for r in rows:
            for x in r["rows"]:
                val.setdefault((r["arm"], f), {}).setdefault((r["name"], x["out"]), []).append(int(x[f]))
    arms = [m for m in ARMS if (m, "right") in val]
    m_ = lambda m, k, f="right": float(np.mean(val[m, f][k]))
    ks = sorted(val[arms[0], "right"])
    cl = {k: k[0] for k in ks}
    for m in arms:
        R = [r for r in rows if r["arm"] == m]
        res[m] = {"right": round(sum(m_(m, k) for k in ks), 1), "solved": round(sum(m_(m, k, "solved") for k in ks), 1), "orders": len({r["order"] for r in R}),
                  "build evals per output": round(sum(r["build evals"] for r in R) / sum(len(r["rows"]) for r in R)), "cpu": round(sum(r["cpu"] for r in R))}
        half = lambda lo, hi: [int(x["right"]) for r in R for i, x in enumerate(r["rows"]) if lo <= i / len(r["rows"]) < hi]
        if m != "no memory":
            base = [k for k in ks if val[arms[0], "right"][k][0]]
            res[m]["kept of the answers right without memory, %"] = round(100 * float(np.mean([m_(m, k) for k in base])), 1)
            res[m]["right by quarter of the stream, %"] = [round(100 * float(np.mean(half(q / 4, q / 4 + 0.25))), 1) for q in range(4)]
    for m, n in [("own operations + retry", x) for x in arms] + [("own operations", x) for x in ("no memory", "counts + stored")] + [("counts + stored", "no memory")] + [(x + ", plain first", y) for x in ("counts + stored", "own operations + retry") for y in ("no memory", x)]:
        if m != n and m in arms and n in arms:
            res[f"{m} - {n}"] = cboot({k: m_(m, k) - m_(n, k) for k in ks}, cl)
    print("outputs", len(ks), "circuits", len({k[0] for k in ks}))
    for k, v in res.items():
        print(f"{k:60s}", v)
    if a.split == "test":
        (RES / f"circ_{a.tag}.json").write_text(json.dumps({"outputs": len(ks), "circuits": len({k[0] for k in ks}), **res}, indent=1))
    return res


def reach(a):
    """Outputs right in at least two orders and wrong for no memory with many more evaluations (runs `tag` and `tag`_long)."""
    load = lambda tag, arm: [r for r in map(json.loads, (OUT / f"stream_{tag}.jsonl").open()) if r["arm"] == arm]
    long = {(r["name"], x["out"]): x["right"] for r in load(a.tag + "_long", "no memory") for x in r["rows"]}
    res = {}
    for m in [m for m in ARMS if m != "no memory"]:
        n, built = {}, {}
        for r in load(a.tag, m):
            for x in r["rows"]:
                k = (r["name"], x["out"])
                n[k] = n.get(k, 0) + x["right"]
                built[k] = built.get(k, 0) + (x["right"] and x["built"])
        new, lost = [k for k in n if n[k] >= 2 and not long[k]], [k for k in n if n[k] <= 1 and long[k]]
        res[m] = {"new": len(new), "in circuits": len({k[0] for k in new}), "most in one circuit": max([sum(k[0] == c for k in new) for c in {k[0] for k in new}], default=0),
                  "with a built rule in two orders": sum(built[k] >= 2 for k in new), "right in at most one order but right for the long search": len(lost)}
        print(f"{m:45s}", res[m])
    if a.split == "test":
        (RES / f"circ_{a.tag}_reach.json").write_text(json.dumps(res, indent=1))


def layers(a):
    """How many layers of own rules lie under each right answer that no memory does not have (1 = a rule built or stored from raw inputs)."""
    rows, res = [json.loads(l) for l in (OUT / f"stream_{a.tag}.jsonl").open()], {}
    base = {(r["name"], x["out"]): x["right"] for r in rows if r["arm"] == "no memory" for x in r["rows"]}
    syms = lambda e: [e[0]] if len(e) == 1 else [s for q in e[1:] for s in syms(q)]

    def deep(e, need, seen):
        for s in set(syms(e)):
            if s in need and s not in seen:
                seen[s] = 1 + deep(need[s], need, seen)
        return max([seen[s] for s in set(syms(e)) if s in need], default=0)
    for m in [m for m in ARMS if any(r["arm"] == m for r in rows) and m != "no memory"]:
        n, best = {}, {}
        for r in rows:
            for x in r["rows"] if r["arm"] == m else []:
                if x["right"] and not base[r["name"], x["out"]]:
                    k = deep(*x["rule"], {})
                    n[k] = n.get(k, 0) + 1
                    best[r["name"]] = max(best.get(r["name"], 0), k)
        res[m] = {"new right answers by layers, all orders": dict(sorted(n.items())), "circuits with 4 or more layers": {k: v for k, v in sorted(best.items()) if v >= 4}}
        print(f"{m:45s}", res[m])
    if a.split == "test":
        (RES / f"circ_{a.tag}_layers.json").write_text(json.dumps(res, indent=1))


# ---- the ladder check


def _ladder(j):
    """Is output i right on the hidden vectors when the TRUE functions of the outputs `have` are available as parts?"""
    name, i, have = j
    D, outs = circuit(name)
    c, on, hid = cases(name, _G["frac"])[1][i]
    E = Domain({**D.ATOMS, **{f"p{k}": outs[k][0] for k in have}}, D.UN, D.BI, D.SYM, D.INNATE, D.FULL, D.n)
    L = SetLearner(E, shape=SHAPE, store=True, build=True)
    A = L.solve(c, 5000)
    v = L.value_ if A.solved else None
    if v is None and L._build(c) and "r1" in L.ops:
        v = E.value(L.ops["r1"].expr, E.View(), {})
    return name, i, bool(v is not None and ok(v, (on & hid, hid & ~on)))


def ladder(a):
    d, _G["frac"] = split(a.split, a.set), a.frac
    _G["d"] = d
    n = {k: len(circuit(k)[1]) for k in d}
    K, steps, live = {k: [] for k in d}, {k: [] for k in d}, sorted(d)
    with mp.get_context("fork").Pool(a.workers) as p:
        while live:
            R = p.map(_ladder, [(k, i, tuple(K[k])) for k in live for i in range(n[k]) if i not in K[k]], chunksize=1)
            for k in list(live):
                new = [r[1] for r in R if r[0] == k and r[2]]
                steps[k].append(len(new))
                K[k] += new
                if not new or len(K[k]) == n[k]:
                    live.remove(k)
        R = p.map(_ladder, [(k, i, tuple(q for q in range(n[k]) if q != i)) for k in d for i in range(n[k]) if i not in K[k]], chunksize=1)
    al = sum(s[0] for s in steps.values())
    res = {"circuits": len(d), "outputs": sum(n.values()), "learnable alone": al, "step by step": sum(map(len, K.values())), "with all other outputs as perfect parts":
           sum(map(len, K.values())) + sum(r[2] for r in R), "steps per circuit": steps}
    print(json.dumps(res))
    (RES / f"circ_ladder_{a.set}{'_test' if a.split == 'test' else ''}.json").write_text(json.dumps(res, indent=1))


def gain(a):
    """Does the ladder say where memory pays? Per circuit: share of outputs that become reachable after the first step of the ladder against the gain of
    a learner over no memory (runs `tag`), rank correlation with a one-sided permutation test; and T(E) - T(0) (runs `tag`_cells) with and without a ladder."""
    from p8_frozen import cboot
    A = json.loads((RES / f"circ_ladder_{a.set}{'_test' if a.split == 'test' else ''}.json").read_text())["steps per circuit"]
    v, n = {}, {}
    for r in map(json.loads, (OUT / f"stream_{a.tag}.jsonl").open()):
        v.setdefault(r["arm"], {}).setdefault(r["name"], []).append(sum(x["right"] for x in r["rows"]))
        n[r["name"]] = len(r["rows"])
    ks = sorted(A)
    room = np.array([sum(A[k][1:]) / n[k] for k in ks])
    rank = lambda x: np.array([np.mean((x < z) + 0.5 * (x == z)) for z in x])
    rho = lambda x, y: float(np.corrcoef(rank(x), rank(y))[0, 1])
    parts = {"without a ladder": room == 0, "with a ladder": room > 0, "with a third step": np.array([sum(A[k][2:]) > 0 for k in ks])}
    res = {"circuits, outputs": {q: [int(s.sum()), sum(n[k] for k, t in zip(ks, s) if t)] for q, s in parts.items()}, "gain over no memory": {}, "T(E) - T(0)": {}}
    for m in [m for m in ARMS if m in v and m != "no memory"]:
        d = np.array([np.mean(v[m][k]) - np.mean(v["no memory"][k]) for k in ks])
        g, rng = d / [n[k] for k in ks], np.random.default_rng(0)
        r = rho(room, g)
        res["gain over no memory"][m] = {"rank correlation": round(r, 2), "p, one-sided": round((1 + sum(rho(room, rng.permutation(g)) >= r - 1e-9 for _ in range(9999))) / 10000, 4),
                                         "outputs gained": {q: round(float(d[s].sum()), 1) for q, s in parts.items()}}
        print(f"{m:45s}", res["gain over no memory"][m])
    f = OUT / f"cells_{a.tag}_cells.jsonl"
    rows = list(map(json.loads, f.open())) if f.exists() else []
    for m in [m for m in ARMS if any(r["arm"] == m for r in rows)]:
        for q, s in parts.items():
            on = {k for k, t in zip(ks, s) if t}
            c = {(r["name"], r["q"]): {k: int(x["right"]) for k, x in r["cells"].items()} for r in rows if r["arm"] == m and r["name"] in on}
            res["T(E) - T(0)"].setdefault(m, {})[q] = [len(c), cboot({k: x["E+R"] - x["E"] - x["R"] + x["none"] for k, x in c.items()}, {k: k[0] for k in c})]
        print(f"{m:45s}", res["T(E) - T(0)"][m])
    if a.split == "test":
        (RES / f"circ_{a.tag}_gain.json").write_text(json.dumps(res, indent=1))


def _ideal(j):
    """PRIVILEGED control. The queries of one circuit as in `_cells`, but the memory is perfect: of the outputs it has met it knows the TRUE function of every one
    that can be learned step by step from the others it has met (the ladder inside that set). Cells: nothing, R, E, both."""
    name, qs = j
    n, memo = len(cases(name, _G["frac"])[1]), {}

    def right(i, have):
        k = (i, tuple(sorted(have)))
        if k not in memo:
            memo[k] = _ladder((name, i, k[1]))[2]
        return memo[k]

    def learned(met):
        K = set()
        while new := {i for i in met if i not in K and right(i, K)}:
            K |= new
        return K
    out = []
    for q in qs:
        order = [int(i) for i in np.random.default_rng([32, q]).permutation(n) if i != q]
        R_, E_ = order[:RELATED], order[RELATED:]
        K = {"none": set(), "R": learned(R_), "E": learned(E_), "E+R": learned(order)}
        out.append({"name": name, "q": q, "arm": "perfect memory", "cells": {c: {"right": right(q, k), "known": len(k)} for c, k in K.items()}})
    return out


def ideal(a):
    """Could any learner with this search compound here? T(E) - T(0) of a perfect memory on the queries of the runs `tag`_cells."""
    from p8_frozen import cboot
    d, _G["frac"] = split(a.split, a.set), a.frac
    _G["d"], ks, J = d, sorted(d), []
    for i, k in enumerate(ks):                                     # the same queries as in `run`
        n = len(circuit(k)[1])
        if n > 1:
            J.append((k, [int(q) for q in np.random.default_rng([33, i]).permutation(n)[:a.queries]]))
    with mp.get_context("fork").Pool(a.workers) as p:
        rows = [r for x in p.imap_unordered(_ideal, sorted(J, key=lambda j: -len(circuit(j[0])[1])), chunksize=1) for r in x]
    c = {(r["name"], r["q"]): {k: int(x["right"]) for k, x in r["cells"].items()} for r in rows}
    A = json.loads((RES / f"circ_ladder_{a.set}{'_test' if a.split == 'test' else ''}.json").read_text())["steps per circuit"]
    res = {"queries": len(c), "circuits": len({k[0] for k in c}), "right": {m: sum(x[m] for x in c.values()) for m in ("none", "R", "E", "E+R")},
           "needs both": sum(x["E+R"] and not x["E"] and not x["R"] for x in c.values()), "T(E) - T(0)": {}}
    for q, f in (("all", lambda k: True), ("without a ladder", lambda k: sum(A[k][1:]) == 0), ("with a ladder", lambda k: sum(A[k][1:]) > 0), ("with a third step", lambda k: sum(A[k][2:]) > 0)):
        z = {k: x["E+R"] - x["E"] - x["R"] + x["none"] for k, x in c.items() if f(k[0])}
        res["T(E) - T(0)"][q] = [len(z), cboot(z, {k: k[0] for k in z})]
    print(json.dumps(res))
    with (OUT / f"ideal_{a.tag}.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    if a.split == "test":
        (RES / f"circ_{a.tag}_ideal.json").write_text(json.dumps(res, indent=1))


def report(a):
    from p8_frozen import cboot
    rows = [json.loads(l) for l in (OUT / f"cells_{a.tag}.jsonl").open()]
    res = {"queries": len({(r["name"], r["q"]) for r in rows}), "circuits": len({r["name"] for r in rows}), "arms": {}}
    print(res)
    for m in ARMS:
        q = {(r["name"], r["q"], r.get("draw", 0)): r["cells"] for r in rows if r["arm"] == m}
        if not q:
            continue
        cl, cells = {k: k[0] for k in q}, list(next(iter(q.values())))
        v = lambda c, k, f="right": int(q[k][c][f])
        z = {"right": {c: sum(v(c, k) for k in q) for c in cells}, "solved": {c: sum(v(c, k, "solved") for k in q) for c in cells}}
        if len(cells) > 1:
            z["E+R - none"] = cboot({k: v("E+R", k) - v("none", k) for k in q}, cl)
            z["T(E) - T(0)"] = cboot({k: v("E+R", k) - v("E", k) - v("R", k) + v("none", k) for k in q}, cl)
            z["built rule used, right"] = sum(q[k]["E+R"]["right"] and q[k]["E+R"]["built"] for k in q)
        if "X" in cells:
            z["X+R - none"] = cboot({k: v("X+R", k) - v("none", k) for k in q}, cl)
            z["E+R - X+R"] = cboot({k: v("E+R", k) - v("X+R", k) for k in q}, cl)
        res["arms"][m] = z
        print(m, json.dumps(z))
    print("cpu", round(sum(r["cpu"] for r in rows)))
    if a.split == "test":
        (RES / f"circ_{a.tag}.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("data", "screen", "ladder", "stream", "stream_report", "reach", "layers", "gain", "ideal", "run", "report", "again"))
    ap.add_argument("--B", type=int, default=0, help="evaluations; 5,000, for screen 100,000")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--split", default="design")
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--frac", type=float, default=0.75)
    ap.add_argument("--queries", type=int, default=8)
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--control", type=int, default=0)
    ap.add_argument("--set", choices=("esp", "ml"), default="esp")
    ap.add_argument("--orders", type=int, default=3)
    ap.add_argument("--pool", type=int, default=0)
    ap.add_argument("--draws", type=int, default=1, help="run: random choices of the related evidence per query, numbered from --first; again: every n-th query")
    ap.add_argument("--first", type=int, default=0)
    a = ap.parse_args()
    a.B = a.B or (100000 if a.cmd == "screen" else 5000)
    {"data": lambda a: make_ml() if a.set == "ml" else make_data(), "screen": screen, "ladder": ladder, "stream": stream, "stream_report": stream_report, "reach": reach, "layers": layers, "gain": gain, "ideal": ideal, "run": run, "report": report, "again": again}[a.cmd](a)
