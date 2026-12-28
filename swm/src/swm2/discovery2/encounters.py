"""E18, confirmation: kinds of mechanisms are met again and again. Does a learner that keeps them need less and less?

Order, checked by ``verdicts``: (1) ``python -m swm2.discovery2.encounters freeze`` writes FREEZE_E18.json: rules, hashes of modules and weights; committed. (2) Twelve further kinds are written (``newerkinds.py``), tested without any learner and
committed. (3) ``... draw`` takes the first index of all worlds from the hash of that commit. (4) The jobs run (registered through ``later``). (5) ``python -m swm2.discovery2.encounters`` judges.

Kinds: 40 of practice (new laws), and 30 the learner never practised on: the 18 of E14 (used for nothing in the development of this learner) and the 12 written after the freeze. For each of the 30 there are 16 earlier worlds with twelve
random experiments, and other worlds for the exam.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

from . import rec as R
from .rec import rng

ROLES = 2000                                                                                 # kinds with more possible assignments of roles are not kept: the search tries every one
FROZEN, DRAWN = os.path.join(R.ROOT, "FREEZE_E18.json"), os.path.join(R.ROOT, "DRAW_E18.json")
NET = "E4.kernel.s0"
SCHOOL = tuple(f"L_E18.school.{q}.pkl" for q in range(12))
TRUSTS = {f"{a}{s}": f"T_E18.{a}.s{s}.pkl" for s in range(3) for a in ("trust", "exchanged")}
MODULES = ("laws", "recall", "sorting", "encounters", "steady", "ceiling", "grown", "hybrid", "kernel", "nets", "packs", "labs", "lives", "families", "engines", "extras", "newkinds", "fields", "sustain", "claims")
MET, KNOWN, NEW, RIVALS, KS = (0, 1, 2, 4, 8, 16), 3, 5, 12, (1, 2, 3, 4, 6, 8, 12)
BIG = dict(R=12, h=64, steps=100)
RULES = {
    "K1": "New laws of the 40 practice kinds are understood with fewer experiments with the memory. Log ratio of the experiments to 12.5 %, practised learner / memory with learned trust (three trainings). SUPPORTED if the interval lies above 0 and "
          "the interval against trust learned with exchanged signs lies above 0. UNSUPPORTED if the upper end is below log 1.1.",
    "K2": "Where a kind was never met the memory does no harm. 30 kinds, their own spaces taken out, mean error over 1 to 12 experiments. SUPPORTED if the interval of the gain over the practised learner lies above -0.05, UNSUPPORTED if it lies below.",
    "K3": "Sixteen earlier worlds of a kind make the next one cheaper. 30 kinds, log ratio of experiments, memory without the kind / memory with it. SUPPORTED if this interval and the one against the practised learner lie above 0, UNSUPPORTED if the "
          "upper end is below log 1.1.",
    "K4": "It keeps growing: 16 against 4 earlier worlds, mean error. SUPPORTED if the interval lies above 0, UNSUPPORTED if the upper end is below 0.03.",
    "K5": "It works without names of kinds: the same 16 worlds per kind in one heap, sorted by the learner itself, against memory without the kinds, mean error. SUPPORTED if this interval and the one against the practised learner "
          "lie above 0, UNSUPPORTED if the upper end is below 0.05.",
    "K6": "The sorting matters: against groups of the same sizes filled at random, mean error. SUPPORTED if the interval lies above 0, UNSUPPORTED if the upper end is below 0.03.",
    "K7": "Better than going on practising: 12 kinds drawn by lot, against the practised network trained further on the same 16 worlds and told the kind, mean error. SUPPORTED if the interval lies above 0, UNSUPPORTED if it lies below 0.",
    "K8": "At least half of the experiments are saved after 16 encounters: log ratio practised learner / memory. SUPPORTED if the interval lies above log 2, UNSUPPORTED if it lies below.",
}


# ---- earlier encounters and the rival ----------------------------------------------------------------------------------------------------------------------------------------------------
def pack(name, split, kinds, per, first):
    """Worlds of kinds with twelve random experiments each. split: one name, or one per kind."""
    from . import newkinds, packs                                                            # noqa: F401  (registers the kinds)
    if isinstance(split, str):
        return packs.build(name, split, kinds, per, first=first)
    from . import newerkinds                                                                 # noqa: F401
    import pickle
    parts = [(packs.build(f"{name}.{s}", s, [k for k, q in zip(kinds, split) if q == s], per, first=first), packs.load(f"{name}.{s}")) for s in sorted(set(split))]
    D = {k: np.concatenate([d[k] for _, d in parts]) if isinstance(parts[0][1][k], np.ndarray) else sum((list(d[k]) for _, d in parts), []) for k in parts[0][1]}
    pickle.dump(D, open(R.art(f"g_{name}.pkl"), "wb"), 4)
    return {"worlds": len(D["family"]), "rejected": {k: v for r, _ in parts for k, v in r["rejected"].items()}, "transitions": sum(r["transitions"] for r, _ in parts)}


def tune(tag, family, dataset, worlds, net="E4.kernel.s0", steps=300, lr=5e-4, seed=0):
    """Strongest simple rival: the practised learner goes on practising on the same earlier worlds of this one kind. It is told which worlds belong together and that the new world is of this kind; the memory has to find that out."""
    from . import kernel, newkinds, nets                                                     # noqa: F401  (register learner and kinds)
    return nets.fit(tag, dataset=dataset, init=net, families=[family], worlds=worlds, steps=steps, lr=lr, seed=seed, every=steps, valid="dev")


def exam(**kw):
    from . import newerkinds, recall                                                         # noqa: F401
    return recall.exam(**kw)


def rival(**kw):
    from . import fields, newerkinds                                                         # noqa: F401
    return fields.exam(**kw)


# ---- order of events ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
def freeze(rate):
    if os.path.exists(FROZEN):
        raise SystemExit("already frozen")
    if os.path.exists(os.path.join(R.HERE, "newerkinds.py")):
        raise SystemExit("the new kinds must be written after the freeze")
    c = {"rules": RULES, "rival": {"lr": rate, "steps": 300}, "weights": {n: R.file_hash(R.art(n)) for n in (*TRUSTS.values(), *SCHOOL, f"P_{NET}.pkl")}, "modules": {m: R.file_hash(os.path.join(R.HERE, m + ".py")) for m in MODULES}}
    c["seal"] = R.digest(c)
    R.write_json(FROZEN, c)


def intact():
    c = R.read_json(FROZEN)
    s = dict(c)
    assert s.pop("seal") == R.digest(s), "the freeze was edited"
    return [n for n, h in c["weights"].items() if R.file_hash(R.art(n)) != h] + [m for m, h in c["modules"].items() if R.file_hash(os.path.join(R.HERE, m + ".py")) != h]


def draw():
    if os.path.exists(DRAWN):
        raise SystemExit("already drawn")
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=R.HERE, check=True).stdout.strip()
    if git("status", "--porcelain", "--", "newerkinds.py", FROZEN) or intact():
        raise SystemExit("commit the kinds first; frozen files must be unchanged")
    h, f = git("log", "-1", "--format=%H", "--", "newerkinds.py"), git("log", "-1", "--format=%H", "--", FROZEN)
    subprocess.run(["git", "merge-base", "--is-ancestor", f, h], cwd=R.HERE, check=True)
    from . import labs, newerkinds, newkinds
    first, kinds = 100000 + int(h[:4], 16), {**{k: "fresh" for k in newkinds.NEW}, **{k: "later" for k in newerkinds.NEW}}
    c = {}
    for k, s in kinds.items():
        w = labs.cached(s, k, labs.usable(s, k, 1, first=first, limit=400)[0][0])[0]
        c[k] = [w.N, w.M]
    d = {"commit of the kinds": h, "commit of the freeze": f, "first": first, "kinds": kinds, "sizes": c, "rivals": sorted(np.array(list(kinds))[rng("rivals of E18", h).permutation(len(kinds))[:RIVALS]].tolist())}
    d["seal"] = R.digest(d)
    R.write_json(DRAWN, d)


def define(add, modules, practised, schooled):
    if not os.path.exists(DRAWN):
        return
    from . import labs
    d, z = R.read_json(DRAWN), R.read_json(FROZEN)["rival"]
    Q, kinds, first = (*modules, "newkinds", "newerkinds", "encounters"), d["kinds"], d["first"]
    mine, need = (f"P_{NET}.pkl", *SCHOOL, *TRUSTS.values()), (practised, *schooled)
    kw = dict(experiment="E18", mem=1, split="confirm")
    for f in labs.families("train"):
        add(f"E18.c.known.{f}", "encounters.exam", Q, dict(family=f, split="train", net=NET, memory=SCHOOL, trusts=TRUSTS, first=first, n=KNOWN), needs=need, reads=mine, prio=4, **kw)
    add("E18.c.pack", "encounters.pack", (*Q, "packs"), dict(name="e18_c", split=list(kinds.values()), kinds=list(kinds), per=max(MET), first=first + 1000), writes=("g_e18_c.pkl",), prio=1, category="environment", **kw)
    new, sizes, heap = tuple(f"L_E18.c.school.{q}.pkl" for q in range(10)), sorted({tuple(s) for s in d["sizes"].values()}), {}
    for q in range(10):
        add(f"E18.c.school.{q}", "recall.school", Q, dict(name=new[q], part=q, parts=10, levels=MET[1:], dataset="e18_c", **BIG), needs=("E18.c.pack",), reads=("g_e18_c.pkl",), writes=(new[q],), prio=2, category="training", **kw)
    for a in ("sorted", "exchanged"):
        heap[a] = tuple(f"L_E18.c.{a}.{x}{y}.pkl" for x, y in sizes)
        for (x, y), h in zip(sizes, heap[a]):
            add(f"E18.c.sleep.{a}.{x}{y}", "sorting.sleep", (*Q, "packs", "sorting"), dict(dataset="e18_c", size=[x, y], name=h, exchanged=a == "exchanged", **BIG), needs=("E18.c.pack",), reads=("g_e18_c.pkl",), writes=(h,), prio=2, category="training", **kw)
    for f, s in kinds.items():
        same = dict(family=f, split=s, first=first, n=NEW)
        add(f"E18.c.new.{f}", "encounters.exam", Q, dict(net=NET, memory=[*SCHOOL, *new], trusts=TRUSTS, levels=MET, **same), needs=(*need, *(f"E18.c.school.{q}" for q in range(10))), reads=(*mine, *new), prio=4, **kw)
        for a in heap:
            add(f"E18.c.{a}.{f}", "encounters.exam", Q, dict(net=NET, memory=[*SCHOOL, *heap[a]], trusts=TRUSTS, levels=(0,), **same), needs=(*need, *(f"E18.c.sleep.{a}.{x}{y}" for x, y in sizes)), reads=(*mine, *heap[a]), prio=4, **kw)
        if f in d["rivals"]:
            t = f"E18.c.tune.{f}"
            add(t, "encounters.tune", (*Q, "nets"), dict(tag=t, family=f, dataset="e18_c", worlds=max(MET), **z), needs=("E18.c.pack", practised, "G.build.dev"), reads=("g_e18_c.pkl", "g_dev.pkl", f"P_{NET}.pkl"), writes=(f"P_{t}.pkl",), prio=3, category="training", **{**kw, "mem": 2})
            add(f"E18.c.rival.{f}", "encounters.rival", (*Q, "fields"), dict(nets={"tuned": t, "practised": NET}, ks=KS, **same), needs=(t,), reads=(f"P_{t}.pkl", f"P_{NET}.pkl"), prio=4, **kw)


# ---- judging -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def table(jobs):
    """{kind: job} -> {arm: [worlds, runs]}, kind of every world, (kind, index) of every world. An arm that a world does not have is nan."""
    rows = [(k, q) for k, j in jobs.items() for q in R.result(j)["rows"]]
    arms = sorted({a for _, q in rows for a, v in q["x"].items() if not any(isinstance(z, str) or z is None for z in v)})
    n = max(len(v) for _, q in rows for v in q["x"].values())
    return {a: np.array([q["x"].get(a, [np.nan] * n) for _, q in rows], float) for a in arms}, np.array([k for k, _ in rows]), [(k, q["world"]) for k, q in rows]


def costs(E):
    from .sustain import cost
    return np.log([[cost([0.01, *e], [0, *KS], -2) for e in part] for part in E])


def judge(known, new, heaps, rivals):
    """known, new, heaps {arm: ...}, rivals: outputs of ``table``."""
    from .claims import boot
    three = lambda X, l, a="trust": np.stack([X[f"{l}|{a}{s}"] for s in range(3)])
    (A, f, _), (B, g, key) = known, new
    for q in heaps.values():
        assert q[2] == key, "different worlds"
    ca, cb = lambda E: costs(E), {l: costs(three(B, l)) for l in MET}
    general = costs(B["0|general"][None])
    e = {l: three(B, l).mean(-1) for l in MET}
    H = {a: three(q[0], 0).mean(-1) for a, q in heaps.items()}
    C, c, ck = rivals
    at = [key.index(k) for k in ck]
    assert np.allclose(C["practised"], B["0|general"][at], atol=0.02), "the rival saw other experiments"
    ga = costs(A["60|general"][None])
    m = {"K1 experiments saved, practice kinds": boot(ga - ca(three(A, 60)), f), "K1 against exchanged signs": boot(ca(three(A, 60, "exchanged")) - ca(three(A, 60)), f), "K2 kind never met": boot(B["0|general"].mean(-1)[None] - e[0], g),
         "K3 experiments saved, 16 encounters against none": boot(cb[0] - cb[16], g), "K4 16 against 4 encounters": boot(e[4] - e[16], g), "K5 sorted by itself against no memory of the kind": boot(e[0] - H["sorted"], g),
         "K6 sorted against random groups": boot(H["exchanged"] - H["sorted"], g), "K7 against further practice": boot(C["tuned"].mean(-1)[None] - e[16][:, at], c), "K8 experiments saved against the practised learner": boot(general - cb[16], g),
         "K5 sorted by itself against the practised learner": boot(B["0|general"].mean(-1)[None] - H["sorted"], g)}
    v, up = {}, lambda q, lo, hi: "SUPPORTED" if q[1] > lo else "UNSUPPORTED" if q[2] < hi else "INCONCLUSIVE"
    q = list(m.values())
    v["K1"] = up(q[0], 0, np.log(1.1))
    if v["K1"] == "SUPPORTED" and q[1][1] <= 0:
        v["K1"] = "INCONCLUSIVE"
    v.update(K2=up(q[2], -0.05, -0.05), K3=up(q[3], 0, np.log(1.1)), K4=up(q[4], 0, 0.03), K5=up(q[5], 0, 0.05), K6=up(q[6], 0, 0.03), K7=up(q[7], 0, 0), K8=up(q[8], np.log(2), np.log(2)))
    for k, i in (("K3", 8), ("K5", 9)):                                                      # a gain over a harmful memory is none
        if v[k] == "SUPPORTED" and q[i][1] <= 0:
            v[k] = "INCONCLUSIVE"
    mean = lambda x, k: np.mean([x[..., k == z].mean() for z in np.unique(k)])
    curve = lambda E, k: np.mean([np.nanmean(E[k == z], 0) for z in np.unique(k)], 0).round(3).tolist()
    part = lambda s: np.isin(g, s)
    from . import newkinds
    old = part(list(newkinds.NEW))
    return {"verdicts": v, "measured": m,
            "experiments to 12.5 % (geometric mean, 24 = not reached)": {"practice kinds": {"practised learner": round(float(np.exp(mean(ga, f))), 2), **{f"memory, own kind from {l} worlds": round(float(np.exp(mean(ca(three(A, l)), f))), 2) for l in (0, 60)}},
                                                                         "new kinds": {"practised learner": round(float(np.exp(mean(general, g))), 2), **{f"met {l} times": round(float(np.exp(mean(cb[l], g))), 2) for l in MET},
                                                                                       **{f"{a} heap": round(float(np.exp(mean(costs(three(q[0], 0)), g))), 2) for a, q in heaps.items()}}},
            "curves": {"runs": list(KS), "practice kinds": {"practised learner": curve(A["60|general"], f), "memory": curve(three(A, 60).mean(0), f), "kind without the numbers of the world": curve(A["60|usual law of the kind"], f)},
                       "new kinds": {"practised learner": curve(B["0|general"], g), **{f"met {l} times": curve(three(B, l).mean(0), g) for l in MET}, **{f"{a} heap": curve(three(q[0], 0).mean(0), g) for a, q in heaps.items()}},
                       "12 kinds": {"further practice": curve(C["tuned"], c), "practised learner": curve(C["practised"], c), "met 16 times": curve(three(B, 16).mean(0)[at], c)}},
            "the two groups of new kinds apart": {n: {"K3": boot((cb[0] - cb[16])[:, w], g[w]), "K5": boot((e[0] - H["sorted"])[:, w], g[w])} for n, w in (("18 of E14", old), ("12 written after the freeze", ~old))},
            "by kind": {k: {"practised": round(float(B["0|general"][g == k].mean()), 2), **{str(l): round(float(e[l][:, g == k].mean()), 2) for l in MET}, **{a: round(float(H[a][:, g == k].mean()), 2) for a in H}} for k in np.unique(g)}}


def verdicts():
    from . import labs
    d = R.read_json(DRAWN)
    s = dict(d)
    assert s.pop("seal") == R.digest(s), "the draw was edited"
    J = {"known": {f: f"E18.c.known.{f}" for f in labs.families("train")}, "new": {f: f"E18.c.new.{f}" for f in d["kinds"]}, **{a: {f: f"E18.c.{a}.{f}" for f in d["kinds"]} for a in ("sorted", "exchanged")}, "rival": {f: f"E18.c.rival.{f}" for f in d["rivals"]}}
    lost = [j for q in J.values() for j in q.values() if not R.done(j)]
    if lost:
        return {"verdicts": {k: "NOT TESTED" for k in RULES}, "missing": lost}
    bad = intact()
    if bad:
        return {"verdicts": {k: "NOT TESTED" for k in RULES}, "changed after the freeze": bad}
    T = {n: table(q) for n, q in J.items()}
    return judge(T["known"], T["new"], {a: T[a] for a in ("sorted", "exchanged")}, T["rival"])


if __name__ == "__main__":
    import json
    a = sys.argv[1:]
    if a[:1] == ["freeze"]:
        freeze(float(a[1]))
    elif a[:1] == ["draw"]:
        draw()
    else:
        r = verdicts()
        R.write_json(os.path.join(R.ROOT, "ENCOUNTERS.json"), r)
        print(json.dumps(r, indent=1))
