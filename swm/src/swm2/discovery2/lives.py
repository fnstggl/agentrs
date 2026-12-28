"""E3, E5, E10: lives of the inventing learner and what they are worth afterwards.

life       a sequence of practice worlds under one condition; the resulting library is an artifact
exam       a frozen library learns new worlds from scratch with 1..12 experiments (the library may still explain, never change)
surprise   one world with a mechanism no practice family has; one invention; does it help in the next world of that kind, and what does a wrong or a random idea do there?
gating     representation insufficiency test: does the effect of j on i depend on a third channel? (mixed finite difference from designed starts)
"""
from __future__ import annotations

import pickle

import numpy as np

from . import graph as G
from . import hybrid as H
from . import induce as I
from . import labs as L
from . import scholar as Z
from .rec import art, boot, rng, stable_seed

KS = (1, 2, 4, 8, 12)


def load_library(tag):
    if tag == "none":                                                                       # the net alone: one program with impossible odds, so nothing is ever chosen
        lib = Z.Library(Z.BASE)
        for q in lib.items:
            q["seen"] = 1e12
        return lib
    if tag in ("base", "rich"):
        return Z.Library(Z.BASE if tag == "base" else Z.RICH)
    return Z.Library.load(pickle.load(open(art(f"S_{tag}.pkl"), "rb"))["library"])


def order(n, seed, families=None, worlds=5000, split="train"):
    """The worlds of a life. ``worlds``: how many different laws per family exist for it."""
    fams, r = sorted(families or L.families(split)), rng("life", seed)
    out = []
    while len(out) < n:
        f, i = fams[int(r.integers(len(fams)))], int(r.integers(worlds))
        if not L.cached(split, f, i)[2]:
            out.append((f, i))
    return out


def life(tag, n=240, seed=0, tries=1200, families=None, nfam=None, worlds=5000, runs=8, mode="full", snap=(), net=None):
    """mode: full | noinvent (experience only changes the odds of the given programs) | shuffled (increments of another moment: invents from nonsense) | flatsearch (the search itself does not learn)
    | nomemory (inventions are thrown away after each world) | macros (random programs instead of invented ones, as many as the paired full life kept)."""
    if nfam:
        families = sorted(L.families("train"))
        families = [families[i] for i in np.sort(rng("families", seed, nfam).permutation(len(families))[:nfam])]
    z = I.Student(seed=stable_seed("student", seed) % 2 ** 31, tries=tries, inventing=mode not in ("noinvent", "macros"), learned_search=mode != "flatsearch", consolidate=mode != "nomemory", net=net)
    if mode == "macros":
        r, p = rng("macros", seed), I.Proposer(False)
        while len(z.sch.lib.items) < 3 + 9:
            q = p.fresh(r)
            if G.ok(q, 2) and G.size(q) > 1 and G.slots(q):
                z.sch.lib.add(q)
    src = None
    if mode == "shuffled":
        rs = rng("shuffled", seed)

        def src(lab, a, k):
            ob = lab.run(a)
            d = np.diff(ob["y"], axis=0)[rs.permutation(ob["T"])]                              # true increments at wrong moments
            return dict(ob, y=np.concatenate([ob["y"][:1], ob["y"][:1] + np.cumsum(d, 0)]))
    trace = []
    for c, (f, i) in enumerate(order(n, seed, families, worlds)):
        w = L.cached("train", f, i)[0]
        z.study(w, (f, i), runs, src)
        trace.append([len(z.sch.lib.items), z.work["candidates"], len(z.diary[-1]["made"])])
        if c + 1 in snap:
            pickle.dump(z.state(), open(art(f"S_{tag}.{c + 1}.pkl"), "wb"), 4)
    pickle.dump(z.state(), open(art(f"S_{tag}.pkl"), "wb"), 4)
    return {"tag": tag, "mode": mode, "families": families, "worlds": n, "work": z.work, "trace": trace[:: max(1, n // 24)], "library": [[G.show(q["p"]), q["origin"], q["used"], q["seen"], q["born"]] for q in sorted(z.sch.lib.items, key=lambda q: -q["used"])],
            "search": {f"{a}>{b}": round(v, 2) for (a, b), v in sorted(z.prop.count.items(), key=lambda q: -q[1])[:25]}, "moves": z.prop.moves}


def score(j, P):
    """Log unexplained share of a world: as for the neural learners (mean over questions inside the log)."""
    return float(np.log(np.mean(j.errors(P) ** 2) + 0.01))


def learn(sch, w, j, seed, ks=KS, extra=()):
    lab, r, out = L.Lab(w, 1e9), rng("exam", seed, *w.key), []
    b = sch.begin(lab.spec)
    for k in range(1, max(ks) + 1):
        ob = lab.run(L.sample_action(lab.spec, r))
        if k in ks:
            sch.update(b, ob, extra)
            out.append(score(j, sch.predict(b, j.y0, j.U, w.T_long)))
        else:
            b.add(ob)
    return out, b


def exam(tag, net=None, sets=(("train", 2), ("dev", 6)), ks=KS, first=2000, seed=0, habits=None, knobs=None):
    out, prior = {}, H.Prior(net) if net else None
    for split, per in sets:
        x, fam = [], []
        for f in L.families(split):
            for i in L.usable(split, f, per, first=first)[0]:
                w, j, _ = L.cached(split, f, i)
                x.append(learn(H.learner(prior, load_library(tag), habits, knobs, seed=0), w, j, seed, ks)[0])
                fam.append(f)
        x = np.array(x)
        out[split] = {"ks": ks, "x": x.round(4).tolist(), "fam": fam, "mean": np.mean([x[[g == f for g in fam]].mean(0) for f in sorted(set(fam))], 0).round(4).tolist()}
    return {"tag": tag, "sets": out}


# ---- one surprise -----------------------------------------------------------------------------------------------------------------------------------------------------------
S, K = lambda i: ("s", i), lambda v: ("k", float(v))
# what the missing idea is, written by a person: the upper bound of the comparison (never shown to the learner)
IDEAS = {"gate3": [("mul", ("sub", S(1), S(0)), ("inv", ("add", K(1.0), ("exp", ("mul", K(-4.0), ("sub", S(2), K(0.25)))))))], "allee": [("mul", S(0), ("sq", S(0)))], "vardelay": [("tanh", ("delay", S(0), K(1.0)))],
         "fuse": [("gate", ("gt", K(0.6), ("peak", ("abs", ("sub", S(0), S(1))))), ("sub", S(1), S(0)))], "melt": [("relu", ("sub", S(0), K(0.2)))], "burst": [("leak", ("inv", ("add", K(1.0), ("exp", ("mul", K(-4.0), S(0))))), K(1.0))],
         "rootfinder": [("inv", ("add", S(0), K(0.05)))], "controller": [("integ", ("sub", S(0), S(1)))],
         "longecho": [("delay", S(0), K(1.7))], "switchyard": [("mul", S(0), ("tanh", ("mul", K(5.0), S(1))))], "tripwire": [("latch", S(0), K(0.5), K(-0.5)), ("mul", S(1), ("latch", S(0), K(0.5), K(-0.5)))],
         "highwater": [("peak", ("abs", S(0))), ("mul", S(1), ("peak", ("abs", S(0))))], "lateproduct": [("delay", S(0), K(1.6)), ("delay", ("mul", S(0), S(1)), K(1.6))],
         "crossgate": [("mul", S(2), ("inv", ("add", K(1.0), ("exp", ("mul", K(-6.0), ("sub", S(0), S(1)))))))]}


def surprise(tag, family, pair, net=None, split="surprise", tries=4000, runs=12, seed=0, ks=(1, 2, 3, 4, 6, 8, 12)):
    """World A (one, new kind) -> at most two inventions -> world B (same kind, other law, other units and order of channels) and world C (another kind)."""
    fams = [f for f in L.families(split) if f in IDEAS]
    other = fams[(fams.index(family) + 1 + pair % (len(fams) - 1)) % len(fams)]
    g = L.usable(split, family, 2 * pair + 2, first=3000, limit=400)[0]                       # some kinds are rarely eligible
    c = L.usable(split, other, pair + 1, first=4000, limit=400)[0]
    A, B, C = L.cached(split, family, g[2 * pair]), L.cached(split, family, g[2 * pair + 1]), L.cached(split, other, c[pair])

    def discover(world, name):
        st = pickle.load(open(art(f"S_{tag}.pkl"), "rb")) if tag not in ("base", "rich") else None
        z = I.Student.load(st) if st else I.Student(load_library(tag), net=net)
        z.seed, z.opt["tries"], z.opt["rounds"] = stable_seed("surprise", seed, name) % 2 ** 31, tries, 2
        n0 = {q["id"] for q in z.sch.lib.items}
        z.study(world, ("surprise", name), runs, after=(runs,))
        return [q["p"] for q in z.sch.lib.items if q["id"] not in n0], z.work["candidates"], z.diary[-1]["made"]
    mine, looked, made = discover(A[0], (family, pair))
    wrong, _, _ = discover(C[0], (other, pair, "wrong"))
    r, p = rng("random idea", family, pair, seed), I.Proposer(False)
    rand = []
    while len(rand) < max(1, len(mine)):
        q = p.fresh(r, room=4)
        if G.ok(q, 3) and G.slots(q) and G.size(q) > 2 and G.expressible([i["mark"] for i in load_library(tag).items], G.signature(q)) < I.NEW:
            rand.append(q)
    res = {}
    for arm, ideas in (("without", []), ("idea", mine), ("random", rand), ("wrong", wrong), ("oracle", IDEAS[family])):
        for where, (w, j, _) in (("same", B), ("other", C)) if arm in ("without", "idea") else (("same", B),):
            lib = load_library(tag)
            for q in ideas:
                k = lib.add(q, "surprise")
                if k is not None:                                                           # one world's worth of credit: provisional, not established
                    lib.items[k].update(used=1.0, seen=1.0)
            res[f"{arm}.{where}"] = learn(H.learner(net, lib, seed=0), w, j, seed, ks)[0]
    return {"family": family, "pair": pair, "ks": ks, "ideas": [G.show(q) for q in mine], "wrong": [G.show(q) for q in wrong], "random": [G.show(q) for q in rand], "made": made, "looked": looked, "x": res}


# ---- is the language of pairs enough? ------------------------------------------------------------------------------------------------------------------------------------------
def gating(split, family, index, reps=6, seed=0):
    """For receiver i, sender j and any third channel g: D = [f_i(+j,+g) - f_i(-j,+g)] - [f_i(+j,-g) - f_i(-j,-g)] measured with real short runs from designed starts.
    Pairwise laws d y_i = sum_j F_j(y_i, y_j) have D = 0 for g not in {i, j}. Returns the largest z value and the triple."""
    w = L.cached(split, family, index)[0]
    if w.fixed or w.N < 3:
        return None
    lab, r = L.Lab(w, 1e9), rng("gating", seed, *w.key)
    lo, hi = lab.spec["lo"], lab.spec["hi"]
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    best, runs = [], 0
    for j in range(w.N):
        for g in range(j + 1, w.N):
            acc = np.zeros((reps, w.N))
            for q in range(reps):
                base = mid + half * r.uniform(-0.4, 0.4, w.N)
                for a, b in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                    y = base.copy()
                    y[j], y[g] = mid[j] + 0.8 * a * half[j], mid[g] + 0.8 * b * half[g]
                    ob = lab.run({"y0": y.tolist(), "segs": [], "T": w.T // 2, "fine": True})
                    acc[q] += a * b * (ob["y"][1] - ob["y"][0]) / half                        # the first step: before anything else can act back
                    runs += 1
            z = acc.mean(0) / (acc.std(0, ddof=1) / np.sqrt(reps) + 1.4 * w.sigma * 0.25 * 2 / half / np.sqrt(reps))
            for i in range(w.N):
                if i not in (j, g):
                    best.append((abs(float(z[i])), i, j, g, float(acc.mean(0)[i])))
    best.sort(reverse=True)
    return {"family": family, "index": index, "z": best[0][0], "triple": best[0][1:4], "size": best[0][4], "tests": len(best), "runs": runs}


def gatings(split="dev", per=6, train=("lotka", "duffing", "conduct", "meanfield", "crowding", "shares", "descent", "porous")):
    out = []
    for s, fams in ((split, [f for f in L.families(split) if f in IDEAS]), ("train", train)):
        for f in fams:
            out += [q for q in (gating(s, f, i) for i in L.usable(s, f, per, first=5000)[0]) if q]
    return {"rows": out}
