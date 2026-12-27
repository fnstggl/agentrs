"""E10: does the next unfamiliar mechanism get cheaper because of earlier ones?

exam       one frozen learner on worlds of kinds it never met; error after 0, 1, 2 ... 16 experiments
cost       experiments needed for a fixed quality; worlds that never get there count as CAP (censored, reported)
memory     what is worth remembering: raw worlds looked up by similarity (episodes), counts (compressed), programs (library), nothing
curriculum who chooses the next practice world: uniform, random difficulty, error, learning progress, transfer, counterexamples
fits       saturating, power law or flat? judged on checkpoints that were not used for the fit

All learners start from the same prediction before the first observation (nothing moves), so differences are differences in learning; ``exam`` stores E(0) to prove it.
"""
from __future__ import annotations

import os
import pickle

import numpy as np

from . import graph as G
from . import hybrid as H
from . import induce as I
from . import labs as L
from . import scholar as Z
from .lives import IDEAS, order, score
from .rec import art, boot, rng, stable_seed

KS, CAP = (1, 2, 3, 4, 6, 8, 12, 16), 24
GOALS = (-1.0, -2.0, -3.0)                                                                  # log(unexplained share + 0.01): 36 %, 12.5 %, 4 %
FAR = ("longecho", "switchyard", "tripwire")


class Episodes(Z.Scholar):
    """Remembers every practice world as it was explained. In a new world it looks up the ``near`` most similar ones and expects what helped there. Storage grows with experience."""

    def __init__(self, library, store, near=12, seed=0):
        super().__init__(library, seed=seed)
        self.store, self.near, self.base = store, near, [(q["used"], q["seen"]) for q in library.items]

    def update(self, b, ob=None, extra=()):
        for q, (u, s) in zip(self.lib.items, self.base):
            q["used"], q["seen"] = u, s
        super().update(b, ob, extra)
        if self.store:
            mine = {i for s in self.used(b) for i in s}
            sim = [len(mine & e) / max(len(mine | e), 1) for e in self.store]
            top = np.argsort(sim, kind="stable")[::-1][: self.near]
            for q in self.lib.items:
                q["used"], q["seen"] = float(sum(q["id"] in self.store[i] for i in top)), float(len(top))
            super().update(b)
        return b


def load(kind, tag):
    """The frozen learner of a checkpoint, and the bytes it has to keep."""
    if kind == "base":
        return Z.Library(Z.BASE), []
    if kind == "rich":
        return Z.Library(Z.RICH), []
    p = art(f"S_{tag}.pkl")
    st = pickle.load(open(p, "rb"))
    return Z.Library.load(st["library"]), st.get("episodes", [])


def make(kind, tag, prior):
    lib, ep = load(kind, tag)
    return Episodes(lib, ep) if kind == "episodes" else H.learner(prior, lib, seed=0)


def storage(kind, tag):
    lib, ep = load(kind, tag)
    if kind == "episodes":
        return {"bytes": int(sum(2 * len(e) for e in ep) + 0), "items": len(ep)}
    return {"bytes": len(pickle.dumps([(q["p"], q["used"], q["seen"]) for q in lib.items], 4)), "items": len(lib.items)}


def exam(kind="lib", tag=None, net=None, sets=(("dev", 3), ("surprise", 8)), first=7000, ks=KS, shard=(0, 1)):
    """Worlds of unfamiliar kinds; the same worlds and the same experiments for every learner and checkpoint."""
    prior, rows = H.Prior(net) if net else None, []
    for split, per in sets:
        for f in (q for q in L.families(split) if split != "dev" or q in IDEAS):
            for i in L.usable(split, f, per, first=first)[0][shard[0]::shard[1]]:
                w, j, _ = L.cached(split, f, i)
                s = make(kind, tag, prior)
                lab, r = L.Lab(w, 1e9), rng("sustain", *w.key)
                b, e = s.begin(lab.spec), [score(j, np.repeat(np.asarray(j.y0, float)[:, None], w.T_long + 1, 1))]
                for k in range(1, max(ks) + 1):
                    ob = lab.run(L.sample_action(lab.spec, r))
                    if k in ks:
                        s.update(b, ob)
                        e.append(score(j, s.predict(b, j.y0, j.U, w.T_long)))
                    else:
                        b.add(ob)
                rows.append({"family": f, "world": i, "e": [round(float(x), 4) for x in e]})
    return {"kind": kind, "tag": tag, "net": net, "ks": (0,) + tuple(ks), "rows": rows, "storage": storage(kind, tag) if kind != "net" else None}


def cost(e, ks, goal):
    """Experiments until the error is below the goal and stays there; linear between measured numbers of runs."""
    e = np.asarray(e)
    ok = e <= goal
    for q in range(len(e)):
        if ok[q:].all():
            if q == 0:
                return 0.0
            a, b = e[q - 1], e[q]
            return float(ks[q - 1] + (ks[q] - ks[q - 1]) * (a - goal) / max(a - b, 1e-9))
    return float(CAP)


def table(res):
    """Clusters = kinds of worlds."""
    ks, by = res["ks"], [r["family"] for r in res["rows"]]
    E = np.array([r["e"] for r in res["rows"]])
    out = {"error": {k: boot(E[:, q], by) for q, k in enumerate(ks)}, "area": boot(E[:, 1:].mean(1), by), "gain 1-4": boot(E[:, ks.index(1)] - E[:, ks.index(4)], by), "gain 4-16": boot(E[:, ks.index(4)] - E[:, ks.index(16)], by)}
    for g in GOALS:
        c = np.array([cost(e, ks, g) for e in E])
        out[f"cost {g}"] = boot(c, by)
        out[f"reached {g}"] = round(float((c < CAP).mean()), 3)
    return out


# ---- memories: the same stream of worlds, different things kept ---------------------------------------------------------------------------------------------------------------
def remember(tag, n=960, seed=0, snap=(0, 15, 60, 240, 960), runs=8):
    """A fixed generous set of programs; experience only tells which of them to expect. Writes at every checkpoint the counts and the full diary: compressed and episodic memory of the same life."""
    lib = Z.Library(Z.RICH)
    s, ep = Z.Scholar(lib, seed=stable_seed("memory", seed) % 2 ** 31), []

    def keep(c):
        pickle.dump({"library": lib.state(), "episodes": [set(x) for x in ep]}, open(art(f"S_{tag}.{c}.pkl"), "wb"), 4)
    if 0 in snap:
        keep(0)
    for c, (f, i) in enumerate(order(n, seed), 1):
        w = L.cached("train", f, i)[0]
        lab, r = L.Lab(w, 1e9), rng("remember", seed, f, i)
        b = s.begin(lab.spec)
        for k in range(1, runs + 1):
            ob = lab.run(L.sample_action(lab.spec, r))
            (s.update if k == runs else type(b).add)(*((b, ob)))
        u = s.used(b)
        lib.learn(u)
        ep.append({x for q in u for x in q})
        if c in snap:
            keep(c)
    return {"tag": tag, "worlds": n, "most used": sorted(((G.show(q["p"]), q["used"]) for q in lib.items), key=lambda q: -q[1])[:12]}


# ---- who chooses the next practice world? ---------------------------------------------------------------------------------------------------------------------------------------
STYLES = ("uniform", "difficulty", "error", "progress", "transfer", "counter")


def curriculum(tag, style, n=160, seed=0, tries=600, runs=8, probes=5):
    """A learner's life in which a selector picks the kind of the next world from what it saw so far. The kinds and worlds of the final exam are unknown to it.
    transfer: utility = improvement on five fixed practice worlds since the last visit, minus a price for repeating a kind. counter: of three candidate worlds the one a learner with the generous
    hand-made programs understands but this one does not (learnable, and a counterexample to the present library). Everything the selector looks at is charged (``extra``)."""
    fams, r = sorted(L.families("train")), rng("curriculum", style, seed)
    z = I.Student(seed=stable_seed("student", seed) % 2 ** 31, tries=tries)
    u, m, last, extra, picks = {f: 0.0 for f in fams}, {f: 0 for f in fams}, {}, 0, []

    def err(lib, f, i, q=4):
        w, j, _ = L.cached("train", f, i)
        s, lab, rr = Z.Scholar(lib, seed=0), L.Lab(w, 1e9), rng("probe world", f, i)
        b = s.begin(lab.spec)
        for k in range(1, q + 1):
            ob = lab.run(L.sample_action(lab.spec, rr))
            (s.update if k == q else type(b).add)(b, ob)
        return score(j, s.predict(b, j.y0, j.U, w.T_long))
    P = [(f, L.usable("train", f, 1, first=8000)[0][0]) for f in [fams[i] for i in r.permutation(len(fams))[:probes]]]
    before = np.mean([err(z.sch.lib, *p) for p in P]) if style == "transfer" else 0.0
    stream = order(20 * n, seed)
    for c in range(n):
        if style == "uniform":
            f, i = stream.pop(0)
        elif style == "counter":
            C = [stream.pop(0) for _ in range(3)]
            g = [err(z.sch.lib, *q) - err(Z.Library(Z.RICH), *q) for q in C]
            extra += 6 * 4
            f, i = C[int(np.argmax(g))]
        else:
            if style == "difficulty":                                                       # a random level of the present ranking by error
                rank = sorted(fams, key=lambda q: u[q])
                f = rank[int(r.integers(len(rank)))] if r.random() < 0.5 else rank[int(len(rank) * r.random() ** 0.5)]
            else:
                new = [q for q in fams if m[q] == 0]
                v = np.array([u[q] - 0.02 * m[q] for q in fams])
                f = new[int(r.integers(len(new)))] if new and r.random() < 0.7 else fams[int(r.integers(len(fams)))] if r.random() < 0.3 else fams[int(np.argmax(v + 1e-6 * r.random(len(fams))))]
            i = next(b for a, b in stream if a == f) if any(a == f for a, _ in stream) else L.usable("train", f, 1, first=int(r.integers(5000)))[0][0]
            if (f, i) in stream:
                stream.remove((f, i))
        w, j, _ = L.cached("train", f, i)
        b = z.study(w, (f, i), runs)
        e = score(j, z.sch.predict(b, j.y0, j.U, w.T_long))
        if style in ("difficulty", "error"):
            u[f] = e
        if style == "progress":
            u[f], last[f] = (last[f] - e if f in last else 1.0), e
        if style == "transfer":
            if z.diary[-1]["made"]:                                                         # the library changed: did it help elsewhere?
                now = np.mean([err(z.sch.lib, *p) for p in P])
                extra += 4 * probes
                u[f], before = 0.5 * u[f] + 0.5 * (before - now), now
            else:
                u[f] *= 0.5
        m[f] += 1
        picks.append(f)
    pickle.dump(z.state(), open(art(f"S_{tag}.pkl"), "wb"), 4)
    return {"tag": tag, "style": style, "work": z.work, "extra runs": extra, "kinds visited": len(set(picks)), "most visited": sorted(((m[f], f) for f in fams), reverse=True)[:6], "library": [[G.show(q["p"]), q["origin"], q["used"], q["seen"]] for q in z.sch.lib.items]}


# ---- shape of the curve ----------------------------------------------------------------------------------------------------------------------------------------------------------
def fits(W, C, hold=1):
    """Flat, saturating C = f + a exp(-b W), power C = f + a (W+1)^-p: fitted without the last ``hold`` checkpoints, judged on them. W, C: [checkpoints], C [replicates, checkpoints]."""
    W, C = np.asarray(W, float), np.asarray(C, float)
    a, b = slice(0, len(W) - hold), slice(len(W) - hold, None)

    def line(g):
        X = np.stack([np.ones(len(W)), g], 1)
        q = np.linalg.lstsq(np.tile(X[a], (len(C), 1)), C[:, a].reshape(-1), rcond=None)[0]
        return X @ q, q
    best = {"flat": (np.full(len(W), C[:, a].mean()), None)}
    for name, G_ in (("saturating", [np.exp(-x * W) for x in np.geomspace(1e-4, 1, 40)]), ("power", [(W + 1) ** -x for x in np.linspace(0.05, 2, 40)])):
        F = [line(g) for g in G_]
        best[name] = min(F, key=lambda q: ((q[0][a] - C[:, a]) ** 2).mean())
    return {k: {"seen": round(float(((v[0][a] - C[:, a]) ** 2).mean()), 4), "held out": round(float(((v[0][b] - C[:, b]) ** 2).mean()), 4), "forecast": v[0][b].round(3).tolist()} for k, v in best.items()} | {"measured": C[:, b].mean(0).round(3).tolist()}
