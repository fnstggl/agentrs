"""Operations made by the learner itself (swm2.investigation.forms), over generations. Every stage brings tasks whose hidden functions act on the hidden functions of the stage before.

Lineages (the same tasks for all):
  recursive   own operations of earlier stages are building material; after every stage all old operations are revised in the light of all evidence
  unrevised   the same without revision
  ancestor    starts every stage without memory: the first improver, again and again
  unrelated   building material of the same size from another world
  flat        memory without composition: operations of up to four inputs, learned whole and pooled over tasks (``forms.Flat``)
Learners without this kind of memory: ``surface`` (best free surface from the rows of the task alone), ``conventional`` (ridge, kernels, Gaussian process, neighbours, forest, boosting; chosen by
5-fold error), ``network`` (trained on the same tasks to answer from the rows it reads). ``true`` has the hidden functions: the ceiling."""
import time

import numpy as np

from swm2.investigation import evidence as E
from swm2.investigation import forms as F
from swm2.investigation import ladder as L
from swm2.investigation import meta as M

ROWS = (24, 48)


def lineage(kind, seed, E, W, count):
    """-> (Forms, record per stage)"""
    m, rec = F.Forms(name=f"{kind}{seed}_"), []
    for g, w in enumerate(E):
        t = time.process_time()
        if kind == "ancestor":
            m = F.Forms(name=f"{kind}{seed}_{g}_")
        if kind == "unrelated" and g:                                                        # what this lineage found is taken away, somebody else's is put in its place
            m.old = foreign(seed, g)
            m.fixed = {k: F.V.LEARNED[k] for k in {o for t_ in m.old for o in ops(t_)}}
        F.learn(m, w)
        new = m.advance()
        r = {"programs": [str(t_) for t_ in new], "found": F.found(new, W[g]), "explained": m.log[-1]["explained"], "tasks": w.B, "cost": m.log[-1]["cost"]}
        if kind == "recursive" and m.past:
            r["objective"] = F.revise(m)
            r["found_all_after_revision"] = [F.found(m.old, x) for x in W[:g + 1]]
        rec.append({**r, "cpu_s": round(time.process_time() - t, 1)})
    return m, rec


def ops(t):
    return set() if isinstance(t, int) else {t[0]}.union(*[ops(q) for q in t[1:]])


def foreign(seed, g):
    """True functions of another world, the levels below g + 1: the best material of the wrong kind."""
    return [t for l in F.ladder((seed, "other"), g) for t in l]


def mixed(W, seed):
    """Level g functions on another inner computation than the one they always came with: combinations that no task of the experience held."""
    out = {}
    for g in range(1, len(W)):
        k = len(W[g])
        out[f"new {g + 1}"] = [(t[0], W[g][(i + 1) % k][1], t[2]) for i, t in enumerate(W[g])]
    return out


def combined(w, m):
    """Learner for new combinations: stored computations and, one inside the other, own operations. Every operation may take any stored computation as its first or second quantity. What is
    found must be better than the same search on scrambled answers."""
    names, r = sorted(m.fixed, key=lambda k: int(k.split("_")[-1])), F.S.rng("forming", "scramble", w.B, w.n)
    out = []
    for i in range(w.B):
        n, X, y = w.n, w.Z[i, :F.D], w.y[i]
        Q, tags = m.values(X[:, :n])
        G = F.ground(X[:, :n], y[:n])
        A_ = F.scrambled(y[:n], G[1], r) @ G[0]
        zero, best, low = ((A_ / np.diag(G[0])) ** 2).mean(1), (np.inf, None), np.full(len(A_), np.inf)
        P = F.pairs(tags, True)
        inner = P >= F.D
        for k in names:
            for s in (1, -1):                                                                # the sign of a stored computation is an accident of how it was found
                S_ = np.where(inner, s, 1)
                q = np.arange(len(P)) if s == 1 else np.flatnonzero(inner.any(1))
                if not len(q):
                    continue
                e = F.many(G[0], A_, F.U.std(m.fixed[k](S_[q, :1] * Q[P[q, 0]], S_[q, 1:] * Q[P[q, 1]]), n))
                low, e = np.minimum(low, e.min(0)), e[:, 0]
                j = int(e.argmin())
                if e[j] < best[0]:
                    best = (float(e[j]), (k, *P[q[j]], *S_[q[j]]))
        if best[1] and F.chance(low, zero):
            k, a, b, u, v = best[1]
            A = np.concatenate([X, m.values(X)[0][F.D:]]) if max(a, b) >= F.D else X
            c = F.U.std(m.fixed[k](u * A[a], v * A[b]), n)
            K = 100.0 + 3.0 * X[:, :n].T @ X + F.RHO * np.outer(c[:n], c)
            p = np.linalg.solve(K[:, :n] + np.eye(n), y[:n]) @ K
            out.append(((p - y)[n:] ** 2).mean() / w.loss()[i])
        else:
            out.append(1.0)
    return np.log(out)


def run(seed=0, levels=3, count=48, each=24, flat=False, rivals=True, steps=1500):
    t0, W = time.time(), F.ladder(seed, levels, flat=flat)
    E = [F.world(("stage", seed, g), count, 128, x) for g, x in enumerate(W)]
    out = {"seed": seed, "flat": flat, "count": count, "lineages": {}, "exam": {}}
    say = lambda *a: print("forming", seed, *a, round(time.time() - t0), "s", flush=True)
    m = {}
    for kind in ("recursive", "unrevised", "ancestor", "unrelated") if not flat else ("recursive", "ancestor"):
        m[kind], out["lineages"][kind] = lineage(kind, seed, E, W, count)
        say(kind, [r["found"] for r in out["lineages"][kind]], [r["cpu_s"] for r in out["lineages"][kind]])
    cells = {f"level {g + 1}": x for g, x in enumerate(W)}
    look = lambda f: {f"{c} {n}": np.round(f(F.world(("exam", seed, c, n), each, n, x), c), 4).tolist() for c, x in cells.items() for n in ROWS}
    last = {}                                                                                # the ancestor keeps what it found at every level, though it could never build on it
    for g, w in enumerate(E):
        a = F.Forms(name=f"kept{seed}_{g}_")
        last[g] = [t for t in F.learn(a, w).advance()] if "ancestor" in m else []
    old = [t for g in last for t in last[g]]
    arms = {"recursive": lambda w, c: F.answer(w, m["recursive"].old), "ancestor": lambda w, c: F.answer(w, old), "true": lambda w, c: F.answer(w, [t for x in W for t in x]), "surface": lambda w, c: F.without_memory(w),
            "conventional": lambda w, c: np.array(L.conventional(w)[0])}
    if not flat:
        arms |= {"unrevised": lambda w, c: F.answer(w, m["unrevised"].old), "unrelated": lambda w, c: F.answer(w, m["unrelated"].old)}
    if rivals:
        t = time.process_time()
        net = F.network(E, steps, seed=seed)
        out["network"] = {"taken_at": net.taken, "cpu_s": round(time.process_time() - t, 1)}
        t, fl = time.process_time(), F.Flat()
        for w in E:
            for i in range(w.B):
                fl.meet(w.Z[i, :F.D, :w.n].copy(), w.y[i, :w.n].copy())
            fl.sleep(2)
        out["lineages"]["flat"] = {"arity and support": [(o[0], s) for o, s in zip(fl.ops, fl.support)], "cpu_s": round(time.process_time() - t, 1)}
        say("flat", out["lineages"]["flat"], "network", out["network"])
        arms |= {"network": lambda w, c: net(w), "flat": lambda w, c: fl.answer(w)}
    for a, f in arms.items():
        out["exam"][a] = look(f)
        say(a, {c: round(float(np.mean(v)), 2) for c, v in out["exam"][a].items()})
    if not flat:
        cells = mixed(W, seed)
        for a, f in {"recursive": lambda w, c: combined(w, m["recursive"]), "conventional": arms["conventional"], "true": arms["true"] if False else lambda w, c: F.answer(w, cells[c]), **({"network": arms["network"]} if rivals else {})}.items():
            out["exam"][a] |= look(f)
            say(a, "new", {c: round(float(np.mean(v)), 2) for c, v in out["exam"][a].items() if c.startswith("new")})
    out["wall_s"] = round(time.time() - t0)
    M.save(f"forming_{'flat_' if flat else ''}{seed}", out)


# ---------------------------------------------------------------- one unsorted pool: nobody says what can be solved when
def mixture(seed, W, count, once=8, noise=8, swapped=16):
    """Tasks of all levels, tasks whose function never comes back (0), tasks without any function (-1), tasks with exchanged answers (-2); in random order. -> [(X, y)], kind of every task
    (for the record only)"""
    T, kind = [], []
    alone = F.unknown(f"x{seed}_", (seed, "once"), once)
    for key, M_, n, share, k in [*[(("stage", seed, g), x, count, 1.0, g + 1) for g, x in enumerate(W)], *[(("once", seed, i), [t], 1, 1.0, 0) for i, t in enumerate(alone)], (("noise", seed), W[0], noise, 0.0, -1)]:
        w = F.world(key, n, 128, M_, share=share)
        T += [(w.Z[i, :F.D, :w.n].copy(), w.y[i, :w.n].copy()) for i in range(n)]
        kind += [k] * n
    w, r = F.world(("swapped", seed), swapped, 128, [t for x in W for t in x]), F.S.rng("forming", "exchange", seed)
    T, kind = T + [(w.Z[i, :F.D, :w.n].copy(), r.permutation(w.y[i, :w.n])) for i in range(swapped)], kind + [-2] * swapped
    o = F.S.rng("forming", "order", seed).permutation(len(T))
    return [T[i] for i in o], np.array(kind)[o]


class Snap:
    """A learner frozen at the end of a day: its operations as they were then and the computations it had, given ``material`` included."""

    def __init__(self, m=None, programs=(), material=()):
        self.programs = [*material, *[q for q in (m.known_programs if m else programs) if q not in material]]
        own = dict(m.fixed) if m else {}
        self.ops = {k: own.get(k, F.V.LEARNED[k]) for k in sorted(set(own) | set().union(set(), *[ops(q) for q in self.programs]))}

    def __enter__(self):
        F.V.LEARNED.update(self.ops)
        return self.programs

    def __exit__(self, *_):
        pass

    def learner(self, name="f"):
        m = F.Forms(name=name)
        m.fixed, m.old = dict(self.ops), [q for q in self.programs if F.U.size(q)[0] < 4]
        return m

    def answer(self, w, _=None):
        """One procedure for every kind of task: any own operation on inputs and stored computations at all places, chosen by leave-one-out error. What was found whole is among them."""
        with self:
            return combined(w, self.learner())

    def parts(self, w, _=None):
        """The stored computations as quantities, but no operation of its own on them: a free surface instead. Is it the operations or only the features?"""
        with self:
            m = self.learner()
            return F.by_surface(w, lambda X, n: m.values(X))

    def digest(self):
        import hashlib
        u = F._probe()
        return hashlib.sha256(repr([str(q) for q in self.programs]).encode() + b"".join(k.encode() + np.round(f(u[0], u[1]), 6).tobytes() for k, f in self.ops.items())).hexdigest()[:16]


def again(T, seed, level, hidden, k, each):
    """The other way to learn NEW functions: live through the whole pool again, with the ``k`` new tasks in it."""
    t, w = time.process_time(), F.world(("further", seed, level), k, 128, hidden)
    m = Snap(F.live(T + [(w.Z[i, :F.D, :w.n].copy(), w.y[i, :w.n].copy()) for i in range(k)], f"again{level}-{seed}_"))
    g = m.answer(F.world(("further exam", seed, level), each, 48, hidden))
    return {"found": F.found(m.programs, hidden), "gain": np.round(g, 4).tolist(), "cpu_s": round(time.process_time() - t, 1)}


def further(snap, seed, level, hidden, k, each, tag):
    """What a frozen learner makes of ``k`` new tasks with NEW functions: one stage of learning (``forms.learn``), then the exam. -> how well every function was found, loss, CPU seconds"""
    t = time.process_time()
    with snap as P:
        m = snap.learner(f"further-{tag}-{seed}_")
        F.learn(m, F.world(("further", seed, level), k, 128, hidden))
        new = m.advance()
        after = Snap(programs=[*P, *new])
        after.ops |= dict(snap.ops)                                                          # operations without a computation of their own stay known
    g = after.answer(F.world(("further exam", seed, level), each, 48, hidden))
    return {"found": F.found(new, hidden), "gain": np.round(g, 4).tolist(), "cpu_s": round(time.process_time() - t, 1)}


def pool(seed=0, levels=3, count=36, each=24, steps=4000, k=(8, 16), flat=False):
    """``flat``: a world in which the inner functions of the later levels occur nowhere else (negative control); only the learner that builds and the one that does not."""
    t0, W = time.time(), F.ladder(seed, levels, flat=flat)
    T, kind = mixture(seed, W, count)
    out = {"seed": seed, "flat": flat, "count": count, "tasks": len(T), "lives": {}, "exam": {}, "further": {}, "memories": {}}
    say = lambda *a: print("pool", seed, *a, round(time.time() - t0), "s", flush=True)
    other = [t for x in F.ladder((seed, "other"), 2) for t in x]                             # as many true computations as two days bring, from another world
    lives = {"build": {}, "keep": dict(build=False)} | ({} if flat else {"fresh": dict(retune="fresh"), "foreign": dict(build=False, material=other[:4])})
    end, snaps = {}, []
    for a, kw in lives.items():
        t, days = time.process_time(), []

        def watch(m):
            days.append({**{x: m.log[-1][x] for x in ("open", "new", "explained")}, "found": [F.found(m.known_programs, x) for x in W], "programs": len(m.known_programs),
                         "explained_by_kind": {str(i): int((m.gain[kind == i] > 1).sum()) for i in sorted(set(kind.tolist()))}, "cpu_s": round(time.process_time() - t, 1), "cost": m.log[-1]["cost"]})
            if a == "build":
                snaps.append(Snap(m))
            say(a, "day", len(days) - 1, {x: days[-1][x] for x in ("open", "new", "programs", "explained_by_kind")})
        m = F.live(T, f"pool-{'flat-' if flat else ''}{a}{seed}_", watch=watch, **kw)
        out["lives"][a], end[a] = days, Snap(m, material=kw.get("material", ()))
    own = {f"level {g + 1}": x for g, x in enumerate(W)}
    cells = own if flat else {**own, **mixed(W, seed)}
    exam = lambda f, C=cells: {f"{c} {n}": np.round(f(F.world(("exam", seed, c, n), each, n, x), x), 4).tolist() for c, x in C.items() for n in ROWS}

    def recall(w, x):
        with end["build"] as P:
            return F.answer(w, P)
    who = [*[(a, end[a].answer, cells) for a in lives], *[(f"day {d}", q.answer, own) for d, q in enumerate(snaps)], ("true", lambda w, x: F.answer(w, x), cells)]
    out["memories"] = {a: q.digest() for a, q in [*end.items(), *[(f"day {d}", q) for d, q in enumerate(snaps)]]}
    if not flat:
        X, Y_ = [np.stack(z) for z in zip(*T)]

        class All:                                                                           # the pool as the network reads it: the same rows and labels, nothing else
            Z, y, n = np.concatenate([X, X[:, :1]], 1), Y_, 128
        t = time.process_time()
        net = F.network([All], steps, seed=seed)
        out["network"], t, fl = {"taken_at": net.taken, "cpu_s": round(time.process_time() - t, 1)}, time.process_time(), F.Flat()
        passes = []
        fl.live(T, watch=lambda f, day, n, g: passes.append({"open": n, "operations": len(f.ops), "explained_by_kind": {str(i): int((g[kind == i] > 1).sum()) for i in sorted(set(kind.tolist()))}}))
        out["flat rival"] = {"days": passes, "arity, width, support": [(o[0], o[1], z) for o, z in zip(fl.ops, fl.support)], "cpu_s": round(time.process_time() - t, 1)}
        say("flat", out["flat rival"], "network", out["network"])
        who += [("recall", recall, cells), ("surface", lambda w, x: F.without_memory(w), cells), ("conventional", lambda w, x: np.array(L.conventional(w)[0]), cells), ("network", lambda w, x: net(w), cells),
                ("flat", lambda w, x: fl.answer(w), cells), ("parts", end["build"].parts, cells)]
    for a, f, C in who:
        out["exam"][a] = exam(f, C)
        say("exam", a, {c: round(float(np.mean(v)), 2) for c, v in out["exam"][a].items()})
    if not flat:
        old = [(t[0], 0, 1) for x in W for t in x]
        frozen = {"nothing": Snap(), "day 0": snaps[0], "day 1": snaps[min(1, len(snaps) - 1)], "last": snaps[-1], "foreign": Snap(programs=other)}
        for g in range(1, levels + 1):                                                       # new functions, of inputs or of a computation of the level below, unlike all functions of the pool
            new = F.unknown(f"n{seed}_{g}_", (seed, "further", g), 4, avoid=old)
            hidden = new if g == 1 else [(q[0], W[g - 2][i], g) for i, q in enumerate(new)]
            for n in k:
                for a, q in frozen.items():
                    if a == "foreign" and g < levels:
                        continue
                    z = out["further"][f"{a}, level {g}, {n} tasks"] = further(q, seed, g, hidden, n, each, f"{a}-{g}-{n}")
                    say("further", a, "level", g, n, "tasks", z["found"], round(float(np.mean(z["gain"])), 2), z["cpu_s"])
        z = out["further"][f"again, level {levels}, {max(k)} tasks"] = again(T, seed, levels, hidden, max(k), each)
        say("further again", z["found"], round(float(np.mean(z["gain"])), 2), z["cpu_s"])
    out["memory"] = {a: {"programs": [str(q) for q in s.programs], "operations": {k: np.round(f.W, 6).tolist() for k, f in s.ops.items() if isinstance(f, F.Grid)}}      # for recounting by somebody else
                     for a, s in [*end.items(), *[(f"day {d}", q) for d, q in enumerate(snaps)]]}
    out["cpu_s"], out["wall_s"] = round(time.process_time(), 1), round(time.time() - t0)
    M.save(f"forming_pool_{'flat_' if flat else ''}{seed}", out)


def replay(seed, flat=False):
    """Do the recorded losses belong to these memories (R000016/F48)? Every stored memory, and nothing else of the record, takes the examination again. Prints no scores."""
    import ast
    import json
    import os
    name = f"forming_pool_{'flat_' if flat else ''}{seed}"
    x, W = json.load(open(os.path.join(M.RUNS, f"{name}.json"))), F.ladder(seed, 3, flat=flat)
    cells = {f"level {g + 1}": w for g, w in enumerate(W)}
    cells |= {} if flat else mixed(W, seed)
    F.ladder((seed, "other"), 2)                                                             # the foreign operations are made again from their keys
    out = {"seed": seed, "flat": flat, "record": E.digest_of(M.RUNS, name), "arms": {}}
    for a, m in x["memory"].items():
        F.V.LEARNED.update({k: F.Grid(np.array(w)) for k, w in m["operations"].items()})
        q, off = Snap(programs=[ast.literal_eval(t) for t in m["programs"]]), []
        q.ops |= {k: F.V.LEARNED[k] for k in m["operations"]}
        for c, v in x["exam"][a].items():
            c, n = c.rsplit(" ", 1)
            off.append(np.abs(q.answer(F.world(("exam", seed, c, int(n)), len(v), int(n), cells[c])) - v))
        off = np.concatenate(off)
        out["arms"][a] = {"problems": len(off), "same": round(float((off < 0.01).mean()), 4), "largest": round(float(off.max()), 3)}
    out["agree"] = all(v["same"] > 0.98 for v in out["arms"].values())
    print("replay", name, out["arms"], flush=True)
    M.save(f"replay_{name}", out)


def adequacy(seed=0, levels=3, each=24):
    """Is the network rival trained well enough? The same network with four times the steps and with ten times the tasks; a rival that cannot learn even then would prove nothing."""
    W, out = F.ladder(seed, levels), {"seed": seed, "cells": {}}
    for name, only, count, steps in (("level 1 only, 48 tasks", 1, 48, 6000), ("level 1 only, 2000 tasks", 1, 2000, 6000), ("all levels, 48 tasks each", levels, 48, 6000), ("all levels, 700 tasks each", levels, 700, 6000)):
        t = time.process_time()
        net = F.network([F.world(("stage" if count == 48 else "many", seed, g), count, 128, x) for g, x in enumerate(W[:only])], steps, seed=seed)
        r = {f"level {g + 1} {n}": round(float(np.mean(net(F.world(("exam", seed, f"level {g + 1}", n), each, n, x)))), 3) for g, x in enumerate(W[:only]) for n in ROWS}
        out["cells"][name] = {"gain": r, "taken_at": net.taken, "steps": steps, "cpu_s": round(time.process_time() - t, 1)}
        print("network adequacy", seed, name, out["cells"][name], flush=True)
    M.save(f"forming_adequacy_{seed}", out)
