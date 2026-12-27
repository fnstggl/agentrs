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

from swm2.investigation import forms as F
from swm2.investigation import ladder as L
from swm2.investigation import meta as M

ROWS = (24, 48)


def lineage(kind, seed, E, W, count):
    """-> (Forms, record per stage)"""
    m, rec = F.Forms(name=f"{kind[0]}{kind[3]}{seed}_"), []
    for g, w in enumerate(E):
        t = time.process_time()
        if kind == "ancestor":
            m = F.Forms(name=f"a{seed}_{g}_")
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


def combined(w, m, least=0.1):
    """Learner for new combinations: stored computations and, one inside the other, own operations. Every operation may take any stored computation as its first or second quantity."""
    names = sorted(m.fixed, key=lambda k: int(k.split("_")[-1]))
    out = []
    for i in range(w.B):
        n, X, y = w.n, w.Z[i, :F.D], w.y[i]
        Q, tags = m.values(X[:, :n])
        G = F.ground(X[:, :n], y[:n])
        zero, best = float(((G[1] / np.diag(G[0])) ** 2).mean()), (np.inf, None)
        P = F.pairs(tags, True)
        for k in names:
            e = F.ones(*G, F.U.std(m.fixed[k](Q[P[:, 0]], Q[P[:, 1]]), n), y[:n])
            j = int(e.argmin())
            if e[j] < best[0]:
                best = (float(e[j]), (k, tags[P[j, 0]], tags[P[j, 1]]))
        if best[1] and np.log(zero / best[0]) > least:
            c = F.U.apply(best[1], X, n)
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
        a = F.Forms(name=f"b{seed}_{g}_")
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
def mixture(seed, W, count, once=8, noise=8):
    """Tasks of all levels, tasks whose function hardly ever comes back, tasks without any function; in random order. -> [(X, y)], kind of every task (for the record only)"""
    T, kind = [], []
    for key, M_, n, share, k in [*[(("stage", seed, g), x, count, 1.0, g + 1) for g, x in enumerate(W)], (("once", seed), F.unknown(f"x{seed}_", (seed, "once"), once), once, 1.0, 0), (("noise", seed), W[0], noise, 0.0, -1)]:
        w = F.world(key, n, 128, M_, share=share)
        T += [(w.Z[i, :F.D, :w.n].copy(), w.y[i, :w.n].copy()) for i in range(n)]
        kind += [k] * n
    o = F.S.rng("forming", "order", seed).permutation(len(T))
    return [T[i] for i in o], np.array(kind)[o]


class Snap:
    """A learner frozen at the end of a day: its operations as they were then and the computations it had."""

    def __init__(self, m=None, programs=(), names=()):
        self.ops, self.programs = (dict(m.fixed), list(m.known_programs)) if m else ({k: F.V.LEARNED[k] for k in names}, list(programs))

    def __enter__(self):
        F.V.LEARNED.update(self.ops)
        return self.programs


def further(snap, seed, level, hidden, k, each, tag):
    """What a frozen learner makes of ``k`` new tasks with NEW functions: one stage of learning, then the exam. -> how well every function was found, loss, CPU seconds"""
    t = time.process_time()
    with snap as P:
        m = F.Forms(name=f"{tag}{seed}_")
        m.fixed, m.old = dict(snap.ops), [q for q in P if F.U.size(q)[0] < 4]
        F.learn(m, F.world(("further", seed, level), k, 128, hidden))
        new = m.advance()
        g = F.answer(F.world(("further exam", seed, level), each, 48, hidden), [*new, *P])
    return {"found": F.found(new, hidden), "gain": np.round(g, 4).tolist(), "cpu_s": round(time.process_time() - t, 1)}


def pool(seed=0, levels=3, count=36, each=24, steps=1500, k=(8, 16)):
    t0, W = time.time(), F.ladder(seed, levels)
    T, kind = mixture(seed, W, count)
    out = {"seed": seed, "count": count, "tasks": len(T), "lives": {}, "exam": {}, "further": {}}
    say = lambda *a: print("pool", seed, *a, round(time.time() - t0), "s", flush=True)
    other = [t for x in F.ladder((seed, "other"), 2) for t in x]                             # as many true computations as two days bring, from another world
    r = F.S.rng("forming", "exchange", seed)
    lives = {"build": {}, "keep": dict(build=False), "unrevised": dict(retune=False), "foreign": dict(build=False, material=other), "exchanged": {}}
    end, snaps = {}, []
    for a, kw in lives.items():
        t, days = time.process_time(), []

        def watch(m):
            days.append({**{x: m.log[-1][x] for x in ("open", "new", "explained")}, "found": [F.found(m.known_programs, x) for x in W], "programs": len(m.known_programs),
                         "explained_by_kind": {str(i): int((m.gain[kind == i] > 1).sum()) for i in sorted(set(kind.tolist()))}, "cpu_s": round(time.process_time() - t, 1), "cost": m.log[-1]["cost"]})
            if a == "build":
                snaps.append(Snap(m))
            say(a, "day", len(days) - 1, {x: days[-1][x] for x in ("open", "new", "programs", "explained_by_kind")})
        m = F.live([(X, r.permutation(y)) for X, y in T] if a == "exchanged" else T, f"{a[0]}{a[-2]}{seed}_", watch=watch, **kw)
        out["lives"][a], end[a] = days, Snap(m)
    X, Y_ = [np.stack(z) for z in zip(*T)]

    class All:                                                                               # the pool as the network reads it: the same rows and labels, nothing else
        Z, y, n = np.concatenate([X, X[:, :1]], 1), Y_, 128
    t = time.process_time()
    net = F.network([All], steps, seed=seed)
    out["network"], t, fl = {"taken_at": net.taken, "cpu_s": round(time.process_time() - t, 1)}, time.process_time(), F.Flat()
    for i, (x, y) in enumerate(T):
        fl.meet(x, y)
        if i % 32 == 31:
            fl.sleep(1)
    fl.sleep(3)
    out["flat"] = {"arity and support": [(o[0], s) for o, s in zip(fl.ops, fl.support)], "cpu_s": round(time.process_time() - t, 1)}
    say("flat", out["flat"], "network", out["network"])
    cells = {**{f"level {g + 1}": x for g, x in enumerate(W)}, **mixed(W, seed)}
    exam = lambda f, C=cells: {f"{c} {n}": np.round(f(F.world(("exam", seed, c, n), each, n, x), x), 4).tolist() for c, x in C.items() for n in ROWS}
    own = {c: x for c, x in cells.items() if c.startswith("level")}

    def with_(snap):
        def f(w, x):
            with snap as P:
                return F.answer(w, P)
        return f
    for a, f, C in [*[(a, with_(end[a]), cells) for a in lives], *[(f"day {d}", with_(q), own) for d, q in enumerate(snaps[:-1])], ("true", lambda w, x: F.answer(w, x), cells), ("surface", lambda w, x: F.without_memory(w), cells),
                    ("conventional", lambda w, x: np.array(L.conventional(w)[0]), cells), ("network", lambda w, x: net(w), cells), ("flat", lambda w, x: fl.answer(w), cells)]:
        out["exam"][a] = exam(f, C)
        say("exam", a, {c: round(float(np.mean(v)), 2) for c, v in out["exam"][a].items()})
    who = {"nothing": Snap(), **{f"day {d}": q for d, q in enumerate(snaps[:-1])}, "foreign": Snap(programs=other, names={o for t_ in other for o in ops(t_)})}
    for g in range(1, levels + 1):                                                           # new functions, of inputs or of a computation of the level below
        new = F.unknown(f"n{seed}_{g}_", (seed, "further", g), 4)
        hidden = new if g == 1 else [(q[0], W[g - 2][i], g) for i, q in enumerate(new)]
        for n in k:
            for a, q in who.items():
                z = out["further"][f"{a}, level {g}, {n} tasks"] = further(q, seed, g, hidden, n, each, f"w{a[-1]}{g}{n}")
                say("further", a, "level", g, n, "tasks", z["found"], round(float(np.mean(z["gain"])), 2), z["cpu_s"])
    out["wall_s"] = round(time.time() - t0)
    M.save(f"forming_pool_{seed}", out)
