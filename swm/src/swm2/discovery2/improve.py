"""E8/E9: an improver of learning programs whose own way of doing research consists of programs that it can rewrite.

System S = (learner programs, improver I, archive). An improver is six programs (``ROLES``) and a proposal table (``induce.Proposer`` counts):
  pick     which slot of the learner to work on            move   how to make the next candidate
  grant    which candidate deserves the next measurement   accept when a candidate replaces the learner
  credit   how much a result changes the proposal table
  screen   which of several candidates is measured at all, from what a model of earlier results expects of it (``Taste``). Without experience about such a slot nothing is screened: ``I0`` measures the first candidate
``improve`` spends a budget of evaluations (every measurement of any candidate is charged, including failed ones and those of the parent) and returns new learner programs.
``next_improver`` lets an improver work on an improver: the target is then the six programs, their score is what the edited improver achieves on practice targets. Nested evaluations are charged too.
Every random number is derived from (target, purpose, replicate), never from a counter or from who is asking.
"""
from __future__ import annotations

import copy
import functools
import pickle

import numpy as np

from . import graph as G
from . import targets as T
from .induce import ALL, Proposer
from .rec import art, rng, stable_seed

S, K = lambda i: ("s", i), lambda v: ("k", float(v))
ROLES = {
    "pick": (5, "mean_gain tries successes size left"), "move": (4, "tries successes best left"), "grant": (4, "mean se n left"), "accept": (4, "mean se n growth"), "credit": (3, "gain se size"), "screen": (4, "expected doubt size left")}
I0 = {
    "pick": ("sub", S(0), ("mul", K(0.05), S(1))),                                            # look where it paid, and where little was tried
    "move": ("mul", K(0.5), S(1)),
    "grant": ("add", S(0), S(1)),                                                            # optimism: mean + one standard error
    "accept": ("sub", ("sub", S(0), S(1)), ("mul", K(0.002), S(3))),                          # better by more than one standard error, a little against growth
    "credit": ("relu", S(0)),
    "screen": S(0),
}
POOL = 60
MOVES = ("fresh", "edit", "join", "number", "borrow", "simpler")
PLAIN = tuple(o for o in ALL if o not in G.MEMORY)
MIN_N = 2                                                                                   # trusted floor: no replacement on fewer than two paired measurements (16 worlds)


def call(p, *x):
    with np.errstate(all="ignore"):
        v = np.asarray(G.series(p, [np.asarray(q, float) for q in x], 1.0), float)
    return float(np.nan_to_num(np.broadcast_to(v, np.shape(x[0]) if np.shape(x[0]) else ()), nan=-1e6, posinf=1e6, neginf=-1e6))


def same_behaviour(p, q, n, memory):
    """Do two programs compute the same on probes? (then an edit is no edit)"""
    r = np.random.default_rng(5)
    x = [r.normal(0, 1.2, (3, 40)) * (1.0 if i % 2 == 0 else 3.0) for i in range(n)]
    f = lambda z: np.nan_to_num(np.broadcast_to(np.asarray(G.series(z, x, 0.25), float), (3, 40)), nan=9e9, posinf=9e9, neginf=-9e9)
    with np.errstate(all="ignore"):
        a, b = f(p), f(q)
    return bool(np.allclose(a, b, rtol=1e-6, atol=1e-9))


@functools.lru_cache(maxsize=60000)
def act(p, n):
    """What a program does, as a point in a space: its values on fixed probes."""
    r = np.random.default_rng(5)
    x = [r.normal(0, 1.2, (3, 40)) * (1.0 if i % 2 == 0 else 3.0) for i in range(n)]
    with np.errstate(all="ignore"):
        v = np.nan_to_num(np.broadcast_to(np.asarray(G.series(p, x, 0.25), float), (3, 40)), nan=0.0, posinf=1e6, neginf=-1e6).ravel()
    return np.arcsinh(2 * v)


def tokens(slot):
    """A slot as the improver sees it: how many inputs it has and what they are called."""
    return frozenset(enumerate(slot[1].split()))


class Taste:
    """What a change of a program is worth, learned from every change measured so far (Gaussian process over what programs do, ``act``).

    A program p in a slot of a learner has a worth V = general(slot by names, p) + here(this learner, slot, p); a measured gain is V(new) - V(old) + noise. The general part is what carries over to learners never seen.
    Row: (learner, tokens of the slot, number of inputs, old program, new program, mean gain, standard error)."""
    HYPER = {"l": 0.3, "general": 0.0, "here": 0.5, "extra": 0.05}                              # without past experience: only what is measured on this learner

    def __init__(self, rows=(), hyper=None, most=1000):
        self.rows, self.h, self.most, self.memo = list(rows), dict(hyper or self.HYPER), most, {}

    @staticmethod
    def like(a, b):
        return len(a & b) / max(len(a | b), 1)

    def cov(self, X, Y, h=None):
        """Covariance of the gains of two lists of rows."""
        h = h or self.h
        n = sorted({x[1:3] for x in X} | {y[1:3] for y in Y}, key=str)
        at = {t: i for i, t in enumerate(n)}
        L = np.array([[self.like(a[0], b[0]) if a[1] == b[1] else 0.0 for b in n] for a in n])
        g = h["general"] ** 2 * L[np.ix_([at[x[1:3]] for x in X], [at[y[1:3]] for y in Y])] + h["here"] ** 2 * np.array([[x[0] == y[0] and x[1] == y[1] for y in Y] for x in X], float)
        E = lambda R, k: np.stack([act(r[k], r[2]) for r in R])
        xo, xn, yo, yn = E(X, 3), E(X, 4), E(Y, 3), E(Y, 4)

        def k(u, v):
            d = np.maximum((u ** 2).mean(1)[:, None] + (v ** 2).mean(1)[None] - 2 * u @ v.T / u.shape[1], 0)
            return np.exp(-0.5 * d / h["l"])
        return g * (k(xn, yn) - k(xn, yo) - k(xo, yn) + k(xo, yo))

    def noise(self, X, h=None):
        return np.array([x[6] ** 2 for x in X]) + (h or self.h)["extra"] ** 2

    def fit(self, most=400, seed=0):
        """Chooses its few numbers by the likelihood of the experience."""
        R = self.rows
        if len(R) > most:
            keep = set(np.random.default_rng(seed).permutation(sorted({r[0] for r in R})).tolist())
            order = [r for q in keep for r in R if r[0] == q]
            R = order[:most]
        y, best = np.array([r[5] for r in R]), None
        for l in (0.05, 0.2, 0.8, 3.0):
            for ge in (0.0, 0.3, 0.8):
                for he in (0.1, 0.3, 0.8):
                    for ex in (0.03, 0.1, 0.3):
                        h = {"l": l, "general": ge, "here": he, "extra": ex}
                        Lc = np.linalg.cholesky(self.cov(R, R, h) + np.diag(self.noise(R, h)) + 1e-6 * np.eye(len(R)))
                        z = np.linalg.solve(Lc, y)
                        ml = float(-0.5 * z @ z - np.log(np.diag(Lc)).sum())
                        if best is None or ml > best[0]:
                            best = ml, h
        self.h = best[1]
        return best

    def past(self, slot, n):
        """The part of the experience that says something about this slot, with the inverse of its factor; a random part if there is too much."""
        if (slot, n) not in self.memo:
            R = [r for r in self.rows if r[2] == n and self.like(r[1], slot) > 0.2] if self.h["general"] > 0 else []
            if len(R) > self.most:
                R = [R[i] for i in np.sort(np.random.default_rng(len(R)).choice(len(R), self.most, replace=False))]
            self.memo[slot, n] = (R, np.linalg.inv(np.linalg.cholesky(self.cov(R, R) + np.diag(self.noise(R)) + 1e-6 * np.eye(len(R))))) if R else (R, None)
        return self.memo[slot, n]

    def __call__(self, pool, here):
        """Expected gain and doubt of every row of the pool (one slot; mean and error are ignored); ``here``: rows measured on this learner."""
        R, L = self.past(*pool[0][1:3])
        here = [h for h in here if h[1:3] == pool[0][1:3]]
        A = R + here
        prior = np.diag(self.cov(pool, pool))
        if not A:
            return np.zeros(len(pool)), np.sqrt(np.maximum(prior, 1e-9))
        y, C = np.array([r[5] for r in A]), self.cov(A, pool)
        if here:                                                                             # the factor of the past stays, the new rows are added below it
            H = self.cov(here, here) + np.diag(self.noise(here)) + 1e-6 * np.eye(len(here))
            if R:
                B = L @ self.cov(R, here)
                S_ = np.linalg.cholesky(H - B.T @ B)
                f = lambda v: (lambda a: np.concatenate([a, np.linalg.solve(S_, v[len(R):] - B.T @ a)]))(L @ v[: len(R)])
            else:
                S_ = np.linalg.cholesky(H)
                f = lambda v: np.linalg.solve(S_, v)
        else:
            f = lambda v: L @ v
        w, z = f(C), f(y)
        return w.T @ z, np.sqrt(np.maximum(prior - (w ** 2).sum(0), 1e-9))


TASTES = {}


class Improver:
    def __init__(self, roles=None, table=None, learned=True):
        self.roles = {**I0, **(roles or {})}
        for k, p in self.roles.items():
            G.check(p, ROLES[k][0], memory=False)
        self.table = {k: v if k == "taste" else copy.deepcopy(v) for k, v in table.items()} if table else {"count": {}, "moves": {m: [0.0, 0.0, 0.0] for m in MOVES}}         # what practice taught: ordinary learning with a fixed structure
        self.learned = learned

    def taste(self):
        """The learned expectation of what changes are worth; empty before any practice. Its rows are a tuple that is never changed, so its factorisation can be kept."""
        t = self.table.get("taste")
        if not t:
            return Taste()
        k = (id(t["rows"]), len(t["rows"]), str(t["hyper"]))
        if k not in TASTES:
            TASTES.clear()
            TASTES[k] = Taste(t["rows"], t["hyper"])
        return TASTES[k]

    def proposer(self, memory):
        z = Proposer(True, ALL if memory else PLAIN)
        z.count = dict(self.table["count"])
        return z


def spec_of(target):
    return {s: (v[0], v[2]) for s, v in target.slots.items()}


class Bench:
    """Measurements of candidates, all charged. Evaluation b of a target is the same for everyone."""

    def __init__(self, target, budget, name, replicate=0, shuffled=False):
        self.t, self.left, self.budget, self.name, self.rep, self.shuffled = target, float(budget), float(budget), name, replicate, shuffled
        self.memo, self.log = {}, []

    def measure(self, P, n):
        key = (tuple(sorted(P.items())), n)
        if key not in self.memo:
            if self.left < 1:
                return None
            self.left -= 1
            self.memo[key] = np.asarray(self.t.score(P, stable_seed(self.name, self.rep, "practice", n) % 100000), float)
        x = self.memo[key]
        return x

    def gain(self, P, Q, n):
        """Paired differences of candidate Q against P on measurement n."""
        a, b = self.measure(P, n), self.measure(Q, n)
        if a is None or b is None:
            return None
        d = b - a
        if self.shuffled:                                                                    # control: results without meaning
            d = d * rng("shuffle", self.name, self.rep, len(self.memo), n).choice([-1.0, 1.0], len(d))
        return d


def improve(target, imp, budget, name, replicate=0, archive=None, start=None, shuffled=False, trace=False, style=None):
    """Returns {"programs", "log", "kept", "spent", ...}. ``archive``: programs that helped elsewhere, [(inputs, program, gain)].
    ``style`` (baselines): "uniform" new random programs only, nothing learned; "evolve" random changes of the current program, nothing learned; "menu" a fixed list of finished edits."""
    B = Bench(target, budget, name, replicate, shuffled)
    r = rng("improve", name, replicate)
    P = {k: G.canon(v) for k, v in (start or target.start).items()}
    slots = {s: {"g": [], "win": 0} for s in P}
    moves = {m: list(v) for m, v in imp.table["moves"].items()}
    props = {s: imp.proposer(target.slots[s][2]) for s in P}
    pend, seen, kept, log, archive = [], {}, [], [], list(archive or [])
    credit = []
    idle = 0
    screen = G.numbers(imp.roles["screen"]) if imp.roles["screen"][0] == "k" else None      # a constant: nothing to screen by
    taste, known = imp.taste(), []                                                             # known: (slot, program then, candidate record)

    def stats(c):
        d = np.concatenate(c["d"])
        m = np.array([x.mean() for x in c["d"]])
        return float(d.mean()), float(max(d.std(ddof=1) / np.sqrt(len(d)), (m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 2 else 0.0)) + 1e-6, len(c["d"])

    def learn(c, final):
        m, se, n = stats(c)
        v = float(np.clip(call(imp.roles["credit"], m, se, float(G.size(c["p"]))), -5, 5))
        credit.append((c["slot"], c["p"], c["move"], v, m))
        if imp.learned and v > 0 and not style:
            props[c["slot"]].credit(c["p"], v)
        slots[c["slot"]]["g"].append(m)
        q = moves[c["move"]]
        q[0] += 1
        q[1] += final
        q[2] = max(q[2], m)

    def rows():
        return [(target.name, tokens(target.slots[s]), target.slots[s][0], a, c["p"], *stats(c)[:2]) for s, a, c in known if c["d"]]

    def shortlist(s, mv, left):
        """Several candidates of the same kind of change; the improver's own program says which one is worth a measurement. Without experience about such a slot: the first."""
        if not taste.past(tokens(target.slots[s]), target.slots[s][0])[0]:
            return propose(props[s], mv, P[s], [a[1] for a in archive if a[0] <= target.slots[s][0]] + [c["p"] for c in pend if c["slot"] == s], target.slots[s], r)
        old = [a[1] for a in archive if a[0] <= target.slots[s][0]] + [c["p"] for c in pend if c["slot"] == s]
        pool = []
        for _ in range(POOL):
            q = propose(props[s], mv, P[s], old, target.slots[s], r)
            if q is not None and q != P[s] and (s, q) not in seen and q not in pool:
                pool.append(q)
        if len(pool) < 2:
            return pool[0] if pool else None
        m, d = taste([(target.name, tokens(target.slots[s]), target.slots[s][0], P[s], q, 0.0, 0.0) for q in pool], rows())
        w = [call(imp.roles["screen"], float(a), float(b), float(G.size(q)), left) for q, a, b in zip(pool, m, d)]
        return pool[int(np.argmax(w))]

    while B.left >= 2 and idle < 200:
        left = B.left / B.budget
        # 1. another measurement for a pending candidate, or a new one?
        pr = [call(imp.roles["grant"], *stats(c), left) for c in pend]
        g = [x for s in slots.values() for x in s["g"][-6:]]
        new = call(imp.roles["grant"], float(np.mean(g)) if g else 0.0, float(np.std(g)) + 0.05 if g else 0.3, 0.0, left)
        if not pend or new >= max(pr):
            names = list(P)
            w = np.array([call(imp.roles["pick"], float(np.max(slots[s]["g"])) if slots[s]["g"] else 0.2, float(len(slots[s]["g"])), float(slots[s]["win"]), float(G.size(P[s])), left) for s in names])
            s = names[int(np.argmax(w + 0.2 * r.gumbel(size=len(w))))]
            w = np.array([call(imp.roles["move"], *moves[m], left) for m in MOVES])
            mv = MOVES[int(np.argmax(np.clip(w, -50, 50) + r.gumbel(size=len(w))))]
            if style:
                s = names[int(r.integers(len(names)))]
                mv = "fresh" if style in ("uniform", "menu") else ("edit", "join", "number")[int(r.integers(3))]
            q = menu_item(target.slots[s][0], r) if style == "menu" else shortlist(s, mv, left) if screen is None and not style else propose(props[s], mv, P[s], [a[1] for a in archive if a[0] <= target.slots[s][0]] + [c["p"] for c in pend if c["slot"] == s], target.slots[s], r)
            if q is None or q == P[s] or (s, q) in seen or same_behaviour(q, P[s], target.slots[s][0], target.slots[s][2]):          # no edit, or known already: costs nothing, counts nothing
                idle += 1
                continue
            seen[s, q] = 1
            c = {"slot": s, "p": q, "move": mv, "d": []}
            known.append((s, P[s], c))
        else:
            c = pend.pop(int(np.argmax(pr)))
        idle = 0
        n = len(c["d"])
        d = B.gain(P, {**P, c["slot"]: c["p"]}, n)
        if d is None:
            break
        c["d"].append(d)
        m, se, n = stats(c)
        if target.same_means_same and not d.any():                                           # it did everything as before: no other improver, no further measurement
            learn(c, 0)
            continue
        ok = n >= MIN_N and call(imp.roles["accept"], m, se, float(n), float(G.size(c["p"]) - G.size(P[c["slot"]]))) > 0
        if trace:
            log.append({"slot": c["slot"], "program": G.show(c["p"]), "move": c["move"], "n": n, "mean": round(m, 4), "se": round(se, 4), "accepted": bool(ok), "left": B.left})
        if ok:
            learn(c, 1)
            slots[c["slot"]]["win"] += 1
            kept.append({"slot": c["slot"], "program": c["p"], "gain": m, "se": se, "n": n, "before": P[c["slot"]], "move": c["move"], "left": B.left})
            P = {**P, c["slot"]: c["p"]}
            pend = [z for z in pend if z["slot"] != c["slot"]]
            for z in pend:                                                                   # the parent has changed: old differences no longer count in full
                z["d"] = z["d"][-1:]
        elif n >= 6 or m + 2 * se < 0:
            learn(c, 0)
        else:
            pend.append(c)
    for c in pend:
        learn(c, 0)
    return {"programs": P, "kept": kept, "spent": B.budget - B.left, "tried": len(seen), "log": log, "credit": credit, "moves": moves, "rows": rows()}


A, B_, C_ = S(0), S(1), S(2)
MENU = [K(0.0), K(0.1), K(1.0), K(3.0), A, ("neg", A), ("mul", K(0.5), A), ("mul", K(2.0), A), ("tanh", A), ("sq", A), ("exp", ("neg", A)), ("inv", ("add", K(1.0), ("abs", A))),
        B_, ("neg", B_), ("mul", A, B_), ("sub", A, B_), ("add", A, B_), ("tanh", B_), ("sq", B_), ("exp", ("neg", B_)), ("neg", ("div", A, ("add", ("abs", B_), K(0.1)))), ("neg", ("sign", A)), ("neg", ("add", A, B_)), ("div", A, ("add", C_, K(0.01)))]


def menu_item(n, r):
    """The first cycle's way: 24 finished edits, written by hand."""
    ok = [G.canon(q) for q in MENU if G.ok(G.canon(q), n, memory=False)]
    return ok[int(r.integers(len(ok)))]


def propose(prop, mv, p, known, slot, r):
    n, _, memory = slot
    for _ in range(12):
        if mv == "fresh":
            q = prop.fresh(r, slots=n, room=3)
        elif mv == "edit":
            q = prop.edit(r, p, n)
        elif mv == "join":
            q = (("mul", "add", "sub", "div", "max", "min")[int(r.integers(6))], p, prop.fresh(r, room=2, slots=n))
        elif mv == "number":
            v = G.numbers(p)
            if not v:
                q = ("mul", K(float(np.exp(r.normal(0, 0.8)))), p)
            else:
                i = int(r.integers(len(v)))
                v[i] = v[i] * float(np.exp(r.normal(0, 0.7))) if abs(v[i]) > 1e-9 else float(r.normal(0, 0.3))
                q = G.with_numbers(p, v)
        elif mv == "borrow":
            if not known:
                return None
            q = known[int(r.integers(len(known)))]
            if r.random() < 0.5:
                q = prop.edit(r, q, n)
        else:                                                                               # simpler: a part instead of the whole
            sub = [z for _, z in G.paths(p) if G.rtype(z) == "R" and z != p]
            if not sub:
                return None
            q = sub[int(r.integers(len(sub)))]
        q = G.canon(q)
        if G.ok(q, n, memory=memory):
            return q
    return None


# ---- improvers of improvers ---------------------------------------------------------------------------------------------------------------------------------------------------
class Research(T.Target):
    """An improver as a target: its six programs are the slots; its score on a measurement is what it makes of practice learners with a small budget, on worlds the search did not see."""
    name = "research"
    same_means_same = True
    slots = {k: (v[0], v[1], False) for k, v in ROLES.items()}
    start = I0

    def __init__(self, inner=40, table=None, targets=(("fast", 3), ("tracer", 3), ("training", 1)), start=None, archive=None):
        self.inner, self.table, self.targets, self.archive = inner, table, targets, archive
        if start:
            self.start = start
        self.spent = 0.0

    def score(self, P, b, purpose="search"):
        out = []
        T_ = self.targets
        if isinstance(T_, str):                                                              # new problems for every measurement, each with something to win (``repair``): "damaged" ten, "damaged3" three
            k = stable_seed("problems", purpose, b) % 100000
            T_ = [(f"damaged.{t}.{1000 + 10 * k + i}", 1) for t, n in (("fast", 4), ("ridge", 3), ("tracer", 3)) for i in range(1 if T_ == "damaged3" else n)]
        for t, reps in T_:
            for q in range(reps):
                name = ("research", purpose, b, t, q)
                z = improve(T.target(t), Improver(P, self.table), self.inner, name, archive=self.archive)
                self.spent += z["spent"] + 6
                out.append(worth(t, z["programs"], name, 3, "practice end"))
        return np.array(out)


def worth(t, P, name, n, purpose):
    """Independent measurement of a finished learner against its start; ``final`` worlds only when purpose is "final"."""
    tg = T.target(t)
    kind = "final" if purpose == "final" else "search"
    d = [tg.score(P, stable_seed(purpose, name, k) % 100000 + 100000, kind) - tg.score(tg.start, stable_seed(purpose, name, k) % 100000 + 100000, kind) for k in range(n)]
    return float(np.mean(np.concatenate(d)))


def practise(imp, lives, budget, tag, targets=T.PRACTICE, archive=None):
    """Ordinary learning of an improver with fixed structure: it works on practice learners and keeps its proposal table (and an archive of programs that helped)."""
    imp, arch = Improver(imp.roles, imp.table), list(archive or [])
    for l in range(lives):
        for t in targets:
            z = improve(T.target(t), imp, budget, ("practise", tag, l, t), archive=arch)
            pr = Proposer(True)
            pr.count = imp.table["count"]
            for s, p, mv, v, m in z["credit"]:
                if v > 0:
                    pr.credit(p, min(v, 1.0))
            imp.table["count"] = pr.count
            for m in MOVES:
                imp.table["moves"][m] = [0.7 * a + 0.3 * b for a, b in zip(imp.table["moves"][m], z["moves"][m])]
            arch += [(T.target(t).slots[k["slot"]][0], k["program"], k["gain"]) for k in z["kept"] if k["gain"] > 0]
    return imp, arch[-40:]


def next_improver(imp, budget, inner, name, archive=None, practice=None, test=0):
    """I_g works on I_g: returns the edited improver, what was kept and all inner evaluations spent.
    test: so many new problems decide, outside the reach of the edited programs, whether the edited improver takes over (its gain over its parent larger than the standard error); otherwise the parent's programs stay."""
    tg = Research(inner, imp.table, start=imp.roles, archive=archive, **({"targets": practice} if practice else {}))
    z = improve(tg, imp, budget, name, start=imp.roles, trace=True)
    new, info = z["programs"], {"kept": [dict(k, program=G.show(k["program"]), before=G.show(k["before"])) for k in z["kept"]], "log": z["log"], "outer": z["spent"], "inner": tg.spent, "roles": {k: G.show(v) for k, v in z["programs"].items()}}
    if test:
        gain = 0.0
        if z["kept"]:
            from . import repair
            r = repair.exam({"old": (imp.roles, imp.table, archive), "new": (new, imp.table, archive)}, repair.BASES[:3], test // 3, inner, 700000 + stable_seed("independent", name) % 100000, tag=("independent", name), purpose="practice end")["rows"]
            d = np.array([x["arms"]["new"]["gain"] - x["arms"]["old"]["gain"] for x in r])
            gain, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
            info.update({"independent test": {"gain": gain, "se": se, "problems": len(d), "taken": gain > se}})
            if gain <= se:
                new = imp.roles
        info["test evaluations"] = 2 * test * inner if z["kept"] else 0
        t = imp.table.get("taste")
        if t:                                                                                # what was measured about its own programs is experience like any other
            imp.table["taste"] = {"rows": tuple(t["rows"]) + tuple(z["rows"]), "hyper": t["hyper"]}
    return Improver(new, imp.table), info


# ---- jobs ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def save(tag, imp, archive, info=None):
    pickle.dump({"roles": imp.roles, "table": imp.table, "archive": archive, "info": info}, open(art(f"I_{tag}.pkl"), "wb"), 4)


def load(tag):
    """"I0" = the hand-written beginning."""
    if tag == "I0":
        return Improver(), []
    st = pickle.load(open(art(f"I_{tag}.pkl"), "rb"))
    return Improver(st["roles"], st["table"]), st["archive"]


def generation(tag, parent, seed=0, outer=40, inner=40, lives=2, budget=100, practice=None, without=None, test=0, **how):
    """One step of the loop: ordinary practice (table and archive), then work on its own six programs. outer=0: practice only (a trained improver whose structure stays fixed).
    practice="damaged": ``lives`` damaged learners instead of the four healthy ones, and what changes are worth is learned as well (``repair``). without: this program of the beginning is replaced by a constant."""
    imp, arch = load(parent)
    if without:                                                                              # a start whose programs ignore something they are given
        imp.roles[without] = K(0.0)
    if practice == "damaged":
        from . import repair
        imp, info = repair.practise(imp, lives, inner, (tag, seed), **how)
        info["practice evaluations"] = info.pop("evaluations")
    else:
        imp, arch = practise(imp, lives, budget, (tag, seed), archive=arch)
        info = {"practice evaluations": lives * budget * len(T.PRACTICE)}
    if outer:
        imp, more = next_improver(imp, outer, inner, ("next", tag, seed), arch, practice and practice + "3", test)
        info.update(more)
    info["roles"] = {k: G.show(v) for k, v in imp.roles.items()}
    save(tag, imp, arch, info)
    return dict(info, archive=[(n, G.show(p), round(g, 3)) for n, p, g in arch], moves=imp.table["moves"], parent=parent)


def trial(target, improver="I0", budget=60, reps=(0, 1), archive="native", style=None, shuffled=False, roles=None, table=None, n=8, name="trial"):
    """An improver works on a target; what it made is measured on worlds no search saw. archive: native | empty | the tag of another improver. roles/table: tag of an improver whose part is put in instead."""
    imp, arch = load(improver)
    if archive != "native":
        arch = [] if archive == "empty" else load(archive)[1]
    if roles:
        imp.roles = load(roles)[0].roles
    if table:
        imp.table = load(table)[0].table
    out, t = [], T.target(target)
    for q in reps:
        z = improve(t, imp, budget, (name, target, q), archive=arch, style=style, shuffled=shuffled)
        out.append({"rep": q, "gain": worth(target, z["programs"], (name, target, q), n, "final"), "spent": z["spent"], "tried": z["tried"], "kept": [{"slot": k["slot"], "program": G.show(k["program"]), "before": G.show(k["before"]), "gain": round(k["gain"], 3), "n": k["n"], "left": k["left"]} for k in z["kept"]],
                    "programs": {k: G.show(v) for k, v in z["programs"].items()}, "raw": z["programs"]})
    return {"target": target, "improver": improver, "rows": out, "budget": budget}


def identity(target="fast", budget=30):
    """Edits that change nothing must neither be accepted nor counted, and results must not depend on the order in which things are asked."""
    t = T.target(target)
    P = {k: G.canon(v) for k, v in t.start.items()}
    B1, B2 = Bench(t, 99, ("id", target)), Bench(t, 99, ("id", target))
    s = next(iter(P))
    Q = {**P, s: G.canon(("add", P[s], K(0.0))) if G.ok(G.canon(("add", P[s], K(0.0))), t.slots[s][0]) else P[s]}
    R = {**P, s: ("mul", K(0.7), P[s])}
    a = [B1.gain(P, Q, 0), B1.gain(P, R, 1), B1.gain(P, R, 0)]
    b = [B2.gain(P, R, 0), B2.gain(P, Q, 0), B2.gain(P, R, 1)]
    z1 = improve(t, Improver(), budget, ("twice", target))
    z2 = improve(t, Improver(), budget, ("twice", target))
    return {"identity gain": float(np.abs(a[0]).max()), "order": float(max(np.abs(a[0] - b[1]).max(), np.abs(a[1] - b[2]).max(), np.abs(a[2] - b[0]).max())), "same behaviour found": same_behaviour(Q[s], P[s], t.slots[s][0], t.slots[s][2]),
            "repeatable": z1["programs"] == z2["programs"] and z1["spent"] == z2["spent"]}
