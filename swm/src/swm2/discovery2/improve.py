"""E8/E9: an improver of learning programs whose own way of doing research consists of programs that it can rewrite.

System S = (learner programs, improver I, archive). An improver is five programs (``ROLES``) and a proposal table (``induce.Proposer`` counts):
  pick     which slot of the learner to work on            move   how to make the next candidate
  grant    which candidate deserves the next measurement   accept when a candidate replaces the learner
  credit   how much a result changes the proposal table
``improve`` spends a budget of evaluations (every measurement of any candidate is charged, including failed ones and those of the parent) and returns new learner programs.
``next_improver`` lets an improver work on an improver: the target is then the five programs, their score is what the edited improver achieves on practice targets. Nested evaluations are charged too.
Every random number is derived from (target, purpose, replicate), never from a counter or from who is asking.
"""
from __future__ import annotations

import copy

import numpy as np

from . import graph as G
from . import targets as T
from .induce import ALL, Proposer
from .rec import rng, stable_seed

S, K = lambda i: ("s", i), lambda v: ("k", float(v))
ROLES = {
    "pick": (5, "mean_gain tries successes size left"), "move": (4, "tries successes best left"), "grant": (4, "mean se n left"), "accept": (4, "mean se n growth"), "credit": (3, "gain se size")}
I0 = {
    "pick": ("sub", S(0), ("mul", K(0.05), S(1))),                                            # look where it paid, and where little was tried
    "move": ("mul", K(0.5), S(1)),
    "grant": ("add", S(0), S(1)),                                                            # optimism: mean + one standard error
    "accept": ("sub", ("sub", S(0), S(1)), ("mul", K(0.002), S(3))),                          # better by more than one standard error, a little against growth
    "credit": ("relu", S(0)),
}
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


class Improver:
    def __init__(self, roles=None, table=None, learned=True):
        self.roles = {**I0, **(roles or {})}
        for k, p in self.roles.items():
            G.check(p, ROLES[k][0], memory=False)
        self.table = copy.deepcopy(table) if table else {"count": {}, "moves": {m: [0.0, 0.0, 0.0] for m in MOVES}}         # what practice taught: ordinary learning with a fixed structure
        self.learned = learned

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


def improve(target, imp, budget, name, replicate=0, archive=None, start=None, shuffled=False, trace=False):
    """Returns {"programs", "log", "kept", "spent", ...}. ``archive``: programs that helped elsewhere, [(inputs, program, gain)]."""
    B = Bench(target, budget, name, replicate, shuffled)
    r = rng("improve", name, replicate)
    P = {k: G.canon(v) for k, v in (start or target.start).items()}
    slots = {s: {"g": [], "win": 0} for s in P}
    moves = {m: list(v) for m, v in imp.table["moves"].items()}
    props = {s: imp.proposer(target.slots[s][2]) for s in P}
    pend, seen, kept, log, archive = [], {}, [], [], list(archive or [])
    credit = []
    idle = 0

    def stats(c):
        d = np.concatenate(c["d"])
        m = np.array([x.mean() for x in c["d"]])
        return float(d.mean()), float(max(d.std(ddof=1) / np.sqrt(len(d)), (m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 2 else 0.0)) + 1e-6, len(c["d"])

    def learn(c, final):
        m, se, n = stats(c)
        v = float(np.clip(call(imp.roles["credit"], m, se, float(G.size(c["p"]))), -5, 5))
        credit.append((c["slot"], c["p"], c["move"], v, m))
        if imp.learned and v > 0:
            props[c["slot"]].credit(c["p"], v)
        slots[c["slot"]]["g"].append(m)
        q = moves[c["move"]]
        q[0] += 1
        q[1] += final
        q[2] = max(q[2], m)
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
            q = propose(props[s], mv, P[s], [a[1] for a in archive if a[0] <= target.slots[s][0]] + [c["p"] for c in pend if c["slot"] == s], target.slots[s], r)
            if q is None or q == P[s] or (s, q) in seen or same_behaviour(q, P[s], target.slots[s][0], target.slots[s][2]):          # no edit, or known already: costs nothing, counts nothing
                idle += 1
                continue
            seen[s, q] = 1
            c = {"slot": s, "p": q, "move": mv, "d": []}
        else:
            c = pend.pop(int(np.argmax(pr)))
        idle = 0
        n = len(c["d"])
        d = B.gain(P, {**P, c["slot"]: c["p"]}, n)
        if d is None:
            break
        c["d"].append(d)
        m, se, n = stats(c)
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
    return {"programs": P, "kept": kept, "spent": B.budget - B.left, "tried": len(seen), "log": log, "credit": credit, "moves": moves}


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
    """An improver as a target: its five programs are the slots; its score on a measurement is what it makes of practice learners with a small budget, on worlds the search did not see."""
    name = "research"
    slots = {k: (v[0], v[1], False) for k, v in ROLES.items()}
    start = I0

    def __init__(self, inner=60, table=None, targets=T.PRACTICE, start=None):
        self.inner, self.table, self.targets = inner, table, targets
        if start:
            self.start = start
        self.spent = 0.0

    def score(self, P, b, purpose="search"):
        out = []
        for i, t in enumerate(self.targets):
            for q in range(2):                                                              # two numbers per practice learner
                name = ("research", purpose, b, t, q)
                z = improve(T.target(t), Improver(P, self.table), self.inner, name)
                self.spent += z["spent"]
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


def next_improver(imp, budget, inner, name, archive=None):
    """I_g works on I_g: returns the edited improver, what was kept and all inner evaluations spent."""
    tg = Research(inner, imp.table, start=imp.roles)
    z = improve(tg, imp, budget, name, archive=archive, start=imp.roles, trace=True)
    return Improver(z["programs"], imp.table), {"kept": [dict(k, program=G.show(k["program"]), before=G.show(k["before"])) for k in z["kept"]], "log": z["log"], "outer": z["spent"], "inner": tg.spent, "roles": {k: G.show(v) for k, v in z["programs"].items()}}
