"""Inventing programs: from an error the library cannot explain to a provisional program, from there (if it keeps helping) into the library.

``Proposer``  where candidate programs come from. Its habits (which operation goes on top of which) are counts that success changes, so the search itself is learned.
``invent``    search on one half of the evidence, judge on the other half, price every candidate looked at.
``Student``   lives through a sequence of worlds: learns each world, invents when something stays unexplained, checks inventions on later runs, consolidates, forgets.
"""
from __future__ import annotations

import copy

import numpy as np

from . import graph as G
from . import labs as L
from .hybrid import learner
from .rec import rng, stable_seed
from .scholar import BASE, Library, feature

S, K = lambda i: ("s", i), lambda v: ("k", float(v))
ALL = tuple(G.OPS) + tuple(G.MEMORY)
NEW = 0.94                                                                                  # more than this share already expressible: nothing new
SCALARS = (0.3, 0.5, 1.0, 1.5, 2.0, 3.0)


class Proposer:
    """Random programs from a table of operation-under-operation counts, plus edits and combinations of known programs. ``learned=False`` keeps the table flat."""

    def __init__(self, learned=True, ops=ALL):
        self.ops, self.learned = tuple(ops), learned
        self.count = {}                                                                     # (parent, child) -> weight; children "s" and "k" included
        self.moves = {"fresh": 1.0, "edit": 1.0, "join": 1.0}

    def credit(self, p, amount=1.0, move=None):
        if not self.learned:
            return
        for _, q in G.paths(p):
            for c in G.kids(q):
                self.count[q[0], c[0]] = self.count.get((q[0], c[0]), 0.0) + amount
        self.count["top", p[0]] = self.count.get(("top", p[0]), 0.0) + amount
        if move in self.moves:
            self.moves[move] += amount

    def pick(self, r, parent, want, room):
        if want == "B":
            return "gt"
        o = [q for q in self.ops if q != "gt" and (room > 1 or False)] + ["s", "k"]
        w = np.array([0.5 + self.count.get((parent, q), 0.0) for q in o])
        w[-2] += 6.0 if parent != "top" else 0.0
        w[-1] += 1.0 if parent not in ("top", *G.MEMORY) else -w[-1]
        return o[r.choice(len(o), p=w / w.sum())]

    def fresh(self, r, parent="top", want="R", room=3, slots=2):
        o = self.pick(r, parent, want, room)
        if o == "s":
            return S(int(r.integers(slots)))
        if o == "k":
            return K(r.choice(SCALARS) * r.choice([-1, 1]))
        if o in G.MEMORY:
            c = {"delay": lambda: [K(r.uniform(0.25, 2.5))], "leak": lambda: [K(np.exp(r.uniform(-1, 1.4)))], "latch": lambda: [K(r.uniform(0, 1)), K(r.uniform(-1, 0.3))], "peak": list, "integ": list}[o]()
            return (o, self.fresh(r, o, "R", room - 1, slots)) + tuple(c)
        return (o,) + tuple(self.fresh(r, o, t, room - 1, slots) for t in G.OPS[o][0])

    def edit(self, r, p, slots=2):
        at, q = list(G.paths(p))[int(r.integers(G.size(p)))]
        if G.rtype(q) == "B":
            return p
        if q[0] == "k":
            return G.put(p, at, K(q[1] * np.exp(r.normal(0, 0.6)) * (1 if r.random() < 0.8 else -1)))
        if r.random() < 0.5:                                                                 # wrap what is there
            o = self.pick(r, "top", "R", 3)
            if o in G.MEMORY:
                f = self.fresh(r, "top", "R", 2, slots)
                return G.put(p, at, (o, q) + tuple(c for c in (self.fresh_memory(r, o)))) if f else p
            if o in G.OPS:
                i = int(r.integers(len(G.OPS[o][0])))
                return G.put(p, at, (o,) + tuple(q if j == i and t == "R" else self.fresh(r, o, t, 2, slots) for j, t in enumerate(G.OPS[o][0])))
        return G.put(p, at, self.fresh(r, "top" if not at else "mul", "R", 2, slots))

    def fresh_memory(self, r, o):
        return {"delay": [K(r.uniform(0.25, 2.5))], "leak": [K(np.exp(r.uniform(-1, 1.4)))], "latch": [K(r.uniform(0, 1)), K(r.uniform(-1, 0.3))], "peak": [], "integ": []}[o]

    def draw(self, r, known, slots=2):
        """One candidate and the kind of move that made it."""
        m = list(self.moves)
        w = np.array([self.moves[q] for q in m])
        for _ in range(20):
            k = m[r.choice(len(m), p=w / w.sum())]
            if k == "fresh" or not known:
                p = self.fresh(r, slots=slots)
            elif k == "edit":
                p = self.edit(r, known[int(r.integers(len(known)))], slots)
            else:
                a, b = (known[int(r.integers(len(known)))] for _ in range(2))
                b = G.rename(b, {i: int(r.integers(slots)) for i in range(4)})
                p = (("mul", "add", "sub", "div", "max", "min")[int(r.integers(6))], a, b)
            p = G.canon(p)
            if G.ok(p, 3) and G.slots(p) and G.size(p) > 1:
                return G.compact(p)[0], k
        return S(0), "fresh"


def residual(sch, b, h, kind):
    """What the explanation leaves over, per channel, with numbers fitted on the first part of the rows only; and the columns it already uses."""
    F, meta = sch.matrix(b, kind)
    r, v0, _ = sch.rows(b)
    at = {(m[1], m[2]): i for i, m in enumerate(meta)}
    return F, r, v0, [[at[t[1], t[2]] for t in q["terms"] if (t[1], t[2]) in at] for q in h["eq"]]


def invent(sch, b, prop, seed, tries=400, slots=2, polish=25, floor=6.0):
    """Search for one program that explains part of what the best explanation leaves over. Returns (record or None, candidates looked at).

    The rows are split by run; a candidate is chosen on one half and must hold on the other: gain in log likelihood there has to exceed ``floor`` + log(candidates tried)/2."""
    r_ = rng("invent", seed)
    h = b.hyps[0]
    kind = h["kind"]
    F, r, v0, cols = residual(sch, b, h, kind)
    run = np.repeat(np.arange(len(b.runs)), [q["T"] for q in b.runs])
    A = run % 2 == 0
    if len(b.runs) < 2 or A.sum() < 12 or (~A).sum() < 12:
        return None, 0
    V = [sch.view(b, i, F, r) for i in range(b.N)]
    parts = []
    for half in (A, ~A):
        Q, R, dof = [], [], []
        for i in range(b.N):
            Z, y, one = V[i]
            X = np.concatenate([one[half, None], Z[half][:, cols[i]]], 1)
            q = np.linalg.qr(X / (np.linalg.norm(X, axis=0) + 1e-9))[0]
            e = y[half] - q @ (q.T @ y[half])
            Q.append(q), R.append(e), dof.append(max(half.sum() - q.shape[1], 1))
        parts.append((half, Q, R))
    X = {k: [v[kind] for v in b.views] for k in (kind,)}[kind]
    known = [q["p"] for q in sch.lib.items]

    def gain(p, binds, half):
        """[channels, bindings] gain in log likelihood per half from adding the column."""
        raw = np.concatenate([feature(p, x, binds, b.dt, kind) for x in X])
        hm, Q, R = parts[half]
        n = int(hm.sum())
        out = np.zeros((b.N, raw.shape[1]))
        co = np.zeros_like(out)
        for i in range(b.N):
            f = sch.whiten(b, i, raw)[hm]
            g = f - Q[i] @ (Q[i].T @ f)
            nn = (g * g).sum(0)
            rs = float(R[i] @ R[i])
            c = R[i] @ g
            good = nn > 1e-6 * ((f * f).sum(0) + 1e-9)
            red = np.where(good, c ** 2 / np.where(good, nn, 1), 0)
            fl = 0.3 * n
            out[i] = 0.5 * n * sch.knobs["effective"] * np.log(max(rs, fl) / np.maximum(rs - red, fl))
            co[i] = np.where(good, c / np.where(good, nn, 1), 0)
        return out, co

    def binds(p):
        import itertools
        n = G.nslots(p)
        return np.array([q for q in itertools.permutations(range(b.N + b.M), n) if any(c < b.N for c in q) or n == 1])
    best, looked, seen = [], 0, set()
    for t in range(tries):
        p, move = prop.draw(r_, known, slots)
        s = G.shape(p), tuple(np.round(G.numbers(p), 2))
        if s in seen or G.size(p) > 12:
            continue
        seen.add(s)
        looked += 1
        B = binds(p)
        g, _ = gain(p, B, 0)
        i, j = np.unravel_index(np.argmax(g), g.shape)
        best.append((float(np.sort(g.max(1))[-2:].sum() - 0.4 * G.size(p)), float(g.max()), p, move))
        best = sorted(best, key=lambda q: -q[0])[:8]
    fin = []
    for sc, g0, p, move in best[:4]:                                                       # polish the inner numbers of the leaders on the same half
        for _ in range(polish if G.numbers(p) else 0):
            q = G.with_numbers(p, [v * np.exp(r_.normal(0, 0.35)) if abs(v) > 1e-6 else r_.normal(0, 0.3) for v in G.numbers(p)])
            looked += 1
            if not G.ok(q, 3):
                continue
            g, _ = gain(q, binds(q), 0)
            s2 = float(np.sort(g.max(1))[-2:].sum() - 0.4 * G.size(q))
            if s2 > sc:
                sc, p = s2, q
        B = binds(p)
        g, c = gain(p, B, 0)
        g2, c2 = gain(p, B, 1)
        use = [(i, int(np.argmax(g[i]))) for i in range(b.N) if g[i].max() > 5.0]
        held = [(float(g2[i, j]) if c[i, j] * c2[i, j] > 0 else 0.0) for i, j in use]              # the sign of the coefficient must agree on both halves
        fin.append((sum(held), p, move, [(i, tuple(int(x) for x in B[j])) for i, j in use], sc))
    marks = [i["mark"] for i in sch.lib.items]
    fin = sorted((q for q in fin if G.expressible(marks, G.signature(q[1])) < NEW), key=lambda q: -q[0])        # a sum of known programs is not an idea
    if not fin or fin[0][0] < floor + 0.5 * np.log(max(looked, 1)):
        return None, looked
    return {"program": fin[0][1], "held": fin[0][0], "move": fin[0][2], "where": fin[0][3], "looked": looked}, looked


class Student:
    """A learner with a life. Options switch single abilities off, which makes the controls."""

    def __init__(self, library=None, habits=None, knobs=None, seed=0, inventing=True, learned_search=True, tries=300, keep=40, rounds=2, prior=True, consolidate=True, net=None):
        self.sch = learner(net, Library(BASE) if library is None else library, habits, knobs, seed)
        self.prop = Proposer(learned_search)
        self.opt = dict(inventing=inventing, tries=tries, keep=keep, rounds=rounds, prior=prior, consolidate=consolidate)
        self.seed, self.diary, self.trial = seed, [], {}
        self.work = {"candidates": 0, "worlds": 0, "runs": 0}

    def study(self, world, name, runs=8, source=None, after=(4, 8)):
        """Live through one practice world with ``runs`` experiments of the fixed filling rule (or from ``source``); invent when needed."""
        lab = L.Lab(world, 1e9)
        r = rng("study", self.seed, name)
        b = self.sch.begin(lab.spec)
        made = []
        for k in range(1, runs + 1):
            a = L.sample_action(lab.spec, r)
            ob = lab.run(a) if source is None else source(lab, a, k)
            self.work["runs"] += 1
            if k in after:
                self.sch.update(b, ob)
                if self.opt["inventing"]:
                    for q in range(self.opt["rounds"]):
                        z, n = invent(self.sch, b, self.prop, stable_seed(self.seed, name, k, q), self.opt["tries"])
                        self.work["candidates"] += n
                        if z is None:
                            break
                        j = self.sch.lib.add(z["program"], "invented", used=0.0, seen=0.0)
                        if j is None:
                            break
                        it = self.sch.lib.items[j]
                        it["trial"] = True
                        made.append((it["id"], z, k))
                        self.sch.update(b)
            else:
                b.add(ob)
        used = self.sch.used(b)
        flat = {i for s in used for i in s}
        for i, z, k in made:                                                              # an invention that the finished explanation of its own world does not use is dropped at once
            if i not in flat:
                self.sch.lib.drop({q["id"] for q in self.sch.lib.items} - {i})
            else:
                self.prop.credit(z["program"], 1.0, z["move"])
        if self.opt["prior"]:
            self.sch.lib.learn(used)
        self.work["worlds"] += 1
        if self.opt["consolidate"]:
            self.tidy()
        else:
            self.sch.lib.drop({q["id"] for q in self.sch.lib.items if q["origin"] == "given"})
        self.diary.append({"world": name, "used": used, "made": [(i, G.show(z["program"]), round(z["held"], 1), k, i in flat) for i, z, k in made], "library": len(self.sch.lib.items)})
        return b

    def tidy(self):
        """Forget what did not come back: an invention needs a second world within 25, then a share of use that pays; the library stays below ``keep``."""
        lib = self.sch.lib
        out = set()
        for q in lib.items:
            if q["origin"] == "given":
                continue
            age = lib.worlds - q["born"]
            if (age >= 25 and q["used"] < 2) or (age >= 80 and q["used"] / max(q["seen"], 1) < 0.025):
                out.add(q["id"])
        live = [q for q in lib.items if q["id"] not in out and q["origin"] != "given"]
        extra = len(live) - self.opt["keep"]
        if extra > 0:
            old = sorted((q for q in live if lib.worlds - q["born"] >= 5), key=lambda q: (q["used"] + 0.5) / (q["seen"] + 5))
            out |= {q["id"] for q in old[:extra]}
        if out:
            for q in lib.items:
                if q["id"] not in out and q["used"] >= 3 and q["origin"] != "given" and not q.get("paid"):
                    self.prop.credit(q["p"], 2.0)
                    q["paid"] = True
            lib.drop({q["id"] for q in lib.items} - out)

    def state(self):
        return {"library": self.sch.lib.state(), "habits": self.sch.habits, "knobs": self.sch.knobs, "count": dict(self.prop.count), "moves": dict(self.prop.moves), "opt": self.opt, "seed": self.seed, "net": getattr(getattr(self.sch, "prior", None), "tag", None), "work": dict(self.work), "diary": copy.deepcopy(self.diary)}

    @classmethod
    def load(cls, st):
        z = cls(Library.load(st["library"]), st["habits"], st["knobs"], st["seed"], net=st.get("net"))
        z.prop.count, z.prop.moves, z.opt, z.work, z.diary = dict(st["count"]), dict(st["moves"]), dict(st["opt"]), dict(st["work"]), copy.deepcopy(st["diary"])
        return z
