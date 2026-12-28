"""Does experience with functions that never come back make a better learner of new ones? (V29; what the architecture challenger named as the main limitation.)

A domain is a family of hidden functions with a trait of its own (wavelength, direction). Experience: 128 tasks with 48 rows, every one with a function of its own, nothing marked. Examination:
new tasks of the domain with new functions. Everything a stored part could bring is excluded: no function ever returns.

Arms: given (Claude's guess, the ancestor), alone (no experience: for every new task the most likely of 31 kernels), chosen (the best of 31 kernels on the same experience; the list was written by Claude and holds the exactly right one for waves), learned from 8, 32
and 128 tasks, second (the learner of the first generation reads the same experience again and learns once more), other (learned in another domain), broad (learned from the four other
domains together), both (the best kernel, corrected by learning from there), exchanged (answers dealt out to other rows), true (covariance of 1000 true functions, positive control)."""
import time

import numpy as np

from swm2.investigation import forms as F
from swm2.investigation import meta as M
from swm2.investigation import prior as P

ROWS, MORE = (24, 48, 96), (36, 72, 144)                                                     # MORE: for the ancestor only, to say how many rows the experience saves


class Trait:
    """A hidden function of a domain: ``raw`` brought to mean 0 and variance 1 on normal quantities"""

    def __init__(self, r, t):
        self.t = t
        self.draw(r)
        self.m, self.s = 0.0, 1.0
        x = self(*F._probe())
        self.m, self.s = float(x.mean()), float(x.std() + 1e-9)

    def __call__(self, u, v):
        return ((self.raw(np.asarray(u, float), np.asarray(v, float)) - self.m) / self.s).astype(np.asarray(u).dtype)


class Waves(Trait):
    """three plane waves of the domain's wavelength in any direction"""
    trait = staticmethod(lambda r: r.uniform(2.2, 3.8))

    def draw(self, r):
        a = r.uniform(0, 2 * np.pi, 3)
        self.d, self.a, self.b = np.stack([np.cos(a), np.sin(a)]), r.normal(0, 1, 3), r.uniform(0, 2 * np.pi, 3)

    def raw(self, u, v):
        return np.sin(self.t * (u[..., None] * self.d[0] + v[..., None] * self.d[1]) + self.b) @ self.a


class Rings(Trait):
    """waves of the distance to a point"""
    trait = staticmethod(lambda r: r.uniform(2.0, 3.5))

    def draw(self, r):
        self.c, self.b = r.normal(0, 0.7, 2), r.uniform(0, 2 * np.pi)

    def raw(self, u, v):
        return np.sin(self.t * np.hypot(u - self.c[0], v - self.c[1]) + self.b)


class Plaids(Trait):
    """a wave of one quantity times a wave of the other"""
    trait = staticmethod(lambda r: r.uniform(1.5, 3.0, 2))

    def draw(self, r):
        self.o, self.b = r.permutation(self.t), r.uniform(0, 2 * np.pi, 2)

    def raw(self, u, v):
        return np.sin(self.o[0] * u + self.b[0]) * np.sin(self.o[1] * v + self.b[1])


class Stripes(Trait):
    """any smooth function of one mixture of the two quantities, the same mixture in the whole domain"""
    trait = staticmethod(lambda r: r.choice([-1, 1]) * r.uniform(0.2 * np.pi, 0.3 * np.pi))

    def draw(self, r):
        self.o, self.a, self.b = r.uniform(1, 4.5, 4), r.normal(0, 1, 4), r.uniform(0, 2 * np.pi, 4)

    def raw(self, u, v):
        return np.sin((u * np.cos(self.t) + v * np.sin(self.t))[..., None] * self.o + self.b) @ self.a


class Smooth(Trait):
    """what the given guess was written for: the functions of forms.Net"""
    trait = staticmethod(lambda r: 0.0)

    def draw(self, r):
        self.f = F.Net(r)

    def raw(self, u, v):
        return self.f(u, v)


FAMILIES = {c.__name__.lower(): c for c in (Waves, Rings, Plaids, Stripes, Smooth)}


WORLD = lambda c, seed: c                                                                    # moving.py gives some kinds a geometry that belongs to a life


def functions(name, seed, key, B):
    """B different functions of domain ``name`` of world ``seed`` that single quantities explain by less than half"""
    c, r, out, u = WORLD(FAMILIES[name], seed), F.S.rng("priors", name, seed, *key), [], F._probe()
    t = c.trait(F.S.rng("priors", "trait", name, seed))
    drawn = 0
    while len(out) < B:
        drawn += 1
        if drawn > 200 * (B + 5):
            raise RuntimeError(f"{name} {seed}: hardly any function of this domain is admitted, trait {t}")
        f = c(r, t)
        v = f(u[0], u[1])
        if np.abs(v).max() < 5 and np.isfinite(v).all() and F.additive(v, u) < 0.5:
            out.append(f)
    return out


def tasks(name, seed, key, B, n, seen=None):
    H = iter(functions(name, seed, key, B))

    def f(r, X, sp):
        a, b = r.permutation(P.D)[:2]
        if seen is not None:
            seen.append([int(a), int(b)])
        return next(H)(X[a], X[b]) * r.choice([-1, 1]) * r.uniform(0.8, 1.2), []
    return F.U.World(("priors", name, seed, *key), B, n, noise=0.2, funcs=f)


def rows_of(w):
    return [(w.Z[i, :P.D, :w.n].copy(), w.y[i, :w.n].copy()) for i in range(w.B)]


def domain(name, seed=0, each=48, amount=128, rows=48, sizes=(8, 32, 128)):
    t0 = time.time()
    W = {n: tasks(name, seed, ("exam", n), each, n) for n in (*ROWS, *MORE)}
    T, others = rows_of(tasks(name, seed, ("experience",), amount, rows)), [q for q in FAMILIES if q != name]
    out = {"seed": seed, "domain": name, "each": each, "amount": amount, "rows": rows, "exam": {}, "cpu_s": {}, "noise": {}, "pairs": {}, "guesses": {}, "cycles": {}}

    def exam(arm, g, more=False):
        t = time.process_time()
        out["exam"][arm] = {str(n): np.round(g.answer(W[n]), 4).tolist() for n in (*ROWS, *(MORE if more else ()))}
        out["cpu_s"][f"exam {arm}"], out["guesses"][arm] = round(time.process_time() - t, 1), g.digest()
        print("prior", name, seed, arm, {n: round(float(np.mean(v)), 3) for n, v in out["exam"][arm].items()}, round(time.time() - t0), "s", flush=True)

    def learned(arm, T, g=None, **kw):
        t, seen, rec = time.process_time(), [], []
        E = P.experience(T, g, seen)
        g, s2 = P.learn(E, record=rec, **kw)
        out["cycles"][arm] = [len(rec), round(rec[-1] - rec[-6], 5)]                          # did it converge?
        out["cpu_s"][arm], out["noise"][arm], out["pairs"][arm] = round(time.process_time() - t, 1), round(s2 ** 0.5, 3), seen
        return g
    exam("given", P.Guess(), True)
    exam("alone", P.Alone())
    t = time.process_time()
    g, out["choice"] = P.choose(T)
    out["cpu_s"]["chosen"] = round(time.process_time() - t, 1)
    exam("chosen", g)
    for k in sizes:
        first = learned(f"learned {k}", T[:k])
        exam(f"learned {k}", first)
    exam("second", learned("second", T, first))
    k = P.as_coefficients(g)
    exam("both", learned("both", T, g, guess=k * 25 / 3))                                       # signal of variance 1, noise 0.2
    exam("other", learned("other", rows_of(tasks(others[seed % len(others)], seed, ("experience",), amount, rows))))
    exam("broad", learned("broad", [q for o in others for q in rows_of(tasks(o, seed, ("experience",), amount, rows))[:amount // len(others)]]))
    r = np.random.default_rng([3, seed])
    exam("exchanged", learned("exchanged", [(X, r.permutation(y)) for X, y in T]))
    exam("true", P.true_covariance(functions(name, seed, ("many",), 1000)))
    out["wall_s"] = round(time.time() - t0)
    M.save(f"priors_{name}_{seed}", out)


def thin(name, seed=0, each=48, amount=512, rows=16, generations=5):
    """Does a better learner learn MORE from the same experience? 512 tasks with only 16 rows: which two inputs matter is hard to see for the ancestor. Generation 1 learns from the tasks as the
    ancestor reads them, generation 2 from the same tasks as generation 1 reads them, and so on. Nothing else changes: same rows, same estimation, always from the given guess.
    ``half``: two readings of the first half of the tasks, against one reading of all: is reading better worth more than twice the experience?
    Controls: ``longer`` = the ancestor's reading, estimated until a hundred times smaller gains; ``stranger`` = read by the learner of another domain; ``told`` = the true pairs (ceiling of better reading)."""
    t0, true = time.time(), []
    W, w = {n: tasks(name, seed, ("exam", n), each, n) for n in ROWS}, tasks(name, seed, ("thin",), amount, rows, true)
    T, others = rows_of(w), [q for q in FAMILIES if q != name]
    out = {"seed": seed, "domain": name, "each": each, "amount": amount, "rows": rows, "exam": {}, "cpu_s": {}, "noise": {}, "read right": {}, "guesses": {}, "cycles": {}}

    def one(arm, reader=None, told=None, T=T, **kw):
        t, seen, rec = time.process_time(), [], []
        g, s2 = P.learn(P.experience(T, reader, seen, told), record=rec, **kw)
        out["cycles"][arm] = [len(rec), round(rec[-1] - rec[-6], 5)]
        out["cpu_s"][arm], out["noise"][arm], out["guesses"][arm] = round(time.process_time() - t, 1), round(s2 ** 0.5, 3), g.digest()
        out["read right"][arm] = round(float(np.mean([sorted(a) == sorted(b) for a, b in zip(seen, true)])), 4)
        out["exam"][arm] = {str(n): np.round(g.answer(x), 4).tolist() for n, x in W.items()}
        print("thin", name, seed, arm, out["read right"][arm], {n: round(float(np.mean(v)), 3) for n, v in out["exam"][arm].items()}, round(time.time() - t0), "s", flush=True)
        return g
    g = None
    for i in range(generations):
        g = one(f"generation {i + 1}", g)
    one("longer", None, tolerance=1e-5, cycles=600)
    one("half", one("half, once", T=T[:amount // 2]), T=T[:amount // 2])
    o = others[seed % len(others)]
    one("stranger", P.learn(P.experience(rows_of(tasks(o, seed, ("thin",), amount, rows))))[0])
    one("told", told=true)
    out["wall_s"] = round(time.time() - t0)
    M.save(f"priors_thin_{name}_{seed}", out)


def network(name, seed=0, each=48, amounts=(128, 1024), rows=48, steps=3000):
    """The usual neural way to learn how to learn: a network that reads the labelled rows of a task and answers for new ones, trained on the same experience, and on eight times as much."""
    out, W = {"seed": seed, "domain": name, "steps": steps, "exam": {}, "cpu_s": {}, "taken_at": {}}, {n: tasks(name, seed, ("exam", n), each, n) for n in ROWS}
    for a in amounts:
        t, w = time.process_time(), tasks(name, seed, ("experience",) if a == 128 else ("experience", a), a, rows)
        net = F.network([w], steps, seed=seed, rows=(12, 24, 36))
        out["cpu_s"][str(a)], out["taken_at"][str(a)] = round(time.process_time() - t, 1), net.taken
        out["exam"][str(a)] = {str(n): np.round(net(x), 4).tolist() for n, x in W.items()}
        print("prior network", name, seed, a, {n: round(float(np.mean(v)), 3) for n, v in out["exam"][str(a)].items()}, net.taken, out["cpu_s"][str(a)], flush=True)
    M.save(f"priors_network_{name}_{seed}", out)
