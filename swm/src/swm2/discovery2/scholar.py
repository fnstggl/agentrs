"""The program learner ("scholar"): explains a world by a few terms, each a small program from its library applied to some channels, with several competing explanations at once.

persistent  ``Library``: programs, how often each one helped, which ones occur together; ``habits``: the learner's own rules (``graph`` programs) for scoring, weighing, trusting
temporary   ``Belief``: the runs, the competing structures with their numbers, weights by how well each replays the learner's own runs from their starts

dy_i/dt = sum_k w_k * program_k(bound channels, actuators).  Fitted in weak form (measured increments against mean features along the measured path), so no derivative is taken of noisy data.
"""
from __future__ import annotations

import copy
import itertools

import numpy as np

from . import graph as G

S = lambda i: ("s", i)
K = lambda v: ("k", float(v))
NEAR = 0.985                                                                                 # two programs that agree this well are one
BASE = [S(0), ("mul", S(0), S(1)), ("sq", S(0))]                                           # what every learner starts with: lines, products, squares

# the learner's own rules, as programs; inputs are named in INPUTS and nothing else is visible to them
INPUTS = {"score": ("fit", "rows", "odds", "terms", "size", "share"), "row": ("miss", "age", "size"), "trust": ("replay", "fit", "runs", "terms"), "odds": ("used", "seen", "size", "together", "ways")}
HABITS = {
    # gain in log likelihood minus the price of a number, plus what experience says about this program
    "score": ("add", ("sub", S(0), ("mul", K(0.5), ("log", S(1)))), S(2)),
    # every measured step counts the same
    "row": K(1.0),
    # weight of an explanation: how well it replays own runs, sharper with more runs
    "trust": ("mul", K(-3.0), ("mul", S(0), S(2))),
    # log odds of one use of a program before any evidence: smoothed share of worlds in which it helped, small programs first, what usually comes together, shared among all its possible inputs
    "odds": ("sub", ("add", ("sub", ("log", ("div", ("add", S(0), K(0.3)), ("add", S(1), K(6.0)))), ("mul", K(0.15), S(2))), S(3)), ("mul", K(0.5), S(4))),
}
KNOBS = {"hypotheses": 7, "terms": 9, "ridge": 1e-3, "spread": 1.0, "effective": 0.6, "together": 0.5, "tune": 3, "adapt": 1}


class Library:
    def __init__(self, programs=BASE):
        self.items, self.pairs, self.worlds, self._tables = [], {}, 0, {}
        for p in programs:
            self.add(p, "given")

    def add(self, p, origin="invented", used=0.0, seen=0.0):
        """Adds a program unless one that computes (nearly) the same is already there. Returns its place or None."""
        p, _ = G.compact(G.canon(p))
        G.check(p, 3)
        b = G.signature(p)
        if not b.any() or any(G.same(q["mark"], b) > NEAR for q in self.items):
            return None
        self.items.append({"p": p, "mark": b, "origin": origin, "used": used, "seen": seen, "variants": [G.numbers(p)], "id": max([q["id"] for q in self.items], default=-1) + 1, "born": self.worlds})
        self._tables = {}
        return len(self.items) - 1

    def drop(self, keep):
        self.items = [q for q in self.items if q["id"] in keep]
        self._tables = {}

    def table(self, N, M):
        """All ways to bind the programs to N channels and M actuators: list of (item place, variant numbers, binding array [P, slots]); equal bound programs once."""
        if (N, M) not in self._tables:
            out, seen = [], set()
            for i, q in enumerate(self.items):
                n = G.nslots(q["p"])
                binds = [b for b in itertools.permutations(range(N + M), n) if any(c < N for c in b) or n == 1]
                for v in q["variants"]:
                    p = G.with_numbers(q["p"], v)
                    keep = []
                    for b in binds:
                        c = G.canon(G.rename(p, dict(enumerate(b)))) if n > 1 else (p, b)
                        if c not in seen:
                            seen.add(c)
                            keep.append(b)
                    if keep:
                        out.append((i, p, np.array(keep)))
            self._tables[N, M] = out
        return self._tables[N, M]

    def learn(self, structures):
        """After a world: ``structures`` = for every channel the ids of the programs its explanation used."""
        self.worlds += 1
        used = {i for s in structures for i in s}
        for q in self.items:
            q["seen"] += 1
            q["used"] += q["id"] in used
        for a, b in itertools.combinations_with_replacement(sorted(used), 2):
            if a != b or sum(a in s for s in structures) > 1:                                 # a pair with itself: the same program explains several channels
                self.pairs[a, b] = self.pairs.get((a, b), 0) + 1

    def together(self, chosen):
        """[items] log ratio of how often each program occurs with the ones already chosen in this world, against how often it occurs at all."""
        out = np.zeros(len(self.items))
        if not chosen or self.worlds < 5:
            return out
        W = self.worlds
        u = {q["id"]: q["used"] for q in self.items}
        for j, q in enumerate(self.items):
            for c in chosen:
                n = self.pairs.get((min(c, q["id"]), max(c, q["id"])), 0)
                out[j] += np.log((n + 0.5) / (u.get(c, 0) + 1.0)) - np.log((u[q["id"]] + 0.5) / (W + 1.0))
        return np.clip(out / max(len(chosen), 1), -2, 2)

    def state(self):
        return {"items": copy.deepcopy(self.items), "pairs": dict(self.pairs), "worlds": self.worlds}

    @classmethod
    def load(cls, st):
        z = cls(())
        z.items, z.pairs, z.worlds = copy.deepcopy(st["items"]), dict(st["pairs"]), st["worlds"]
        return z


def paths(y, U, T):
    """Points along the measured path at which features are read. flow: two points inside every interval (cubic through the measurements); map: the start of every interval."""
    d = np.empty_like(y)
    d[1:-1], d[0], d[-1] = (y[2:] - y[:-2]) / 2, y[1] - y[0], y[-1] - y[-2]
    a, b, da, db = y[:-1], y[1:], d[:-1], d[1:]
    out = []
    for s in (0.25, 0.75):
        out.append((1 + 2 * s) * (1 - s) ** 2 * a + s * (1 - s) ** 2 * da + s * s * (3 - 2 * s) * b + s * s * (s - 1) * db)
    flow = np.stack(out, 1).reshape(2 * T, -1)
    return np.concatenate([flow, np.repeat(U, 2, 0)], 1), np.concatenate([a, U], 1)


class Belief:
    def __init__(self, spec):
        self.spec = spec
        self.scale = spec["size"] if "size" in spec else np.maximum(np.maximum(np.abs(spec["lo"]), np.abs(spec["hi"])), 1e-9)
        self.N, self.M, self.dt = spec["N"], spec["M"], spec["dt"]
        self.runs, self.views, self.cols, self.hyps, self.log, self.kind, self.tau, self.white, self.extra = [], [], {}, [], [], None, [], {}, []

    def add(self, ob):
        y = ob["y"] / self.scale
        v = paths(y, ob["U"], ob["T"])
        self.runs.append({"y": y, "U": ob["U"], "T": ob["T"], "sigma": ob["sigma"] / self.scale, "price": ob.get("price", 1.0), "r": (y[1:] - y[:-1]) / self.dt})
        self.views.append({"flow": v[0], "map": v[1]})

    def clone(self):
        b = copy.copy(self)
        b.runs, b.views, b.cols, b.hyps, b.log, b.tau, b.white, b.extra = list(self.runs), list(self.views), dict(self.cols), list(self.hyps), list(self.log), list(self.tau), dict(self.white), list(self.extra)
        return b


def feature(p, X, binds, dt, kind):
    """Mean of a program over every measured interval for many bindings: X [G, channels] -> [T, P]."""
    h = dt / 2 if kind == "flow" else dt
    with np.errstate(all="ignore"):
        v = G.series(p, [X[None][:, :, binds[:, j]] for j in range(binds.shape[1])], h)
    v = np.broadcast_to(np.asarray(v, float), (1, len(X), len(binds)))[0]
    v = np.nan_to_num(v, nan=0.0, posinf=1e4, neginf=-1e4).clip(-1e4, 1e4)
    return v.reshape(-1, 2, len(binds)).mean(1) if kind == "flow" else v


class Scholar:
    def __init__(self, library=None, habits=None, knobs=None, seed=0, invent=None):
        self.lib = library or Library()
        self.habits = {**HABITS, **(habits or {})}
        self.knobs = {**KNOBS, **(knobs or {})}
        self.seed, self.invent = seed, invent
        for k, p in self.habits.items():
            G.check(p, len(INPUTS[k]), memory=False)

    def rule(self, name, *x):
        with np.errstate(all="ignore"):
            v = np.asarray(G.series(self.habits[name], [np.asarray(q, float) for q in x], 1.0), float)
        return np.nan_to_num(v, nan=-1e6, posinf=1e6, neginf=-1e6)

    # ---- evidence ----
    def begin(self, spec):
        return Belief(spec)

    def matrix(self, b, kind, extra=()):
        """Columns of all bound programs for all runs, cached per program and run. ``extra``: (item, program, bindings) of this world only: other inner numbers of known programs."""
        tab = self.lib.table(b.N, b.M)
        blocks, meta = [], []
        for i, p, B in tab:
            c = [b.cols.setdefault((p, kind, r), None) for r in range(len(b.runs))]
            for r in range(len(b.runs)):
                if c[r] is None:
                    c[r] = b.cols[p, kind, r] = feature(p, b.views[r][kind], B, b.dt, kind).astype(np.float32)
            blocks.append(np.concatenate(c))
            meta += [(i, p, tuple(q)) for q in B.tolist()]
        for i, p, B in extra:                                                               # kept per run too: they come back in the next update
            for r in range(len(b.runs)):
                k = (p, B.shape, kind, r)
                if k not in b.cols:
                    b.cols[k] = feature(p, b.views[r][kind], B, b.dt, kind).astype(np.float32)
            blocks.append(np.concatenate([b.cols[p, B.shape, kind, r] for r in range(len(b.runs))]))
            meta += [(i, p, tuple(q)) for q in B.tolist()]
        return np.concatenate(blocks, 1), meta

    def variants(self, b, meta, chosen):
        """The library remembers an idea with typical inner numbers; this world may have its own. Every chosen program comes back with its numbers changed one at a time."""
        out, seen = [], set()
        for c in chosen:
            i, p, _ = meta[c]
            v = G.numbers(p)
            if not v or i < 0 or len(seen) > 24:
                continue
            tab = [B for j, q, B in self.lib.table(b.N, b.M) if j == i]
            if not tab:
                continue
            for k in range(len(v)):
                for f in (0.5, 0.7, 0.85, 1.18, 1.45, 2.0):
                    q = G.with_numbers(p, v[:k] + [float(np.round(v[k] * f, 3))] + v[k + 1:])
                    if q not in seen and G.ok(q, 3):
                        seen.add(q)
                        out.append((i, q, tab[0]))
        return out

    def rows(self, b):
        r = np.concatenate([q["r"] for q in b.runs])
        v0 = np.concatenate([np.repeat((2 * q["sigma"] ** 2 / b.dt ** 2)[None], q["T"], 0) for q in b.runs])
        age = np.concatenate([np.full(q["T"], len(b.runs) - 1 - i) for i, q in enumerate(b.runs)])
        return r, v0, age

    def whiten(self, b, i, X):
        """Neighbouring increments share a measurement, so their sensor noise is correlated; besides there is what the programs cannot say (tau). Both are removed run by run. X [rows, ...]."""
        out, at = np.empty(X.shape, np.float32), 0
        if len(b.tau) != b.N:
            b.tau = [0.1 * float(np.mean([np.var(q["r"][:, c]) for q in b.runs])) + 1e-9 for c in range(b.N)]
        for q in b.runs:
            T, v = q["T"], 2 * q["sigma"][i] ** 2 / b.dt ** 2
            key = (T, round(float(np.log(v + 1e-12)), 3), round(float(np.log(b.tau[i])), 3))
            if key not in b.white:
                C = (v + b.tau[i]) * np.eye(T) - 0.5 * v * (np.eye(T, k=1) + np.eye(T, k=-1))
                b.white[key] = np.linalg.inv(np.linalg.cholesky(C)).astype(np.float32)
            out[at:at + T] = b.white[key] @ X[at:at + T]
            at += T
        return out

    def view(self, b, i, F, r):
        """Everything the fitting of one channel needs, in units of its own noise."""
        z = self.whiten(b, i, np.concatenate([F, r[:, i:i + 1].astype(np.float32), np.ones((len(r), 1), np.float32)], 1))
        return z[:, :-2], z[:, -2].astype(float), z[:, -1].astype(float)

    def retune(self, b, i, e, v0):
        """How much the explanation leaves over beyond sensor noise (raw rows), for the next fit."""
        t = float(np.mean(e ** 2) - np.mean(v0[:, i]))
        b.tau[i] = max(t, 0.02 * float(np.mean(e ** 2)), 5e-4 * float(np.mean([np.var(q["r"][:, i]) for q in b.runs])), 1e-9)

    def select(self, F, r, one, w, odds, item, noise=None, limit=None, free=None):
        """Forward selection with exact gains. F [n,P] columns, r [n] target, one [n] the constant, all in noise units; w [n] weights."""
        n = len(r)
        sw = np.sqrt(w)
        A, y = F * sw[:, None].astype(np.float32), r * sw
        one = one * sw
        one = one / np.linalg.norm(one)
        y = y - one * (one @ y)
        a = one @ A
        nn = (A * A).sum(0) - a ** 2
        full = nn + a ** 2 + 1e-12
        c = y @ A
        Q, chosen, rss = [one], [], float(y @ y)
        eff = max((free or n) * self.knobs["effective"], 2.0)                                      # ``free``: rows of evidence that are not already spent on a prior
        ll = lambda s: -0.5 * eff * np.log(np.maximum(s / n, 0.3))
        for k in range(limit or self.knobs["terms"]):
            good = nn > 1e-5 * full
            red = np.where(good, c ** 2 / np.where(good, nn, 1.0), 0.0)
            new = np.maximum(rss - red, 1e-12)
            sc = self.rule("score", ll(new) - ll(rss), np.full(len(red), eff), odds[item], np.full(len(red), k), self.sizes[item], red / rss)
            sc = np.where(good, np.broadcast_to(sc, red.shape), -1e9)
            if chosen:
                sc[chosen] = -1e9
            if noise is not None:
                sc = sc + noise
            j = int(np.argmax(sc))
            if sc[j] <= 0:
                break
            q = A[:, j].astype(float)
            for _ in range(2):
                for z in Q:
                    q = q - z * (z @ q)
            q /= np.linalg.norm(q) + 1e-30
            Q.append(q)
            chosen.append(j)
            a = q @ y
            y = y - q * a
            rss = float(y @ y)
            g = q @ A
            nn = nn - g ** 2
            c = c - a * g
        return chosen

    def solve(self, F, cols, r, one, w, draw=None):
        """Coefficients (constant first), their covariance; ``draw``: a generator, to take one sample instead of the mean."""
        X = np.concatenate([one[:, None], F[:, cols]], 1).astype(float)
        s = np.sqrt((X * X).mean(0)) + 1e-9
        X = X / s
        A = (X * w[:, None]).T @ X + self.knobs["ridge"] * len(r) ** 0.5 * np.eye(X.shape[1])
        L = np.linalg.cholesky(A + 1e-9 * np.eye(len(A)))
        m = np.linalg.solve(L.T, np.linalg.solve(L, X.T @ (w * r)))
        e = r - X @ m
        s2 = float((w * e * e).sum() / max(len(r) - len(m), 1))
        if draw is not None:
            m = m + self.knobs["spread"] * np.sqrt(s2) * np.linalg.solve(L.T, draw.normal(size=len(m)))
        return m / s, s2, e

    def update(self, b, ob=None, extra=()):
        """Takes a run into account and rebuilds the competing explanations. ``extra``: provisional programs that belong to this world only."""
        if ob is not None:
            b.add(ob)
        if not b.runs:
            return b
        self.sizes = np.array([G.size(q["p"]) for q in self.lib.items] + [6.0])
        r, v0, age = self.rows(b)
        rr = np.random.default_rng([self.seed & 0xFFFFFFFF, len(b.runs)])
        cands = []
        for kind in ("flow", "map") if b.kind is None else (b.kind,):
            F, meta = self.matrix(b, kind, extra)
            item = np.array([m[0] for m in meta])
            b.tau = []
            fits = []
            for i in range(b.N):
                f = self.explain(*self.view(b, i, F, r), item, age, [])
                raw = r[:, i] - f[1][0] - F[:, f[0]] @ f[1][1:]
                self.retune(b, i, raw, v0)
                fits.append(f + (float(np.mean(raw ** 2)),))
            cands.append((float(np.mean([np.log(f[-1] + 1e-9) for f in fits])), kind, F, meta, item, fits, list(b.tau)))
        cands.sort(key=lambda z: z[0])
        if len(cands) > 1 and (cands[1][0] - cands[0][0]) * len(r) > 60:
            b.kind = cands[0][1]
        _, kind, F, meta, item, fits, b.tau = cands[0]
        more = self.variants(b, meta, [c for f in fits for c in f[0]]) if self.knobs["adapt"] and len(b.runs) > 1 else []
        if more or b.extra:
            F, meta = self.matrix(b, kind, list(extra) + b.extra + [q for q in more if all(q[1] != z[1] for z in b.extra)])
            item = np.array([m[0] for m in meta])
        V = [self.view(b, i, F, r) for i in range(b.N)]
        for i in range(b.N):                                                                # second look: what explains one channel is likelier to explain another; noise now known better
            other = {self.lib.items[item[c]]["id"] for j in range(b.N) if j != i for c in fits[j][0] if item[c] >= 0}
            fits[i] = self.explain(*V[i], item, age, sorted(other))
        b.extra = self.keep_variants(meta, fits, more + b.extra)
        H = [self.pack(b, kind, meta, fits), self.pack(b, kind, meta, [([], np.zeros(1), float(np.mean(V[i][1] ** 2)), 0) for i in range(b.N)])]      # the second one: nothing changes
        n = self.knobs["hypotheses"]
        for h in range(2, n):
            g = []
            for i in range(b.N):
                X, y, one = V[i]
                if h == 2:                                                                    # always one plain explanation: every channel and actuator enters as a line
                    lin = [c for c in range(len(meta)) if meta[c][1] == S(0)]
                    g.append((lin,) + self.solve(X, lin, y, one, np.ones(len(y))))
                else:                                                                         # structures drawn with noise on the scores, coefficients drawn from their uncertainty
                    keep = fits[i][4]
                    c = self.select(X[:, keep], y, one, fits[i][5], fits[i][6], item[keep], rr.gumbel(0, 1, len(keep)) * self.knobs["spread"])
                    c = [int(keep[q]) for q in c]
                    g.append((c,) + self.solve(X, c, y, one, fits[i][5], rr if h % 2 == 0 else None))
            H.append(self.pack(b, kind, meta, g))
            H[-1]["draw"] = h > 2 and h % 2 == 0
        b.hyps = H
        self.weigh(b, V)
        if self.knobs["tune"]:
            for h in sorted(b.hyps, key=lambda q: -q["weight"])[:3]:
                if h["weight"] > 0.03 and any(q["terms"] for q in h["eq"]):
                    self.tune(b, h, self.knobs["tune"])
        return b

    def keep_variants(self, meta, fits, extra):
        """Only the numbers that were chosen are carried on to the next update."""
        use = {meta[c][1] for f in fits for c in f[0]}
        out = []
        for q in extra:
            if q[1] in use and all(q[1] != z[1] for z in out):
                out.append(q)
        return out[:8]

    def explain(self, F, r, one, item, age, chosen, free=None):
        L = self.lib
        it = np.array([[q["used"], q["seen"]] for q in L.items] + [[0.0, 0.0]])
        tg = np.append(L.together(chosen), 0.0) * self.knobs["together"]
        odds = np.broadcast_to(self.rule("odds", it[:, 0], it[:, 1], self.sizes, tg, np.log(np.append(np.maximum(np.bincount(item[item >= 0], minlength=len(L.items)), 1), 1.0))), len(it)).astype(float).copy()
        odds[-1] = -3.0                                                                       # a program invented for this world only
        w = np.ones(len(r))
        c = self.select(F, r, one, w, odds, item, free=free)
        m, s2, e = self.solve(F, c, r, one, w)
        z = np.broadcast_to(self.rule("row", np.abs(e) / np.sqrt(s2 + 1e-12), age, np.abs(r) / (np.sqrt((r * r).mean()) + 1e-9)), len(r))
        if np.ptp(z) > 1e-9:                                                                 # the rule for rows says that some count less
            w = np.clip(z, 0.0, 10.0) + 1e-3
            c = self.select(F, r, one, w, odds, item, free=free)
            m, s2, e = self.solve(F, c, r, one, w)
        q = F - F.mean(0)
        near = np.argsort(-np.abs((r - r.mean()) @ q) / (np.sqrt((q * q).sum(0)) + 1e-9))[:120]
        far = np.argsort(-np.abs(e @ q) / (np.sqrt((q * q).sum(0)) + 1e-9))[:80]
        return c, m, s2, e, np.unique(np.concatenate([near, far, np.array(c, int)])), w, odds

    def pack(self, b, kind, meta, fits):
        return {"kind": kind, "eq": [{"terms": [meta[c] for c in f[0]], "w": f[1], "s2": f[2]} for f in fits], "cols": [list(f[0]) for f in fits], "weight": 1.0}

    # ---- prediction ----
    def machine(self, b, h):
        if "machine" not in h:
            terms, at, W = [], {}, []
            for i, q in enumerate(h["eq"]):
                for (_, p, bind), w in zip(q["terms"], q["w"][1:]):
                    k = (p, bind)
                    if k not in at:
                        at[k] = len(terms)
                        terms.append(k)
                    W.append((i, at[k], w))
            A = np.zeros((b.N, len(terms)))
            for i, j, w in W:
                A[i, j] += w
            h["at"] = terms
            h["machine"] = (G.Machine(terms, b.dt / 2 if h["kind"] == "flow" else b.dt) if terms else None, A, np.array([q["w"][0] for q in h["eq"]]))
        return h["machine"]

    def seen(self, b):
        """Range every channel has shown so far, widened by its own size on both sides: predictions stay inside."""
        Y = np.concatenate([q["y"] for q in b.runs])
        lo, hi = np.minimum(Y.min(0), b.spec["lo"] / b.scale), np.maximum(Y.max(0), b.spec["hi"] / b.scale)
        d = 1.0 * (hi - lo) + 1e-3
        return (lo - d)[:, None], (hi + d)[:, None]

    def tune(self, b, h, rounds=3, stretch=6):
        """Adjust the numbers of an explanation so that it replays stretches of the measured paths with the learner's own integrator (damped Gauss-Newton), held near the first estimate."""
        mc, A, c0 = self.machine(b, h)
        A, c0 = A.copy(), c0.copy()
        mem = bool(mc and mc.mem)
        y0, U, Y, M = [], [], [], []
        for q in b.runs:
            L = q["T"] if mem else stretch
            for t in range(0, q["T"], L):
                n = min(L, q["T"] - t)
                pad = lambda x, m: np.concatenate([x, np.repeat(x[-1:], m - len(x), 0)]) if len(x) < m else x
                y0.append(q["y"][t]), U.append(pad(q["U"][t:t + n], L)), Y.append(pad(q["y"][t + 1:t + n + 1], L)), M.append(np.arange(L) < n)
        L = max(len(u) for u in U)
        fill = lambda x, v=0.0: np.concatenate([x, np.full((L - len(x),) + x.shape[1:], v, x.dtype)]) if len(x) < L else x
        y0, U, Y, M = np.stack(y0), np.stack([fill(u) for u in U]), np.stack([fill(u) for u in Y]), np.stack([fill(m, False) for m in M])[..., None]
        ij = [(i, j) for i, j in zip(*np.nonzero(A))]
        P = len(ij) + b.N
        th0 = np.concatenate([A[tuple(zip(*ij))] if ij else np.zeros(0), c0])
        sig2 = np.mean([q["sigma"] ** 2 for q in b.runs], 0)

        def run(TH):
            B, S_ = len(TH), len(y0)
            AA = np.zeros((B,) + A.shape)
            for k, (i, j) in enumerate(ij):
                AA[:, i, j] = TH[:, k]
            R = self.rollout(b, h, np.tile(y0, (B, 1)), np.tile(U, (B, 1, 1)), L, own=(np.repeat(AA, S_, 0), np.repeat(TH[:, len(ij):], S_, 0)))
            return np.where(M[None], R[:, 1:].reshape(B, S_, L, b.N) - Y[None], 0.0)
        step = np.maximum(np.abs(th0) * 1e-3, 1e-4)
        th, lam = th0, 1.0
        e = run(th[None])[0]
        w = 1.0 / (2 * sig2 + np.median(np.where(M, e ** 2, np.nan)[np.broadcast_to(M, e.shape)].reshape(-1, b.N), 0) + 1e-10)
        rob = lambda x: 1.0 / (1.0 + x ** 2 * w / 9.0)                                          # far misses count less
        cost = lambda x: float((np.log1p(x ** 2 * w / 9.0) * 9.0).sum())
        J, best = None, cost(e)
        for _ in range(rounds):
            D = run(th + np.diag(step))
            J = ((D - e[None]) / step[:, None, None, None]).reshape(P, -1)
            g = (rob(e) * w).ravel() if e.ndim else 0
            H = (J * g) @ J.T
            keep = np.diag(H) + 1e-9
            for _try in range(3):
                d = np.linalg.solve(H + np.diag(lam * 0.02 * keep + 1e-3 / (th0 ** 2 + 0.01)), -(J * g) @ e.ravel() - 1e-3 / (th0 ** 2 + 0.01) * (th - th0))
                new = th + d
                f = run(new[None])[0]
                c = cost(f)
                if np.isfinite(c) and c < best:
                    th, e, lam = new, f, lam * 0.3
                    done, best = best - c < 0.5, c
                    break
                lam *= 8
            else:
                break
            if done:
                break
        for k, (i, j) in enumerate(ij):
            A[i, j] = th[k]
        h["machine"] = (mc, A, th[len(ij):].copy())
        at = {t: j for j, t in enumerate(h["at"])}
        for i, q in enumerate(h["eq"]):
            q["w"] = np.concatenate([[th[len(ij) + i]], [A[i, at[p, bind]] for _, p, bind in q["terms"]]])
        h["tuned"] = True

    def rollout(self, b, h, y0, U, T, own=None):
        """Paths [B,T+1,N] in scaled units from starts y0 [B,N] under schedules U [B,T,M]. ``own``: (A [B,N,terms], c0 [B,N]) a set of numbers for every run."""
        mc, A, c0 = self.machine(b, h)
        B = len(y0)
        low, high = self.seen(b)
        if own is not None:
            A, c0 = own
        load = (lambda V: np.einsum("bnk,kb->nb", A, V) + c0.T) if own is not None else (lambda V: A @ V + c0[:, None])
        y = np.asarray(y0, float).T.copy()                                                    # [N,B]
        out = [y]
        mem = mc.start(B) if mc else None
        flow = h["kind"] == "flow"

        def rate(z, u, m, part):
            if not mc:
                return load(np.zeros((A.shape[-1], B))), []
            v, sig = mc.run([*z, *u], m, part)
            return load(np.nan_to_num(np.stack([np.broadcast_to(np.asarray(q, float), (B,)) for q in v]), nan=0.0, posinf=1e4, neginf=-1e4)), sig
        with np.errstate(all="ignore"):
            for t in range(T):
                u = U[:, t].T
                if flow:
                    g = b.dt / 2
                    for _ in range(2):
                        k, _ = rate(y, u, mem, 0.5)
                        z = np.clip(y + 0.5 * g * k, low, high)
                        k, sig = rate(z, u, mem, 1.0)
                        if mc and mc.mem:
                            mem = mc.write(mem, sig, B)
                        y = np.clip(y + g * k, low, high)
                else:
                    k, sig = rate(y, u, mem, 1.0)
                    if mc and mc.mem:
                        mem = mc.write(mem, sig, B)
                    y = np.clip(y + b.dt * k, low, high)
                out.append(y)
        return np.stack(out, 0).transpose(2, 0, 1)

    def held(self, b, h, V):
        """Numbers for every run fitted without it (at most four groups of runs), so that an explanation is judged on runs it was not fitted to."""
        n, g = len(b.runs), min(len(b.runs), 4)
        run = np.repeat(np.arange(n), [q["T"] for q in b.runs])
        _, A, c0 = self.machine(b, h)
        A, c0 = np.repeat(A[None], n, 0), np.repeat(c0[None], n, 0)
        if n < 2 or not h.get("cols"):
            return None
        at = {k: j for j, k in enumerate(h["at"])}
        for f in range(g):
            keep = run % g != f
            for i, (q, c) in enumerate(zip(h["eq"], h["cols"])):
                X, y, one = V[i]
                m, _, _ = self.solve(X[keep], c, y[keep], one[keep], np.ones(keep.sum()))
                row = np.zeros(A.shape[2])
                for (_, p, bind), w in zip(q["terms"], m[1:]):
                    row[at[p, bind]] += w
                A[f::g, i], c0[f::g, i] = row, m[0]
        return A, c0

    def replay(self, b, h, own=None):
        """Error of the learner's own runs predicted from their starts, relative to the size of what happened."""
        T = max(q["T"] for q in b.runs)
        U = np.stack([np.concatenate([q["U"], np.zeros((T - q["T"], b.M))]) for q in b.runs])
        P = self.rollout(b, h, np.stack([q["y"][0] for q in b.runs]), U, T, own)
        den = np.mean([((q["y"] - q["y"][:1]) ** 2).mean(0) + q["sigma"] ** 2 for q in b.runs], 0)
        e = [np.sqrt(np.mean(np.minimum(((p[:q["T"] + 1] - q["y"]) ** 2).mean(0) / den, 9.0))) for q, p in zip(b.runs, P)]
        return float(np.exp(np.mean(np.log(np.array(e) + 0.02))))                            # typical run, so that one that got lost does not decide

    def weigh(self, b, V):
        e = np.array([self.replay(b, h, self.held(b, h, V)) for h in b.hyps])
        fit = np.array([np.mean([np.log(q["s2"] + 1e-9) for q in h["eq"]]) for h in b.hyps])
        nt = np.array([sum(len(q["terms"]) for q in h["eq"]) for h in b.hyps], float)
        t = np.broadcast_to(self.rule("trust", np.log(e + 0.02), fit, np.full(len(e), float(len(b.runs))), nt), e.shape)
        p = np.exp(np.clip(t - t.max(), -50, 0))
        for h, q, x in zip(b.hyps, p / p.sum(), e):
            h["weight"], h["replay"] = float(q), float(x)
        b.log.append({"runs": len(b.runs), "replay": e.round(4).tolist(), "weight": (p / p.sum()).round(4).tolist(), "terms": nt.tolist()})

    def predict_all(self, b, y0, U, T, means=False):
        """Predictions of every explanation in real units: [H,B,T+1,N], and their weights."""
        z = np.asarray(y0, float) / b.scale
        if not b.hyps:
            return np.repeat(np.asarray(y0, float)[None, :, None], T + 1, 2), np.ones(1)
        H = [h for h in b.hyps if not (means and h.get("draw"))]
        w = np.array([h["weight"] for h in H]) + 1e-12
        return np.stack([self.rollout(b, h, z, np.asarray(U, float), T) for h in H]) * b.scale, w / w.sum()

    def predict(self, b, y0, U, T):
        """The best guess: all explanations by weight, except those whose numbers were drawn at random to show how unsure the learner is."""
        P, w = self.predict_all(b, y0, U, T, True)
        return np.einsum("h,hbtn->btn", w, P)

    def used(self, b):
        """Ids of the library programs in the best explanation, per channel."""
        if not b.hyps:
            return []
        h = max((q for q in b.hyps if not q.get("draw")), key=lambda q: q["weight"])
        return [[self.lib.items[t[0]]["id"] for t in q["terms"] if t[0] >= 0] for q in h["eq"]]

    def describe(self, b, h=None):
        h = h or max(b.hyps, key=lambda q: q["weight"])
        nm = [f"c{i}" for i in range(b.N)] + [f"u{i}" for i in range(b.M)]
        out = []
        for i, q in enumerate(h["eq"]):
            s = f"{q['w'][0]:+.2f}"
            for (_, p, bind), w in zip(q["terms"], q["w"][1:]):
                t = G.show(p)
                for j in reversed(range(len(bind))):
                    t = t.replace(f"x{j}", nm[bind[j]])
                s += f" {w:+.2f}*{t}"
            out.append(f"d{nm[i]} = {s}")
        return out


RICH = BASE + [("mul", S(0), ("sq", S(1))), ("mul", ("sq", S(0)), S(0)), ("sin", S(0)), ("tanh", ("mul", K(1.5), S(0))), ("abs", S(0)), ("mul", ("abs", S(0)), S(1)), ("exp", ("neg", S(0))),
               ("relu", S(0)), ("relu", ("sub", S(0), S(1))), ("sin", ("sub", S(0), S(1))), ("div", S(0), ("add", ("abs", S(0)), K(0.4))), ("mul", S(0), ("mul", S(1), S(2))),
               ("leak", S(0), K(1.0)), ("delay", S(0), K(1.0)), ("inv", ("add", K(1.0), ("sq", S(0))))]           # a generous hand-written library: the strong engineered baseline
