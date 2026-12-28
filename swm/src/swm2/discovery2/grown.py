"""The integrated learner whose set of functions grows with the evidence: ``Hybrid`` (network + programs) on top of ``kernel``.

``Hybrid`` treats the network as a fixed list of functions with a learned prior over their numbers. Here the list is made anew after every experiment: the practised eight functions per pair, plus up to 64
functions per channel that stand for the measured situations themselves (pivoted Cholesky factor of the Gaussian process chosen by the evidence). Everything else - programs, inventing, weighing of
explanations by runs left out - stays as it is, so a program still enters only for what this larger network cannot say.
"""
from __future__ import annotations

import contextlib
import pickle

import numpy as np

from . import hybrid as H
from . import scholar as Z
from .rec import art

EXTRA = 64


class Base(H.Prior):
    """A trained ``kernel.Kernel`` in plain numpy."""

    def __init__(self, tag):
        st = pickle.load(open(art(f"P_{tag}.pkl"), "rb"))
        assert st["cfg"]["kind"] == "kernel" and st["cfg"]["joint"]
        s = {k: v.numpy().astype(np.float32) for k, v in st["state"].items()}
        self.tag, self.k = tag, st["cfg"]["k"]
        for name, key in (("phi", "phi."), ("sp", "sparse.")):
            L = sorted({int(k.split(".")[1]) for k in s if k.startswith(key)})
            setattr(self, name, [(s[f"{key}{i}.weight"].T, s[f"{key}{i}.bias"]) for i in L])
        self.logv, self.logs, self.logc, self.tau = s["logv"], float(s["logs"]), float(s["logc"]), np.exp(s["ltau"])
        self.g = {k: s[k].astype(float) for k in ("len", "kindv", "pair", "all", "short", "quiet", "odds", "trust", "lall")}
        self.ways = len(self.g["pair"])

    def traces(self, y, U, dt):
        x = np.concatenate([y[:-1], U], 1).astype(np.float32)
        a, m, M = 1 - np.exp(-dt / self.tau), np.zeros((x.shape[1], 2), np.float32), []
        for t in range(len(x)):
            m = m + a * (x[t][:, None] - m)
            M.append(m)
        return x, np.stack(M)

    def geo(self, x, m, i):
        """Scaled inputs of the pair part for receiver i: [n,V,5]."""
        l, V = np.exp(-self.g["len"]), x.shape[1]
        one = np.ones((1, V))
        return np.stack([x[:, i:i + 1] * one * l[0], x * l[1], m[..., 0] * l[2], m[..., 1] * l[3], m[:, i:i + 1, 0] * one * l[4]], -1)

    def senders(self, i, C, V):
        kind = np.zeros(V, int)
        kind[C:], kind[i] = 1, 2
        return np.exp(self.g["kindv"][kind])

    @staticmethod
    def dist(a, b):
        return np.maximum((a ** 2).sum(-1)[..., :, None] + (b ** 2).sum(-1)[..., None, :] - 2 * a @ np.swapaxes(b, -1, -2), 0)

    def cov(self, q, DP, DJ, s):
        """DP [V,n,m], DJ [n,m] squared distances -> covariance [n,m] of the unforeseen part of alternative q."""
        f = np.exp(-2 * self.g["short"][q])
        return np.einsum("v,vnm->nm", s, np.exp(-0.5 * f * DP)) * np.exp(self.g["pair"][q]) + np.exp(-0.5 * f * DJ) * np.exp(self.g["all"][q])


class Evident(Base):
    """``Base`` with functions made from the evidence of one belief; looks like an ordinary ``Prior`` to ``Hybrid``."""

    def __init__(self, base, b, less=None):
        """less [rows, channels]: what an explanation already accounts for; the functions are then made for the rest only."""
        self.__dict__.update(base.__dict__)
        self.base, C, V = base, b.N, b.N + b.M
        P = [base.traces(q["y"], q["U"], b.dt) for q in b.runs]
        x, m = np.concatenate([p[0] for p in P]), np.concatenate([p[1] for p in P])
        X = base.feats(x, m, C).astype(float)
        r = np.concatenate([q["r"] for q in b.runs]).astype(float) - (0.0 if less is None else less)
        sens = np.concatenate([np.repeat((2 * q["sigma"] ** 2 / b.dt ** 2)[None], q["T"], 0) for q in b.runs])
        n, node = len(x), x * np.exp(-self.g["lall"]) / np.sqrt(V)
        DJ, lv = self.dist(node, node), np.log(H.Prior.variances(self, V))
        self.V, self.Q, self.units, self.way, self.noise = V, EXTRA, [], [], np.zeros(C)
        for i in range(C):
            z = np.swapaxes(self.geo(x, m, i), 0, 1)                                            # [V,n,5]
            DP, s = self.dist(z, z), self.senders(i, C, V)
            K = [self.cov(q, DP, DJ, s) for q in range(self.ways)]
            A = (X[:, i] * np.exp(lv)) @ X[:, i].T + K[0] + np.diag(np.exp(self.logs + self.g["quiet"][0]) + sens[:, i] + 1e-6)
            c = np.exp(lv) * (X[:, i].T @ np.linalg.solve(A, r[:, i]))
            l2 = lv + np.clip(np.concatenate([np.repeat(H.Prior.tighten(self, c, V), self.k), [0.0]]), -8, 4)
            K0, ml = (X[:, i] * np.exp(l2)) @ X[:, i].T, []
            for q in range(self.ways):
                Lc = np.linalg.cholesky(K0 + K[q] + np.diag(np.exp(self.logs + self.g["quiet"][q]) + sens[:, i] + 1e-6))
                a = np.linalg.solve(Lc, r[:, i])
                ml.append(-0.5 * a @ a - np.log(np.diag(Lc)).sum())
            q = int(np.argmax(self.g["odds"] + np.exp(self.g["trust"]) * (np.array(ml) - max(ml))))
            at, T = pivots(K[q], EXTRA)
            self.units.append((q, z[:, at], node[at], s, T))
            self.way.append(q)
            self.noise[i] = np.exp(self.logs + self.g["quiet"][q])
        self.logs = -30.0                                                                    # the noise now differs between channels; ``Grown.rows`` adds it to the sensor noise

    def extra(self, x, m, i):
        q, z, node, s, T = self.units[i]
        f = np.exp(-2 * self.g["short"][q])
        out = np.exp(-0.5 * f * self.dist(x * np.exp(-self.g["lall"]) / np.sqrt(self.V), node)) * np.exp(self.g["all"][q])
        out = out + np.einsum("v,vnm->nm", s, np.exp(-0.5 * f * self.dist(np.swapaxes(self.geo(x, m, i), 0, 1), z))) * np.exp(self.g["pair"][q])
        out = out @ T
        return np.concatenate([out, np.zeros((len(out), self.Q - out.shape[1]))], 1)

    def feats(self, x, m, C):
        f = self.base.feats(x, m, C)
        s = x.shape[:-1]
        x2, m2 = x.reshape(-1, x.shape[-1]).astype(float), m.reshape(-1, *m.shape[-2:]).astype(float)
        e = np.stack([self.extra(x2, m2, i) for i in range(C)], 1).reshape(s + (C, self.Q)).astype(np.float32)
        return np.concatenate([f[..., :-1], e, f[..., -1:]], -1)

    def variances(self, V):
        return np.exp(np.concatenate([np.tile(self.logv, V), np.zeros(self.Q), [self.logc]]))

    def tighten(self, c, V):
        return np.concatenate([H.Prior.tighten(self, np.concatenate([c[: V * self.k], c[-1:]]), V), np.zeros(self.Q // self.k)])


def pivots(K, most, tol=1e-5):
    """Greedy choice of situations: always the one the chosen ones explain worst. Returns rows and T with K[:, at] @ T @ T' @ K[at, :] ~ K."""
    d, L, at = np.diag(K).copy(), np.zeros((len(K), 0)), []
    top = d.max()
    while len(at) < min(most, len(K)):
        j = int(np.argmax(d))
        if d[j] < tol * top:
            break
        v = (K[:, j] - L @ L[j]) / np.sqrt(d[j])
        L = np.concatenate([L, v[:, None]], 1)
        d = np.maximum(d - v ** 2, 0)
        d[at + [j]] = 0
        at.append(j)
    return at, np.linalg.inv(L[at]).T


class Steady:
    """The constant of an explanation gets the prior the network learned for it. Without one, ``Scholar.solve`` leaves it free; with the network integrated out the evidence says almost nothing about it, so the
    numbers of an explanation could contain a large arbitrary constant that the network then had to cancel (replay error 2.9 instead of 0.7 in a first look at the world "allee")."""

    def solve(self, F, cols, r, one, w, draw=None):
        X = np.concatenate([one[:, None], F[:, cols]], 1).astype(float)
        s = np.sqrt((X * X).mean(0)) + 1e-9
        X = X / s
        A = (X * w[:, None]).T @ X + self.knobs["ridge"] * len(r) ** 0.5 * np.eye(X.shape[1])
        A[0, 0] += np.exp(-self.prior.logc) / s[0] ** 2
        L = np.linalg.cholesky(A + 1e-9 * np.eye(len(A)))
        m = np.linalg.solve(L.T, np.linalg.solve(L, X.T @ (w * r)))
        e = r - X @ m
        s2 = float((w * e * e).sum() / max(len(r) - len(m), 1))
        if draw is not None:
            m = m + self.knobs["spread"] * np.sqrt(s2) * np.linalg.solve(L.T, draw.normal(size=len(m)))
        return m / s, s2, e


class SteadyHybrid(Steady, H.Hybrid):
    pass


class Grown(Steady, H.Hybrid):
    def update(self, b, ob=None, extra=()):
        if ob is not None:
            b.add(ob)
        if not b.runs:
            return b
        b.own_prior, b.nx = Evident(self.root, b), []
        self.prior = b.own_prior
        return super().update(b, None, extra)

    def __init__(self, prior, library=None, habits=None, knobs=None, seed=0):
        self.root = prior if isinstance(prior, Base) else Base(prior)
        super().__init__(self.root, library, habits, knobs, seed)

    def rows(self, b):
        r, v0, age = super().rows(b)
        return r, v0 + (self.prior.noise if isinstance(self.prior, Evident) else 0.0), age

    def rollout(self, b, h, y0, U, T, own=None):
        if hasattr(b, "own_prior"):
            self.prior = b.own_prior
        return super().rollout(b, h, y0, U, T, own)


class After(Grown):
    """Explanation first, capacity afterwards.

    ``Grown`` sizes its flexible part on the raw evidence, before any program is considered. A strong effect that the practised functions cannot say then makes it as flexible as it can be, and it stays so when
    the right program is found: with a correct idea the error after twelve runs was -2.12 instead of -2.79 for the network of fixed size. Here programs are chosen against the practised functions alone, the
    flexible part is made for what those programs leave over, and the learner without programs stays in the race; runs left out decide."""

    def one(self, b, prior, extra):
        b.own_prior, b.nx = prior, []
        self.prior = prior
        H.Hybrid.update(self, b, None, extra)
        for h in b.hyps:
            h["prior"] = prior
        return b.hyps

    def update(self, b, ob=None, extra=()):
        if ob is not None:
            b.add(ob)
        if not b.runs:
            return b
        first = self.one(b, self.root, extra)[0]
        less = None
        if any(q["terms"] for q in first["eq"]):
            F, meta = self.matrix(b, "map", list(extra) + b.extra)
            at = {(m[1], m[2]): c for c, m in enumerate(meta)}
            gone = {m[1]: m[0] for q in first["eq"] for m in q["terms"] if (m[1], m[2]) not in at}     # only eight variants are carried on; an explanation may use more
            if gone:
                every = {j: B for j, _, B in self.lib.table(b.N, b.M)}
                F, meta = self.matrix(b, "map", list(extra) + b.extra + [(i, p, every[i]) for p, i in gone.items()])
                at = {(m[1], m[2]): c for c, m in enumerate(meta)}
            less = np.stack([F[:, [at[m[1], m[2]] for m in q["terms"]]] @ np.asarray(q["w"])[1:] if q["terms"] else np.zeros(len(F)) for q in first["eq"]], 1)
        plain = self.one(b, Evident(self.root, b), extra)
        if less is None:
            return b
        plain = [h for i, h in enumerate(plain) if h.get("net") is not None and not h.get("draw") and (i == 0 or not any(q["terms"] for q in h["eq"]))]
        hyps = self.one(b, Evident(self.root, b, less), extra) + plain
        e, nt = np.array([h["replay"] for h in hyps]), np.array([sum(len(q["terms"]) for q in h["eq"]) for h in hyps], float)
        t = np.broadcast_to(self.rule("trust", np.log(e + 0.02), np.zeros(len(e)), np.full(len(e), float(len(b.runs))), nt), e.shape)
        p = np.exp(np.clip(t - t.max(), -50, 0))
        for h, q in zip(hyps, p / p.sum()):
            h["weight"] = float(q)
        b.hyps = hyps
        b.log.append({"runs": len(b.runs), "replay": e.round(4).tolist(), "weight": (p / p.sum()).round(4).tolist(), "terms": nt.tolist()})
        return b

    def rollout(self, b, h, y0, U, T, own=None):
        b.own_prior = h.get("prior", b.own_prior)
        return super().rollout(b, h, y0, U, T, own)


class Quiet(Grown):
    """Programs that are switched off (``seen`` >= 1e12) can never be used."""

    def select(self, F, r, one, w, odds, item, *a, **k):
        off = np.array([q["seen"] >= 1e12 for q in self.lib.items] + [False])
        return super().select(F, r, one, w, np.where(off, -1e9, odds), item, *a, **k)


def quiet(prior, seed=0):
    """The network alone."""
    lib = Z.Library(Z.BASE)
    for q in lib.items:
        q["seen"] = 1e12
    return Quiet(prior, lib, seed=seed)


# ---- the exams of ``sustain`` and the single surprise of ``lives`` with this learner -----------------------------------------------------------------------------------------------
class _H:
    """``hybrid`` as the exam modules see it, with another learner behind the same two names."""

    def __init__(self, how, weights=None):
        self.how, self.weights = how, weights

    def __getattr__(self, k):
        return getattr(H, k)

    def Prior(self, tag):
        return Base(tag) if self.how in ("grown", "after") else H.Prior(tag)

    def learner(self, prior, library, habits=None, knobs=None, seed=0):
        if prior is None:
            return Z.Scholar(library, habits, knobs, seed)
        off = all(q["seen"] >= 1e12 for q in library.items)
        cls = {"grown": Quiet if off else Grown, "after": Quiet if off else After, "steady": SteadyHybrid}[self.how]
        out = cls(self.Prior(prior) if isinstance(prior, str) else prior, library, habits, knobs, seed)
        if self.weights and not off:                                                         # how far explanations are believed was learned (``credence``)
            from . import credence
            out.__class__, out.how = credence.Believer, credence.load(self.weights)
        return out


@contextlib.contextmanager
def inside(how, weights=None):
    """weights: name of learned credences (``credence.learn``), only with "after". how: "grown" (functions grow with the evidence), "after" (they grow only for what programs leave over) or "steady" (fixed functions, only the prior on the constant)."""
    from . import induce, lives, sustain
    old, first, h = (lives.H, sustain.H), induce.learner, _H(how, weights)
    try:
        lives.H = sustain.H = h
        induce.learner = h.learner
        yield
    finally:
        (lives.H, sustain.H), induce.learner = old, first


def exam(how="grown", kind="lib", tag=None, net=None, weights=None, **kw):
    from . import sustain
    with inside(how, weights):
        if kind == "none":                                                                   # the network alone
            z = sustain.load
            sustain.load = lambda *_: (__import__("swm2.discovery2.lives", fromlist=["x"]).load_library("none"), [])
            try:
                return {**sustain.exam("base", tag, net, **kw), "kind": "none", "how": how}
            finally:
                sustain.load = z
        return {**sustain.exam(kind, tag, net, **kw), "how": how}


def surprise(how="grown", weights=None, **kw):
    from . import lives
    with inside(how, weights):
        return {**lives.surprise(**kw), "how": how}
