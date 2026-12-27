"""§11: when should old evidence stop counting? Seven ways of weighing it, on histories built for the purpose. Same trained features, same closed-form belief, only the weights differ.

A all        everything counts                              B recency    the first cycle's idea: weights grow monotonically with time (posterior over one change point), with its learned floor
C oracle     told which runs obey today's law (diagnostic)  D run        reliability of every run by itself, from how well the others predict it
E part       reliability per run and per channel            F regimes    several laws are kept; the one that fits the latest runs is taken back into use
G robust     heavy-tailed errors per measurement, nothing else
H channel    B, but every channel has its own change point          I both       H and E together: old laws are dropped per channel, single bad runs are set aside

Histories: stable (one law, some noise), global change, local change (one channel's law), apparent (one run disturbed), return (A, B, A), sensor (noisier instrument for a while, same law).
The numbers in the rules (2 to 4 each) are tuned on practice worlds and then fixed.
"""
from __future__ import annotations

import pickle

import numpy as np

from . import hybrid as H
from . import labs as L
from .rec import art, boot, rng

KINDS = ("stable", "global", "local", "apparent", "return", "sensor")
METHODS = ("all", "recency", "oracle", "run", "part", "regimes", "robust", "channel", "both")
K = 10
START = {"all": [], "oracle": [], "recency": [2.0, 1.0, 0.05], "run": [2.0, 3.0], "part": [2.0, 3.0], "regimes": [2.0, 3.0], "robust": [4.0], "channel": [2.0, 1.0, 0.05], "both": [2.0, 1.0, 0.05, 2.0, 3.0]}


def history(split, fam, i, kind, salt="rev"):
    """K runs and questions about today's law. Other laws: the same kind of world with other numbers, in the same units."""
    r = rng("history", split, fam, i, kind, salt)
    good = [q for q, _ in [(x, 0) for x in L.usable(split, fam, 2 * i + 2)[0]]]
    if len(good) < 2 * i + 2:
        return None
    a, b = (L.cached(split, fam, good[2 * i + q])[0] for q in (0, 1))
    if (a.N, a.M) != (b.N, b.M):
        return None
    cut = int(r.integers(3, 7))
    now = np.zeros(K, int)                                                                  # 0 = today's law
    if kind in ("global", "local"):
        now[:cut] = 1
    if kind == "return":
        now[cut - 1: cut + 2] = 1
    if kind == "apparent":
        now[cut] = 2
    sg = np.ones(K)
    if kind == "sensor":
        sg[cut - 1: cut + 3] = 8.0
    spec, runs, size, sb = a.spec(), [], a.spec()["size"], b.spec()["size"]
    ch = int(r.integers(a.N))
    for k in range(K):
        x = L.sample_action(spec, r, spec["T"])
        ya = _run(a, x, size, size, k, 1.0)
        y = ya
        if now[k] == 1:
            y = _run(b, x, size, sb, k, 1.0)
            if kind == "local":                                                             # only one channel changes its behaviour; the others go on as before
                y = np.where(np.arange(a.N) == ch, y, ya)
        if now[k] == 2:                                                                     # somebody bumped the table: the course is right except for a drift of one run
            y = ya + 0.6 * np.linspace(0, 1, len(ya))[:, None] * r.normal(0, 1, a.N)
        y = y + r.normal(0, 1, y.shape) * a.sigma / size * sg[k]
        runs.append({"y": y, "U": L.schedule(x, spec["T"], a.M), "sigma": a.sigma / size})
    j = L.Judge(a, n=8, menu=2)
    good_ = (now == 0)[:, None] * np.ones(a.N, bool) if kind != "local" else ~((now == 1)[:, None] & (np.arange(a.N) == ch))
    return {"runs": runs, "ok": good_, "judge": j, "N": a.N, "M": a.M, "dt": a.dt, "size": size, "family": fam, "kind": kind, "T": a.T_long, "changed": np.where(now != 0)[0].tolist(), "sensor": sg.tolist()}


def _run(w, x, size, own, k, s):
    """The course of a run in units of the world shown to the learner."""
    y0 = np.array(x["y0"]) / size * own
    return w.simulate(y0[None], L.schedule(x, w.T, w.M)[None], w.T, rng("rev tape", *w.key, k))[0] / own


class Belief:
    def __init__(self, h, prior):
        self.h, self.net = h, prior
        self.X = [prior.along(q["y"], q["U"], h["dt"], h["N"]).astype(float) for q in h["runs"]]
        self.r = [(q["y"][1:] - q["y"][:-1]) / h["dt"] for q in h["runs"]]
        self.w0 = [1.0 / (np.exp(prior.logs) + 2 * q["sigma"] ** 2 / h["dt"] ** 2) for q in h["runs"]]
        self.A = np.stack([np.einsum("tcp,tcq,c->cpq", x, x, w) for x, w in zip(self.X, self.w0)])                                                   # [K,C,P,P]
        self.g = np.stack([np.einsum("tcp,tc,c->cp", x, r, w) for x, r, w in zip(self.X, self.r, self.w0)])
        self.lv = 1 / prior.variances(h["N"] + h["M"])

    def solve(self, a, n, extra=None):
        """a [n,C] weights of runs -> coefficients [C,P]"""
        A, g = np.einsum("kc,kcpq->cpq", a, self.A[:n]), np.einsum("kc,kcp->cp", a, self.g[:n])
        if extra is not None:
            A, g = extra
        I = np.eye(A.shape[-1])
        out = []
        for c in range(len(A)):
            c1 = np.linalg.solve(A[c] + np.diag(self.lv) + 1e-4 * I, g[c])
            l2 = np.clip(-np.log(self.lv) + np.concatenate([np.repeat(self.net.tighten(c1, self.h["N"] + self.h["M"]), self.net.k), [0.0]]), -8, 4)
            out.append(np.linalg.solve(A[c] + np.diag(np.exp(-l2)) + 1e-4 * I, g[c]))
        return np.stack(out)

    def miss(self, c, k):
        """Unexplained share of run k per channel, logarithm."""
        e = ((self.r[k] - np.einsum("tcp,cp->tc", self.X[k], c)) ** 2).mean(0)
        return np.log(e / ((self.r[k] ** 2).mean(0) + 1e-6) + 0.003)


def weights(m, B, n, th, prior=None):
    C, one = B.h["N"], np.ones((n, B.h["N"]))
    if m in ("all", "robust") or n == 1:
        return one
    if m == "oracle":
        return np.maximum(B.h["ok"][:n].astype(float), 1e-6) if B.h["ok"][:n].any() else one
    if m == "both":
        a = weights("channel", B, n, th[:3])
        return np.maximum(a * weights("part", B, n, th[3:], a), 1e-3)
    if m in ("recency", "channel"):                                                         # score of "everything before run s no longer holds" by the prediction of the last two runs
        sc = []
        for s in range(n):
            q = []
            for k in (n - 1, n - 2):
                a = np.where((np.arange(n) >= s) & (np.arange(n) != k), 1.0, 0.0)[:, None] * np.ones(C)
                e = B.miss(B.solve(a, n), k)
                q.append(e if m == "channel" else np.full(C, e.mean()))
            sc.append(np.mean(q, 0))
        l = -th[0] * np.array(sc) + th[1] * (np.arange(n) == 0)[:, None]                      # [n,C]
        p = np.exp(l - l.max(0))
        a = np.cumsum(p / p.sum(0), 0)
        return a + (1 - a) * min(th[2], 0.9)
    if m in ("run", "part"):                                                                # how well is run k predicted by a belief from the others, compared with how well runs are predicted typically
        a = one if prior is None else prior
        for _ in range(2):
            M = np.stack([B.miss(B.solve((a if prior is None else a * prior) * (np.arange(n) != k)[:, None], n), k) for k in range(n)])
            if m == "run":
                M = M.mean(1, keepdims=True) * np.ones(C)
            z = M - np.median(M, 0)
            a = 1 / (1 + np.exp(np.clip(th[0] * (z - th[1] / 2), -30, 30)))
            a = np.maximum(a, 1e-3)
        return a
    if m == "regimes":                                                                      # runs are grouped by which of them predict each other; the group of the latest runs is in force
        a = np.zeros((n, C))
        base = np.stack([[B.miss(B.solve((np.arange(n) == j)[:, None] * one, n), k).mean() for j in range(n)] for k in (n - 1,)]).mean(0)                        # does run j alone predict the latest?
        zero = B.miss(np.zeros_like(B.g[0]), n - 1).mean()
        q = -th[0] * (base - np.minimum(base[:-1].min() if n > 1 else base.min(), zero) - th[1] / 2)
        a[:] = (1 / (1 + np.exp(-np.clip(q, -30, 30))))[:, None]
        a[n - 1] = 1.0
        return np.maximum(a, 0.02)
    raise KeyError(m)


def belief(m, B, n, th):
    if m != "robust":
        return B.solve(weights(m, B, n, th), n)
    c = B.solve(np.ones((n, B.h["N"])), n)
    for _ in range(3):
        A, g = np.zeros_like(B.A[0]), np.zeros_like(B.g[0])
        for k in range(n):
            e2 = (B.r[k] - np.einsum("tcp,cp->tc", B.X[k], c)) ** 2 * B.w0[k]
            w = B.w0[k] * (th[0] + 1) / (th[0] + e2)
            A += np.einsum("tcp,tcq,tc->cpq", B.X[k], B.X[k], w)
            g += np.einsum("tcp,tc,tc->cp", B.X[k], B.r[k], w)
        c = B.solve(np.zeros((n, B.h["N"])), n, (A, g))
    return c


def error(B, c):
    """Whole courses of the questions under today's law."""
    h, j = B.h, B.h["judge"]
    y, C = j.y0 / h["size"], h["N"]
    Y = np.concatenate([q["y"] for q in h["runs"]])
    lo, hi = Y.min(0), Y.max(0)
    d = hi - lo + 1e-3
    a, m, out = 1 - np.exp(-h["dt"] / B.net.tau), np.zeros((len(y), C + h["M"], 2), np.float32), [y]
    for t in range(h["T"]):
        x = np.concatenate([y, j.U[:, t]], 1).astype(np.float32)
        m = m + a * (x[..., None] - m)
        y = np.clip(y + h["dt"] * np.einsum("bcp,cp->bc", B.net.feats(x, m, C), c), lo - d, hi + d)
        out.append(y)
    return float(np.log(np.mean(j.errors(np.stack(out, 1) * h["size"]) ** 2) + 0.01))


def cases(split, per, first=0, kinds=KINDS):
    for f in L.families(split):
        for i in range(first, first + per):
            for k in kinds:
                h = history(split, f, i, k)
                if h:
                    yield h


def tune(net, seed=0, tries=14, per=1, families=12):
    """A few numbers per rule, chosen on practice worlds."""
    pr, r = H.Prior(net), rng("tune revision", seed)
    F = [L.families("train")[i] for i in r.permutation(len(L.families("train")))[:families]]
    B = [Belief(h, pr) for f in F for i in range(per) for k in KINDS if (h := history("train", f, i, k))]
    out = {}
    for m in METHODS:
        best = (9e9, START[m])
        for q in range(tries if START[m] else 1):
            th = START[m] if q == 0 else (np.array(START[m]) * np.exp(r.normal(0, 0.7, len(START[m])))).tolist()
            v = float(np.mean([error(b, belief(m, b, n, th)) for b in B for n in (4, 10)]))
            best = min(best, (v, th))
        out[m] = {"numbers": best[1], "practice": round(best[0], 4)}
    return out


def study(net, numbers, split="dev", per=2, first=0, ns=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)):
    """Error about today's law after every run; how much weight correct and wrong evidence keeps."""
    from .rec import result
    TH = {m: v["numbers"] for m, v in (result(numbers) if isinstance(numbers, str) else numbers).items()}
    pr, rows = H.Prior(net), []
    for h in cases(split, per, first):
        b = Belief(h, pr)
        row = {"family": h["family"], "kind": h["kind"], "changed": h["changed"], "e": {}, "good evidence kept": {}, "wrong evidence kept": {}}
        for m in METHODS:
            row["e"][m] = [round(error(b, belief(m, b, n, TH[m])), 4) for n in ns]
            if m != "robust":
                a, ok = weights(m, b, 10, TH[m]), h["ok"][:10]
                row["good evidence kept"][m] = round(float(a[ok].mean()), 3)
                row["wrong evidence kept"][m] = round(float(a[~ok].mean()), 3) if (~ok).any() else None
        rows.append(row)
    return {"rows": rows, "ns": list(ns)}
