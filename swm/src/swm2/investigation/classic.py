"""Conventional learners on the same rows. Every setting is chosen per number of labelled rows AND per origin (real tables, invented functions) on practice
problems, never on the evaluated ones; the investigator gets no such choice. The number of tries is fixed, not the time."""
from __future__ import annotations

import time
import warnings

import numpy as np
import torch

from . import episodes as E
from . import exam as X
from . import investigator as I
from . import meta as M
from . import rule as R
from . import sources as S

SK = {"logistic": [dict(C=c) for c in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)], "forest": [dict(min_samples_leaf=l, max_features=f) for l in (1, 3, 8) for f in ("sqrt", 0.6)],
      "boosting": [dict(learning_rate=a, max_iter=b, min_samples_leaf=c) for a, b, c in ((0.05, 40, 5), (0.1, 60, 10), (0.05, 100, 20), (0.03, 30, 10))], "neighbours": [dict(n_neighbors=k) for k in (3, 7, 15, 30)],
      "process": [dict(l=l) for l in (0.7, 1.5, 3.0)]}


def _make(kind, a, n):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import RBF
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    if kind == "logistic":
        return LogisticRegression(max_iter=300, **a)
    if kind == "forest":
        return RandomForestClassifier(100, random_state=0, **a)
    if kind == "boosting":
        return HistGradientBoostingClassifier(random_state=0, early_stopping=False, **a)
    if kind == "neighbours":
        return KNeighborsClassifier(min(a["n_neighbors"], n - 1), weights="distance")
    return GaussianProcessClassifier(RBF(a["l"] * 3), optimizer=None)


def learner(kind, a, pub, shrink=0.0):
    """Fit on the learning rows; returns forecast(i, X). Forecasts are mixed with the class shares (add-one) by ``shrink``, which helps every method at few rows."""
    XX, y, k, d = (pub[q].numpy() for q in ("X", "y", "k", "d"))
    n, made = y.shape[1], {}

    def f(i, Xq):
        p = np.tile((np.bincount(y[i], minlength=k[i]) + 1) / (n + k[i]), (len(Xq), 1))
        if kind == "shares" or len(np.unique(y[i])) < 2:
            return p
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if i not in made:
                made[i] = _make(kind, a, n).fit(XX[i][:, :d[i]], y[i])
            q = np.zeros_like(p)
            q[:, made[i].classes_] = made[i].predict_proba(Xq[:, :d[i]])
        return (1 - shrink) * q + shrink * p
    return f


def network(P, w, pub, shrink):
    """Forecast of averaged networks, mixed with the class shares like everybody else's."""
    base, K = learner("shares", {}, pub), w.shape[1]
    have = I.classes(pub)

    def f(i, Xq):
        with torch.no_grad():
            z = I.CH.forward([p[i * K:(i + 1) * K] for p in P], torch.as_tensor(Xq, dtype=torch.float32)[None].expand(K, -1, -1), have[i:i + 1].expand(K, -1))
            q = (torch.softmax(z, -1) * w[i].exp()[:, None, None]).sum(0).numpy()[:, :int(pub["k"][i])]
        return (1 - shrink) * q + shrink * base(i, Xq)
    return f


class Practice:
    """Problems for choosing settings: practice rows of practice tables, same interface as an exam."""

    def __init__(self, n, B=64, q=128, salt="tune", mix=1.0):
        self.e, self.B = I.tensors(E.batch((salt, n), B, n, q, mix, _bank(), 0)), B

    def public(self, n):
        return self.e

    def grade_forecast(self, n, f):
        L, A = np.zeros(self.B), np.zeros(self.B)
        for i in range(self.B):
            y = self.e["yq"][i].numpy()
            p = np.clip(f(i, self.e["Xq"][i].numpy()), 1e-4, 1)
            p = p / p.sum(1, keepdims=True)
            L[i], A[i] = -np.log(p[np.arange(len(y)), y]).mean(), (p.argmax(1) == y).mean()
        return L, A

    @torch.no_grad()
    def grade(self, n, P, w):
        l = I.mixture(I.logp(P, self.e["Xq"], self.e, w.shape[1]), w, self.e["yq"])
        return l.numpy(), None


_TRAIN = []


def _bank():
    if not _TRAIN:
        _TRAIN.append(E.Bank("train"))
    return _TRAIN[0]


def tune(n, origin="tables", tries=150, B=48):
    """Best settings at ``n`` rows. Ordinary networks: random search over 5 AdamW settings and the number of updates, for one network and for four averaged ones."""
    ex, out, t0 = Practice(n, B, mix=float(origin == "tables")), {}, time.time()
    ep = ex.public(n)
    for kind, grid in SK.items():
        best = None
        for a in grid:
            for x in (0.05, 0.2, 0.4, 0.6):
                b = float(ex.grade_forecast(n, learner(kind, a, ep, x))[0].mean())
                if best is None or b < best[0]:
                    best = (b, a, x)
        out[kind] = best
    out["shares"] = (float(ex.grade_forecast(n, learner("shares", {}, ep))[0].mean()), {}, 0.0)
    r = S.rng("mlp tuning", n, origin)
    res = []
    for _ in range(tries):
        z = r.uniform(-1, 1, R.D)
        base = R.inverse(lr=1e-3).numpy()
        for i, nm in enumerate(R.NAMES):
            if nm not in ("lr", "beta1", "decay", "warmup", "cool"):
                z[i] = base[i]
        T, h = int(r.choice([4, 8, 16, 32, 64, 128])), int(r.choice([24, 48, 96]))
        P, w = M.ordinary(ep, z, (T,), h, seed=int(r.integers(1000)), members=4)[T]
        for x in (0.0, 0.2, 0.4):
            res.append((float(ex.grade_forecast(n, network(P, w, ep, x))[0].mean()), z.round(4).tolist(), T, h, x))
    res.sort(key=lambda x: x[0])
    out["network"], out["network_tried"] = res[0], len(res)
    M.save(f"classic_{origin}_{n}", out)
    print(n, origin, {k: (v if isinstance(v, int) else round(v[0], 4)) for k, v in out.items()}, res[0][2:], flush=True)


def compare(kind, n, B=128, salt=0):
    """All conventional learners on one set of fixed problems, settings from ``tune``: loss and accuracy per problem, seconds of processor time."""
    import json
    import os
    ex = X.Exam(kind, B, salt)
    pub, c = ex.public(n), json.load(open(os.path.join(M.RUNS, f"classic_{'mech' if 'mech' in kind else 'tables'}_{n}.json")))
    out, t = {"tag": ex.tag, "unit": ex.unit, "ids": ex.ids}, {}
    for k in list(SK) + ["shares"]:
        t0 = time.process_time()
        l, a = ex.grade_forecast(n, learner(k, c[k][1], pub, c[k][2]))
        out[k], out[k + ".acc"], t[k] = l.round(5).tolist(), a.round(4).tolist(), time.process_time() - t0
    _, z, T, h, x = c["network"]
    t0 = time.process_time()
    l, a = ex.grade_forecast(n, network(*M.ordinary(pub, z, (T,), h, members=4)[T], pub, x))
    out["network"], out["network.acc"], t["network"] = l.round(5).tolist(), a.round(4).tolist(), time.process_time() - t0
    out["cpu"], out["network.steps"] = {k: round(v, 3) for k, v in t.items()}, T
    M.save(f"cmp_{kind}_{n}_{salt}", out)
    print(kind, n, {k: round(float(np.mean(out[k])), 4) for k in list(SK) + ["shares", "network"]}, flush=True)
