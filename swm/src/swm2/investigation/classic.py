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
    out, t = {"tag": ex.tag, "unit": ex.unit, "ids": ex.ids, "content": ex.content}, {}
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


def _right(f, e):
    """Probability a forecast gives to the right answers [B, q]."""
    out = []
    for i in range(len(e["yq"])):
        y = e["yq"][i].numpy()
        p = np.clip(f(i, e["Xq"][i].numpy()), 0, 1)
        out.append(p[np.arange(len(y)), y])
    return np.array(out)


def shares_of(P, rounds=2000):
    """The convex weights of forecasts P [members, ...] with the least mean log loss (a convex problem; expectation maximisation reaches its optimum)."""
    P = P.reshape(len(P), -1).clip(1e-12)
    w = np.full(len(P), 1 / len(P))
    for _ in range(rounds):
        new = (w[:, None] * P / (w @ P)).mean(1)
        if np.abs(new - w).max() < 1e-7:
            break
        w = new
    return w


def _member(kind, a, ep):
    if kind != "network":
        return learner(kind, a, ep)
    z, T, h = a
    return network(*M.ordinary(ep, np.array(z), (T,), h, seed=0, members=4)[T], ep, 0.0)


def crowd(n, origin="tables", B=256, nets=30):
    """The strongest conventional opponent: all settings of all learners, ``nets`` ordinary networks with settings of their own and the class shares, mixed with the best weights on ``B`` practice problems.
    (``tune`` allowed at most 0.6 of the class shares, and at 8 rows every learner sat at that edge: ledger V37.)"""
    import json
    import os
    t0, ex, r = time.time(), Practice(n, B, salt="crowd", mix=float(origin == "tables")), S.rng("crowd", n, origin)
    ep, mem = ex.public(n), [(k, a) for k, g in SK.items() for a in g] + [("shares", {})]
    c = json.load(open(os.path.join(M.RUNS, f"classic_{origin}_{n}.json")))["network"] if os.path.exists(os.path.join(M.RUNS, f"classic_{origin}_{n}.json")) else None
    mem += [("network", (c[1], c[2], c[3]))] if c else []
    for _ in range(nets):
        z, base = r.uniform(-1, 1, R.D), R.inverse(lr=1e-3).numpy()
        for i, nm in enumerate(R.NAMES):
            if nm not in ("lr", "beta1", "decay", "warmup", "cool"):
                z[i] = base[i]
        mem.append(("network", (z.round(4).tolist(), int(r.choice([4, 8, 16, 32, 64, 128])), int(r.choice([24, 48, 96])))))
    P = np.array([_right(_member(k, a, ep), ep) for k, a in mem])
    w = shares_of(P)
    single = -np.log(P.clip(1e-4)).mean((1, 2))
    keep = [i for i in np.argsort(-w) if w[i] > 2e-3]
    out = {"members": [[mem[i][0], mem[i][1], float(w[i] / w[keep].sum())] for i in keep], "practice": round(float(-np.log(w @ P.reshape(len(P), -1)).mean()), 4), "best_single": round(float(single.min()), 4),
           "shares_alone": round(float(single[[m[0] for m in mem].index("shares")]), 4), "tried": len(mem), "B": B, "seconds": round(time.time() - t0)}
    M.save(f"crowd_{origin}_{n}", out)
    print("crowd", origin, n, {k: v for k, v in out.items() if k != "members"}, [(m[0], round(m[2], 3)) for m in out["members"]], flush=True)


def choice(members):
    """Digest of the chosen mixture: the examination names the choice it used (R000023/F69)."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(members, sort_keys=True).encode()).hexdigest()[:16]


def compare_crowd(kind, n, B=128, salt=0):
    import json
    import os
    ex = X.Exam(kind, B, salt)
    pub, c = ex.public(n), json.load(open(os.path.join(M.RUNS, f"crowd_{'mech' if 'mech' in kind else 'tables'}_{n}.json")))
    t0, F = time.process_time(), [(_member(k, a, pub), w) for k, a, w in c["members"]]
    l, a = ex.grade_forecast(n, lambda i, Xq: sum(w * f(i, Xq) for f, w in F))
    M.save(f"cmp_crowd_{kind}_{n}_{salt}", {"ids": ex.ids, "content": ex.content, "unit": ex.unit, "tag": ex.tag, "crowd": l.round(5).tolist(), "crowd.acc": a.round(4).tolist(), "chosen": choice(c["members"]), "practice": c["practice"], "cpu": round(time.process_time() - t0, 2)})
    print("crowd", kind, n, salt, round(float(l.mean()), 4), flush=True)
