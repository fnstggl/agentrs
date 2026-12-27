"""Learning problems as episodes: a few labelled rows to learn from, and independent rows to be judged on.

Two origins. ``Bank``: real tables (which tables belong to training, development and final use is fixed in ``sources.SPLIT``); every column can serve as
the target, so one table gives many problems. ``synth``: functions composed from seven kinds of mechanisms, with six more kinds held out.
All problems have at most ``D`` inputs and ``C`` classes; order of inputs and names of classes are random, so neither carries information.
"""
from __future__ import annotations

import os
import pickle

import numpy as np

from . import sources as S

D, C = 20, 5
TRAIN_FAM = ("linear", "additive", "pair", "mlp", "tree", "radial", "periodic")
HELD_FAM = ("gate3", "power", "density", "maxplus", "parity3", "rational")


class Bank:
    """Real tables as numbers. ``part``: 'all' rows, or 0 = first 70% of the blocks (experience), 1 = the rest (new rows of known tables)."""

    def __init__(self, split, names=None):
        self.tabs = []
        for name in names or [s[4:] for s in S.SPLIT[split] if s.startswith("tab:") and s != "tab:cancer"]:
            self.tabs.append(self._load(name))

    @staticmethod
    def _load(name):
        import pandas as pd
        p = os.path.join(S.CACHE, "bank", name.replace("/", "_") + ".pkl")
        if os.path.exists(p):
            return pickle.load(open(p, "rb"))
        d = S._table(name)
        if len(d) > 6000:
            s = int(S.rng("bank", name).integers(0, len(d) - 6000))
            d = d.iloc[s:s + 6000]
        d = d.reset_index(drop=True)
        F, owner, cols = [], [], []
        for c in d.columns:
            v = d[c]
            if v.nunique() < 2:
                continue
            if pd.api.types.is_numeric_dtype(v):
                a = v.astype(float).values
                if len(np.unique(a)) > 0.9 * len(a) and np.all(np.diff(a) >= 0):
                    continue
                cols.append(("num", a))
                a = np.where(np.isfinite(a), a, np.nan)
                q = np.nanquantile(a, [0.005, 0.995])
                a = np.clip(np.where(np.isnan(a), np.nanmean(a), a), *q)
                F.append(a[:, None])
                owner.append(len(cols) - 1)
            else:
                s = v.astype(str)
                top = list(s.value_counts().index[:5])
                if s.value_counts().iloc[0] > 0.98 * len(s) or s.nunique() > 0.5 * len(s):
                    continue
                cols.append(("cat", np.array([top.index(x) if x in top else -1 for x in s])))
                F.append(np.stack([(s == q).values.astype(float) for q in top], 1))
                owner += [len(cols) - 1] * len(top)
        F = np.concatenate(F, 1).astype(np.float32)
        n = len(F)
        out = {"name": name, "F": F, "owner": np.array(owner), "cols": cols, "block": np.arange(n) // S.BLOCK}
        os.makedirs(os.path.dirname(p), exist_ok=True)
        pickle.dump(out, open(p, "wb"))
        return out

    def draw(self, r, n, q, part="all", table=None):
        """One problem: (X [n+q, d], y [n+q], k, tag). Learning rows and judging rows come from different blocks of neighbours."""
        for _ in range(200):
            t = self.tabs[int(r.integers(len(self.tabs))) if table is None else table]
            nb = int(t["block"].max()) + 1
            cut = int(0.7 * nb)
            hold = S.rng("part", t["name"]).permutation(nb)
            blocks = {"all": hold, 0: hold[:cut], 1: hold[cut:]}[part]
            j = int(r.integers(len(t["cols"])))
            kind, v = t["cols"][j]
            b = r.permutation(blocks)
            h = max(1, len(b) * n // (n + q))
            sa, sb = np.isin(t["block"], b[:h]), np.isin(t["block"], b[h:])
            if kind == "num":
                fin = np.isfinite(v)
                u = np.unique(v[fin])
                if len(u) <= C:
                    y = np.searchsorted(u, np.where(fin, v, u[0]))
                    k = len(u)
                else:
                    k = int(r.integers(2, C + 1))
                    e = np.unique(np.quantile(v[fin & sa], np.linspace(0, 1, k + 1)[1:-1])) if (fin & sa).any() else u[:1]
                    y, k = np.searchsorted(e, np.where(fin, v, u[0]), side="right"), len(e) + 1
                ok = fin
            else:
                y, ok, k = np.maximum(v, 0), v >= 0, int(v.max()) + 1
            ia, ib = np.flatnonzero(sa & ok), np.flatnonzero(sb & ok)
            if len(ia) < n or len(ib) < q:
                continue
            ix = np.concatenate([r.permutation(ia)[:n], r.permutation(ib)[:q]])
            y = y[ix]
            f = np.bincount(y, minlength=k) / len(y)
            if k < 2 or f.max() > 0.85 or len(np.unique(y[:n])) < 2:
                continue
            f = np.flatnonzero(t["owner"] != j)
            f = r.permutation(f)[:int(r.integers(3, D + 1))]
            return t["F"][np.ix_(ix, f)], y, k, "real:" + t["name"]
        raise RuntimeError("no problem found")


def _inputs(r, n, d):
    k = r.integers(4)
    X = r.normal(0, 1, (n, d))
    if k == 1:
        X = X @ (r.normal(0, 1, (d, d)) * (r.random((d, d)) < 0.3) + np.eye(d))
    elif k == 2:
        X = r.uniform(-1.7, 1.7, (n, d))
    elif k == 3:
        c = r.normal(0, 1.5, (int(r.integers(2, 6)), d))
        X = c[r.integers(0, len(c), n)] + 0.7 * X
    m = r.random(d) < 0.25                                                                   # some inputs take few values
    X[:, m] = np.round(X[:, m] * 1.2)
    return X / (X.std(0) + 1e-6)


def _score(fam, r, X):
    """One real-valued function of the inputs."""
    n, d = X.shape
    s = int(min(d, r.integers(2, 7)))
    I = r.permutation(d)[:max(s, 3)] if d >= 3 else np.arange(d)
    Z = X[:, I]
    m = Z.shape[1]
    if fam == "linear":
        return Z @ r.normal(0, 1, m)
    if fam == "additive":
        return sum(r.normal() * np.tanh(3 * r.normal() * (Z[:, i] - r.normal() * 0.5)) + 0.7 * r.normal() * Z[:, i] ** 2 * (r.random() < 0.5) for i in range(m))
    if fam == "pair":
        return sum(r.normal() * Z[:, i] * Z[:, j] for i, j in [r.permutation(m)[:2] for _ in range(int(r.integers(1, 4)))]) + 0.5 * Z @ r.normal(0, 1, m) * (r.random() < 0.5)
    if fam == "mlp":
        h = int(r.integers(3, 16))
        return np.tanh(X @ r.normal(0, 1.5 / np.sqrt(d) + 0.3, (d, h)) + r.normal(0, 1, h)) @ r.normal(0, 1, h)
    if fam == "tree":
        out = np.zeros(n)
        for _ in range(int(r.integers(1, 4))):
            node = np.zeros(n, int)
            for _ in range(int(r.integers(2, 5))):
                i = r.integers(0, m, 32)
                t = r.normal(0, 0.8, 32)
                node = 2 * node + (Z[np.arange(n), i[node % 32]] > t[node % 32])
            out += r.normal(0, 1, 64)[node % 64]
        return out + 1e-3 * Z[:, 0]
    if fam == "radial":
        c = r.normal(0, 1, (int(r.integers(1, 5)), m))
        return sum(r.normal() * np.exp(-((Z - q) ** 2).sum(1) / (m * 0.7)) for q in c)
    if fam == "periodic":
        return np.sin(r.uniform(1.5, 4) * (Z[:, :2] @ r.normal(0, 1, Z[:, :2].shape[1])) + r.uniform(0, 6)) + 0.3 * Z[:, -1]
    if fam == "gate3":                                                                       # a pair interacts only while a third input is above a threshold
        return Z[:, 0] * Z[:, 1 % m] * (Z[:, 2 % m] > r.normal() * 0.5) * 2 + 0.2 * Z[:, 0]
    if fam == "power":
        p = r.uniform(1.5, 3.5)
        return sum(r.choice([-1, 1]) * np.sign(Z[:, i]) ** int(r.integers(0, 2)) * np.abs(Z[:, i]) ** p for i in range(2))
    if fam == "density":                                                                     # how many inputs lie in a window
        return (np.abs(Z - r.normal(0, 0.5)) < r.uniform(0.4, 1.0)).sum(1) + 0.1 * Z[:, 0]
    if fam == "maxplus":
        return np.max(Z * r.choice([-1, 1], m) + r.normal(0, 0.5, m), 1)
    if fam == "parity3":
        return np.sign(Z[:, 0] * Z[:, 1 % m] * Z[:, 2 % m]) + 0.1 * Z[:, 0]
    if fam == "rational":
        return (Z[:, 0] + r.normal() * 0.5) / (0.3 + Z[:, 1 % m] ** 2)
    raise ValueError(fam)


def synth(r, n, q, fams=TRAIN_FAM, d=None):
    fam = str(fams[int(r.integers(len(fams)))])
    for _ in range(50):
        d_ = d or int(r.integers(3, D + 1))
        X = _inputs(r, n + q, d_)
        k = int(r.integers(2, C + 1))
        if r.random() < 0.7:
            s = _score(fam, r, X)
            s = (s - s.mean()) / (s.std() + 1e-9) + r.choice([0, 0.1, 0.4]) * r.normal(0, 1, n + q)
            e = np.sort(r.uniform(0.1, 0.9, k - 1)) if r.random() < 0.5 else np.linspace(0, 1, k + 1)[1:-1]
            y = np.searchsorted(np.quantile(s, e), s)
        else:
            s = np.stack([_score(fam, r, X) for _ in range(k)], 1)
            s = (s - s.mean(0)) / (s.std(0) + 1e-9)
            y = (s + r.gumbel(0, 1, s.shape) * r.choice([0.02, 0.2])).argmax(1)
        f = np.bincount(y, minlength=k) / len(y)
        if f.max() < 0.85 and len(np.unique(y[:n])) >= 2:
            return X, y, k, "synth:" + fam
    raise RuntimeError(fam)


def pack(items, n):
    """Problems -> arrays with common size. Inputs are scaled with the learning rows only; order of inputs and class names are shuffled by the caller's stream."""
    B, m = len(items), len(items[0][1])
    X, y, d, k = np.zeros((B, m, D), np.float32), np.zeros((B, m), np.int64), np.zeros(B, np.int64), np.zeros(B, np.int64)
    for i, (x, t, c, _) in enumerate(items):
        mu, sd = x[:n].mean(0), x[:n].std(0)
        X[i, :, :x.shape[1]] = np.clip((x - mu) / np.where(sd < 1e-6, 1.0, sd), -5, 5)
        y[i], d[i], k[i] = t, x.shape[1], c
    return {"X": X[:, :n], "y": y[:, :n], "Xq": X[:, n:], "yq": y[:, n:], "d": d, "k": k, "tag": [t[3] for t in items]}


def shuffle(item, r):
    x, y, k, t = item
    return x[:, r.permutation(x.shape[1])], r.permutation(k)[y], k, t


def batch(key, B, n, q, mix, bank=None, part=0, fams=TRAIN_FAM, wrong=False):
    """``mix``: share of real tables. ``wrong``: labels drawn from another problem of the batch (a control without anything to learn)."""
    r = S.rng("episodes", *key)
    it = [shuffle(bank.draw(r, n, q, part) if r.random() < mix else synth(r, n, q, fams), r) for _ in range(B)]
    if wrong:
        it = [(x, it[(i + 1) % B][1], it[(i + 1) % B][2], t) for i, (x, _, _, t) in enumerate(it)]
    return pack(it, n)
