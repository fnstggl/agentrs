"""Learning problems as episodes: a few labelled rows to learn from, and independent rows to be judged on.

Two origins. ``Bank``: real tables (which tables belong to training, development and final use is fixed in ``sources.SPLIT``); every column can serve as
the target, so one table gives many problems. ``synth``: functions composed from seven kinds of mechanisms, with six more kinds held out.
All problems have at most ``D`` inputs and ``C`` classes; order of inputs and names of classes are random, so neither carries information.

Order of operations (review R000004/F11): raw rows are split first. Which problem is accepted, what the classes are, which inputs and categories exist,
means and scales are functions of the labelled rows alone. Judging rows are drawn from other blocks by a stream of their own and touch nothing else.
Every problem has its own stream, so a change in one cannot shift another.
"""
from __future__ import annotations

import hashlib
import os
import re

import numpy as np

from . import sources as S

D, C, POOL = 20, 5, 128
TRAIN_FAM = ("linear", "additive", "pair", "mlp", "tree", "radial", "periodic")
HELD_FAM = ("gate3", "power", "density", "maxplus", "parity3", "rational")
_ID = re.compile(r"^(.*[._ ]?id|obs|rownames?|case|index|seqn|newid)$", re.I)                 # row names are recognised by their column name only, never by their values


def manifest(split):
    """Digest of every raw file behind a split."""
    out = {}
    for t in S.SPLIT[split]:
        if t.startswith("tab:") and t != "tab:cancer":
            p = os.path.join(S.CACHE, "pydataset", "resources", "rdata", "csv", *t[4:].split("/")) + ".csv"
            out[t[4:]] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    return out


def encode(v):
    """Names -> numbers that depend on the name alone (48 bits of its hash), so that no other row, a judging row least of all, can change them or their order. -1 = missing."""
    import pandas as pd
    code, names = pd.factorize(v)
    num = np.array([int.from_bytes(hashlib.sha256(str(x).encode()).digest()[:6], "big") for x in names] + [-1], float)
    if len(np.unique(num)) != len(num):
        raise RuntimeError("two names with one number")
    return num[code]


class Bank:
    """Raw columns of real tables; nothing is estimated here. ``part``: 'all' rows, or 0 = 70% of the blocks (experience), 1 = the rest (new rows of known tables)."""

    def __init__(self, split, names=None):
        self.tabs = [self._load(name) for name in names or [s[4:] for s in S.SPLIT[split] if s.startswith("tab:") and s != "tab:cancer"]]

    @staticmethod
    def _load(name):
        import pandas as pd
        d = S._table(name)
        if len(d) > 6000:
            s = int(S.rng("bank", name).integers(0, len(d) - 6000))
            d = d.iloc[s:s + 6000]
        cols = []
        for c in d.columns:
            if _ID.match(str(c)):
                continue
            v = d[c]
            if pd.api.types.is_numeric_dtype(v):
                a = v.astype(float).to_numpy(copy=True)
                cols.append(("num", np.where(np.isfinite(a), a, np.nan)))
            else:
                cols.append(("cat", encode(v)))
        return {"name": name, "cols": cols, "block": np.arange(len(d)) // S.BLOCK}

    def draw(self, key, n, q, part="all", table=None, least=3):
        """One problem. Returns {X [n+q, d] with nan for missing, y, k, tag, ids}; the first n rows are for learning."""
        r = S.rng(*key, "learn")
        for _ in range(400):
            t = self.tabs[int(r.integers(len(self.tabs))) if table is None else table]
            nb = int(t["block"].max()) + 1
            hold, cut = S.rng("part", t["name"]).permutation(nb), int(0.7 * nb)
            b = S.rng(*key, "split", t["name"]).permutation({"all": hold, 0: hold[:cut], 1: hold[cut:]}[part])   # the same split in every attempt: a judging row must not decide which attempt is accepted
            h = min(max(1, round(len(b) * n / (n + q))), len(b) - 1)
            j, most = int(r.integers(len(t["cols"]))), int(r.integers(2, C + 1))
            kind, v = t["cols"][j]
            there = np.isfinite(v) if kind == "num" else v >= 0
            ia = np.flatnonzero(np.isin(t["block"], b[:h]) & there)
            if len(ia) < n:
                continue
            ia = r.permutation(ia)[:n]
            f = _question(kind, v[ia], most)
            if f is None:
                continue
            ya, k = f(v[ia]), f.k
            c = np.bincount(ya, minlength=k)
            if (c > 0).sum() < 2 or c.max() > 0.86 * n or len(np.unique(ya[:8])) < 2:
                continue
            want, make = int(r.integers(least, D + 1)), []
            for i in r.permutation(len(t["cols"])):                                          # inputs: decided by the learning rows
                if i == j or len(make) >= want:
                    continue
                kd, u = t["cols"][i]
                if kd == "num":
                    g = u[ia]
                    if np.isfinite(g).sum() > 1 and np.nanstd(g) > 1e-9:
                        make.append((i, None))
                else:
                    top, m = np.unique(u[ia][u[ia] >= 0], return_counts=True)
                    if len(top) > 1:
                        make += [(i, x) for x in top[np.argsort(-m, kind="stable")][:5 if len(top) != 2 else 1]]
            if len(make) < least:
                continue
            make = make[:D]
            rq = S.rng(*key, "judge")                                                          # from here on nothing can change the problem any more
            ib = np.flatnonzero(np.isin(t["block"], b[h:]) & there)
            if len(ib) == 0:
                raise RuntimeError(f"no judging rows in {t['name']}")
            ib = rq.permutation(ib)
            take = lambda ix: np.stack([t["cols"][i][1][ix] if x is None else (t["cols"][i][1][ix] == x).astype(float) for i, x in make], 1)
            row = lambda ix: [a.tobytes() for a in np.nan_to_num(np.column_stack([take(ix), v[ix]]), nan=-9.87e30)]
            known = set(row(ia))                                                              # a judging row that repeats a learning row exactly tests memory, not learning
            fresh = np.zeros(0, int)
            for s in range(0, len(ib), 3 * q):
                part_ = ib[s:s + 3 * q]
                fresh = np.concatenate([fresh, part_[np.array([a not in known for a in row(part_)])]])
                if len(fresh) >= q:
                    break
            repeats = len(fresh) == 0                                                         # every judging row repeats a learning row: kept (dropping it would let judging rows choose problems) and marked
            ib = ib if repeats else fresh
            ib = ib[:q] if len(ib) >= q else np.concatenate([ib, rq.choice(ib, q - len(ib))])
            ix = np.concatenate([ia, ib])
            X = take(ix)
            return {"X": X, "y": f(v[ix]), "k": k, "tag": "real:" + t["name"], "ids": ix, "table": t["name"], "target": j, "judge_blocks": b[h:], "repeats": repeats}
        raise RuntimeError("no problem found")


def _question(kind, v, most):
    """Class definition from the learning rows ``v``: a function of raw values, defined for every value that may appear later."""
    if kind == "num":
        u = np.unique(v)
        e = (u[1:] if len(u) <= C else np.unique(np.quantile(v, np.linspace(0, 1, most + 1)[1:-1])))
        e = e[e > u[0]]
        if len(e) == 0:
            return None
        f = lambda x: np.searchsorted(e, x, side="right")
        f.k = len(e) + 1
        return f
    top, m = np.unique(v, return_counts=True)
    o = np.argsort(-m, kind="stable")
    top, m = top[o], m[o]
    own = top[m >= 2][:C - 1]
    if len(own) == 0 or (len(own) == len(top) == 1):
        return None
    if len(own) == len(top):                                                                 # the rarest class also takes every name never met while learning
        own = own[:-1]
    f = lambda x: np.where((x[:, None] == own[None]).any(1), (x[:, None] == own[None]).argmax(1), len(own))
    f.k = len(own) + 1
    return f


REF = 256                                                                                    # extra rows that only fix scales and thresholds of an invented function; never shown, never judged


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
    return X / (X[-REF:].std(0) + 1e-6)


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


def synth(key, n, q, fams=TRAIN_FAM, d=None, least=3):
    r = S.rng(*key, "synth")
    fam = str(fams[int(r.integers(len(fams)))])
    m = n + q + REF
    for _ in range(100):
        d_ = d or int(r.integers(least, D + 1))
        X = _inputs(r, m, d_)
        k = int(r.integers(2, C + 1))
        if r.random() < 0.7:
            s = _score(fam, r, X)
            s = (s - s[-REF:].mean()) / (s[-REF:].std() + 1e-9) + r.choice([0, 0.1, 0.4]) * r.normal(0, 1, m)
            e = np.sort(r.uniform(0.1, 0.9, k - 1)) if r.random() < 0.5 else np.linspace(0, 1, k + 1)[1:-1]
            y = np.searchsorted(np.quantile(s[-REF:], e), s)
        else:
            s = np.stack([_score(fam, r, X) for _ in range(k)], 1)
            s = (s - s[-REF:].mean(0)) / (s[-REF:].std(0) + 1e-9)
            y = (s + r.gumbel(0, 1, s.shape) * r.choice([0.02, 0.2])).argmax(1)
        c = np.bincount(y[:n], minlength=k)
        if c.max() <= 0.86 * n and len(np.unique(y[:8])) >= 2:
            return {"X": X[:n + q], "y": y[:n + q], "k": k, "tag": "synth:" + fam, "ids": np.arange(n + q), "table": fam, "target": -1}
    raise RuntimeError(fam)


def pack(items, N, n=None):
    """Problems -> arrays. ``N`` learning rows were drawn, the first ``n`` of them are used; missing values and scales come from those n only."""
    n = n or N
    B, q = len(items), len(items[0]["y"]) - N
    X, y, d, k = np.zeros((B, n + q, D), np.float32), np.zeros((B, n + q), np.int64), np.zeros(B, np.int64), np.zeros(B, np.int64)
    ix = np.r_[np.arange(n), np.arange(N, N + q)]
    for i, it in enumerate(items):
        x = it["X"][ix].astype(float)
        have = np.isfinite(x[:n])
        cnt = np.maximum(have.sum(0), 1)
        mu = np.where(have, x[:n], 0).sum(0) / cnt
        x = np.where(np.isfinite(x), x, mu)
        sd = x[:n].std(0)
        flat = sd < 1e-9 * np.maximum(1, np.abs(mu))
        X[i, :, :x.shape[1]] = np.where(flat, 0, np.clip((x - mu) / np.where(flat, 1, sd), -5, 5))
        y[i], d[i], k[i] = it["y"][ix], x.shape[1], it["k"]
    return {"X": X[:, :n], "y": y[:, :n], "Xq": X[:, n:], "yq": y[:, n:], "d": d, "k": k, "tag": [t["tag"] for t in items]}


def overlap(items, N):
    """For the evaluator only (R000006/F19): how many judging rows of every problem do not repeat one of its ``N`` learning rows, and how many different ones there are.
    A problem without any new row tests memory; one new row drawn 64 times is one observation."""
    out = []
    for it in items:
        rows = [a.tobytes() for a in np.nan_to_num(np.column_stack([np.asarray(it["X"], float), np.asarray(it["y"], float)]), nan=-9.87e30)]
        new = [r for r in rows[N:] if r not in set(rows[:N])]
        out.append({"judged": len(rows) - N, "novel": len(new), "distinct": len(set(new)), "source": f"{it['table']}|{it['target']}"})
    return out


def shuffle(it, r):
    return dict(it, X=it["X"][:, r.permutation(it["X"].shape[1])], y=r.permutation(it["k"])[it["y"]])


def items(key, B, n, q, mix, bank=None, part=0, fams=TRAIN_FAM, least=3):
    """``mix``: share of real tables. Problem i depends on (key, i) only."""
    out = []
    for i in range(B):
        k = ("episode", *key, i)
        r = S.rng(*k, "names")
        out.append(shuffle(bank.draw(k, n, q, part, least=least) if r.random() < mix else synth(k, n, q, fams, least=least), r))
    return out


def batch(key, B, n, q, mix, bank=None, part=0, fams=TRAIN_FAM, wrong=False):
    """``wrong``: labels drawn from another problem of the batch (a control without anything to learn)."""
    it = items(key, B, n, q, mix, bank, part, fams)
    if wrong:
        it = [dict(t, y=it[(i + 1) % B]["y"], k=it[(i + 1) % B]["k"]) for i, t in enumerate(it)]
    return pack(it, n)
