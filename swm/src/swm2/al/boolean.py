"""Learning Boolean functions from chosen queries: oracles and hypotheses (efficiency program, experiment E2a).

Vectors are uint8 arrays of shape (m, n); bit i of a table index is input i. Labels are 1, 0, or -1 for "don't care".
Inference methods (all fit on exactly the labelled vectors they are given):
    tree    consistent decision tree, highest information gain first
    dnf     greedy sum of products: each uncovered positive is widened while no negative is covered (Occam)
    junta   inputs proven relevant by labelled pairs that differ in one input, then lookup; tree where a pattern was never seen
    vote    majority of eight randomised trees
    fringe  tree on features it builds itself from the last two tests of each path (conjunction and exclusive-or), iterated
"""
from __future__ import annotations

import sys

import numpy as np

sys.setrecursionlimit(20000)


def bits_of(v: int, N: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(v.to_bytes((N + 7) // 8, "little"), dtype=np.uint8), bitorder="little")[:N].astype(bool)


def int_of(b: np.ndarray) -> int:
    return int.from_bytes(np.packbits(b.astype(np.uint8), bitorder="little").tobytes(), "little")


# ---------------------------------------------------------------------------------------------------------------- oracles


class TableOracle:
    """A function given as a full table (on set and cared-for set as integers, bit k = vector k).
    `score`: boolean mask of the held-out scoring vectors; they are never queryable, and only their cared-for vectors are scored."""

    def __init__(self, n: int, on: int, care: int, score: np.ndarray | None = None):
        N = 1 << n
        o, c = bits_of(on, N), bits_of(care, N)
        self.n, self.N = n, N
        self.table = np.where(c, o.astype(np.int8), np.int8(-1))
        self.w = (1 << np.arange(n)).astype(np.int64)
        self.score = np.zeros(N, bool) if score is None else score
        k = np.flatnonzero(c & (self.score if score is not None else True))
        self.eval_X = ((k[:, None] >> np.arange(n)) & 1).astype(np.uint8)
        self.eval_y = o[k].astype(np.uint8)
        self.pool = np.flatnonzero(~self.score)

    def code(self, X: np.ndarray) -> np.ndarray:
        return X.astype(np.int64) @ self.w

    def allowed(self, X: np.ndarray) -> np.ndarray:
        return ~self.score[self.code(X)]

    def vectors(self, codes: np.ndarray) -> np.ndarray:
        return ((np.asarray(codes)[:, None] >> np.arange(self.n)) & 1).astype(np.uint8)

    def ask(self, X: np.ndarray) -> np.ndarray:
        return self.table[self.code(X)]


class NetOracle:
    """A multi-level circuit simulated on demand; scored on fixed random vectors that are never queryable."""

    def __init__(self, net: tuple, out: int, n: int, score_X: np.ndarray, eval_y: np.ndarray | None = None):
        from swm2.sl.bools import simulate
        ins, outs, gates = net
        self._sim, self.net, self.n, self.N, self.pool = simulate, (ins, [outs[out]], gates), n, None, None
        self.eval_X = score_X
        self._forbid = {x.tobytes() for x in score_X}
        self.eval_y = self.ask(self.eval_X).astype(np.uint8) if eval_y is None else eval_y

    def allowed(self, X: np.ndarray) -> np.ndarray:
        return np.array([x.tobytes() not in self._forbid for x in X], bool)

    def ask(self, X: np.ndarray) -> np.ndarray:
        q = len(X)
        if not q:
            return np.zeros(0, np.int8)
        cols = [int_of(X[:, i]) for i in range(self.n)]
        return bits_of(self._sim(self.net, cols, (1 << q) - 1)[0], q).astype(np.int8)


def scores(pred: np.ndarray, y: np.ndarray) -> dict:
    """Balanced error (mean of false-positive and false-negative rates), raw accuracy, exact agreement, worst-class recall."""
    pos, neg = y == 1, y == 0
    rec = [float((pred[m] == y[m]).mean()) for m in (pos, neg) if m.any()]
    return {"berr": round(1 - float(np.mean(rec)), 5) if rec else 0.0, "acc": round(float((pred == y).mean()), 5), "exact": bool((pred == y).all()),
            "worst": round(min(rec), 5) if rec else 1.0}


def balanced_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    pos, neg = y == 1, y == 0
    a = [float((pred[m] == y[m]).mean()) for m in (pos, neg) if m.any()]
    return float(np.mean(a)) if a else 1.0


# ---------------------------------------------------------------------------------------------------------------- features


class Feats:
    """Inputs plus extra features: ('model', hypothesis) is another learned function of the raw inputs;
    ('and', a, va, b, vb) and ('xor', a, b) are built from earlier feature columns."""

    def __init__(self, n: int, extra: list | None = None):
        self.n, self.extra = n, list(extra or [])

    def compute(self, X: np.ndarray) -> np.ndarray:
        out = [X[:, i].astype(bool) for i in range(self.n)]
        for s in self.extra:
            if s[0] == "model":
                out.append(s[1].predict(X).astype(bool))
            elif s[0] == "and":
                out.append((out[s[1]] == s[2]) & (out[s[3]] == s[4]))
            else:
                out.append(out[s[1]] ^ out[s[2]])
        return np.stack(out, 1) if out else np.zeros((len(X), 0), bool)

    def plus(self, more: list) -> "Feats":
        return Feats(self.n, self.extra + list(more))


# ---------------------------------------------------------------------------------------------------------------- tree


def _h(p, n):
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(n > 0, p / np.maximum(n, 1), 0.0)
        e = -(q * np.log2(np.where(q > 0, q, 1)) + (1 - q) * np.log2(np.where(q < 1, 1 - q, 1)))
    return e


class Tree:
    def __init__(self):
        self.feat, self.left, self.right, self.leaf, self.path = [], [], [], [], []

    def predict_F(self, F: np.ndarray) -> np.ndarray:
        out = np.zeros(len(F), np.uint8)
        stack = [(0, np.arange(len(F)))]
        while stack:
            node, idx = stack.pop()
            if not len(idx):
                continue
            if self.leaf[node] >= 0:
                out[idx] = self.leaf[node]
                continue
            m = F[idx, self.feat[node]].astype(bool)
            stack += [(self.left[node], idx[~m]), (self.right[node], idx[m])]
        return out


def fit_tree(F: np.ndarray, y: np.ndarray, rng=None, rand: bool = False) -> Tree:
    F, y = F.astype(bool), y.astype(bool)
    T = Tree()

    def build(idx, path):
        node = len(T.feat)
        T.feat.append(-1), T.left.append(-1), T.right.append(-1), T.leaf.append(-1), T.path.append(path)
        ys = y[idx]
        p, m = int(ys.sum()), len(idx)
        if p == 0 or p == m:
            T.leaf[node] = int(p > 0)
            return node
        Fi = F[idx]
        n1 = Fi.sum(0)
        n0 = m - n1
        okf = (n1 > 0) & (n0 > 0)
        if not okf.any():
            T.leaf[node] = int(2 * p >= m) if rng is None else int(2 * p > m or (2 * p == m and rng.random() < 0.5))
            return node
        p1 = ys.astype(np.int64) @ Fi
        cost = _h(p1, n1) * n1 + _h(p - p1, n0) * n0
        cost = np.where(okf, cost, np.inf)
        if rand:
            top = np.argsort(cost, kind="stable")[:min(3, int(okf.sum()))]
            f = int(rng.choice(top))
        else:
            f = int(np.argmin(cost))
        T.feat[node] = f
        col = Fi[:, f]
        T.left[node] = build(idx[~col], path + [(f, 0)])
        T.right[node] = build(idx[col], path + [(f, 1)])
        return node
    build(np.arange(len(y)), [])
    return T


# ---------------------------------------------------------------------------------------------------------------- dnf


class DNF:
    def __init__(self, cubes):
        self.cubes = cubes

    def predict_F(self, F: np.ndarray) -> np.ndarray:
        out = np.zeros(len(F), bool)
        for lits, vals in self.cubes:
            out |= (F[:, lits] == vals).all(1) if len(lits) else True
        return out.astype(np.uint8)


def fit_dnf(F: np.ndarray, y: np.ndarray, rng=None, rand: bool = False) -> DNF:
    F, y = F.astype(bool), y.astype(bool)
    P, N = F[y], F[~y]
    d, cubes = F.shape[1], []
    unc = np.ones(len(P), bool)
    for i in (rng.permutation(len(P)) if rand else range(len(P))):
        if not unc[i]:
            continue
        p = P[i]
        D = N != p
        mism = D.sum(1).astype(np.int64)
        keep = np.ones(d, bool)
        order = rng.permutation(d) if rand else np.argsort(D.sum(0), kind="stable")      # literals that separate few negatives go first
        for j in order:
            if not ((mism == 1) & D[:, j]).any():
                keep[j] = False
                mism -= D[:, j]
        lits = np.flatnonzero(keep)
        cubes.append((lits, p[lits]))
        unc &= ~(P[:, lits] == p[lits]).all(1)
    return DNF(cubes)


# ---------------------------------------------------------------------------------------------------------------- junta


def relevant(X: np.ndarray, y: np.ndarray, seed: int = 7) -> list:
    """Inputs i for which two labelled vectors differ only in i and have different labels."""
    if len(X) < 2:
        return []
    n = X.shape[1]
    r = np.random.default_rng(seed).integers(1, 2 ** 62, n, dtype=np.int64).astype(np.uint64)
    h = (X.astype(np.uint64) * r).sum(1, dtype=np.uint64)
    o = np.argsort(h)
    hs = h[o]
    S = []
    for i in range(n):
        t = np.where(X[:, i] == 1, h - r[i], h + r[i])
        j = np.clip(np.searchsorted(hs, t), 0, len(hs) - 1)
        hit = hs[j] == t
        if hit.any() and (y[o[j[hit]]] != y[hit]).any():
            S.append(i)
    return S


class Junta:
    def __init__(self, S, table, fallback):
        self.S, self.table, self.fallback = S, table, fallback

    def predict_F(self, F: np.ndarray) -> np.ndarray:
        out = self.fallback.predict_F(F)
        if self.table:
            codes = np.array(sorted(self.table), dtype=np.int64)
            vals = np.array([self.table[c] for c in codes], dtype=np.uint8)
            c = F[:, self.S].astype(np.int64) @ (1 << np.arange(len(self.S))).astype(np.int64)
            j = np.clip(np.searchsorted(codes, c), 0, len(codes) - 1)
            hit = codes[j] == c
            out[hit] = vals[j[hit]]
        return out


def fit_junta(F: np.ndarray, y: np.ndarray, n: int, rng=None) -> Junta:
    S = relevant(F[:, :n].astype(np.uint8), y)
    table = {}
    if S and len(S) < 62:
        c = F[:, S].astype(np.int64) @ (1 << np.arange(len(S))).astype(np.int64)
        for code in np.unique(c):
            m = c == code
            table[int(code)] = int(2 * y[m].sum() > m.sum()) if 2 * y[m].sum() != m.sum() else int(y[m][0])
    return Junta(S, table, fit_tree(F, y))


# ---------------------------------------------------------------------------------------------------------------- vote


class Vote:
    def __init__(self, members):
        self.members = members

    def frac(self, F):
        return np.mean([m.predict_F(F) for m in self.members], 0)

    def predict_F(self, F):
        return (self.frac(F) > 0.5).astype(np.uint8)


def fit_vote(F, y, rng, K: int = 8) -> Vote:
    return Vote([fit_tree(F, y, rng, rand=True) for _ in range(K)])


# ---------------------------------------------------------------------------------------------------------------- fringe


class Fringe:
    def __init__(self, specs, d0, tree):
        self.specs, self.d0, self.tree = specs, d0, tree

    def predict_F(self, F):
        return self.tree.predict_F(extend(F, self.specs))


def extend(F: np.ndarray, specs: list) -> np.ndarray:
    cols = [F[:, i] for i in range(F.shape[1])]
    for s in specs:
        cols.append((cols[s[1]] == s[2]) & (cols[s[3]] == s[4]) if s[0] == "and" else cols[s[1]] ^ cols[s[2]])
    return np.stack(cols, 1)


def fit_fringe(F: np.ndarray, y: np.ndarray, rounds: int = 5, max_new: int = 32) -> Fringe:
    F = F.astype(bool)
    specs, cur = [], F
    T = fit_tree(cur, y)
    for _ in range(rounds):
        seen = {cur[:, i].tobytes() for i in range(cur.shape[1])}
        cand = []
        for node in range(len(T.feat)):
            if T.leaf[node] >= 0 and len(T.path[node]) >= 2:
                (a, va), (b, vb) = T.path[node][-2], T.path[node][-1]
                cand += [("and", a, va, b, vb), ("xor", min(a, b), max(a, b))]
        new = []
        for s in dict.fromkeys(cand):
            col = (cur[:, s[1]] == s[2]) & (cur[:, s[3]] == s[4]) if s[0] == "and" else cur[:, s[1]] ^ cur[:, s[2]]
            k = col.tobytes()
            if k not in seen and col.any() and not col.all():
                seen.add(k)
                new.append((s, col))
            if len(new) >= max_new:
                break
        if not new:
            break
        specs += [s for s, _ in new]
        cur = np.concatenate([cur, np.stack([c for _, c in new], 1)], 1)
        T2 = fit_tree(cur, y)
        if len(T2.feat) >= len(T.feat):                                       # keep only rounds that make the tree smaller
            specs = specs[:len(specs) - len(new)]
            cur = cur[:, :cur.shape[1] - len(new)]
            break
        T = T2
    return Fringe(specs, F.shape[1], T)


# ---------------------------------------------------------------------------------------------------------------- one interface

# ---------------------------------------------------------------------------------------------------------------- small network


class MLP:
    def __init__(self, W1, b1, w2, b2):
        self.W1, self.b1, self.w2, self.b2 = W1, b1, w2, b2

    def predict_F(self, F):
        h = np.maximum(0, F.astype(np.float32) @ self.W1 + self.b1)
        return (h @ self.w2 + self.b2 > 0).astype(np.uint8)


def fit_mlp(F: np.ndarray, y: np.ndarray, rng, hidden: int = 32, steps: int = 300, lr: float = 0.01) -> MLP:
    """One hidden layer of ReLU units, trained from scratch on the given labels only (full-batch Adam, class-balanced loss)."""
    X = F.astype(np.float32)
    t = y.astype(np.float32)
    w = np.where(t > 0, 0.5 / max(t.mean(), 1e-9), 0.5 / max(1 - t.mean(), 1e-9)) / len(t)
    d = X.shape[1]
    P = [rng.normal(0, np.sqrt(2 / d), (d, hidden)).astype(np.float32), np.zeros(hidden, np.float32),
         rng.normal(0, np.sqrt(1 / hidden), hidden).astype(np.float32), np.zeros(1, np.float32)]
    M = [np.zeros_like(p) for p in P]
    V = [np.zeros_like(p) for p in P]
    for i in range(1, steps + 1):
        h = X @ P[0] + P[1]
        a = np.maximum(0, h)
        z = a @ P[2] + P[3]
        p = 1 / (1 + np.exp(-z))
        g = (p - t) * w
        G = [None, None, a.T @ g, np.array([g.sum()], np.float32)]
        ga = np.outer(g, P[2]) * (h > 0)
        G[0], G[1] = X.T @ ga + 1e-4 * P[0], ga.sum(0)
        for j in range(4):
            M[j] = 0.9 * M[j] + 0.1 * G[j]
            V[j] = 0.999 * V[j] + 0.001 * G[j] ** 2
            P[j] -= lr * (M[j] / (1 - 0.9 ** i)) / (np.sqrt(V[j] / (1 - 0.999 ** i)) + 1e-8)
    return MLP(*P)


# ---------------------------------------------------------------------------------------------------------------- one interface

INFER = ("tree", "dnf", "junta", "vote", "fringe")


class Hyp:
    """A fitted hypothesis on raw input vectors."""

    def __init__(self, feats: Feats, model):
        self.feats, self.model = feats, model

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_F(self.feats.compute(X))


def fit(kind: str, X: np.ndarray, y: np.ndarray, feats: Feats, rng, F: np.ndarray | None = None) -> Hyp:
    F = feats.compute(X) if F is None else F
    y = y.astype(np.uint8)
    if kind == "tree":
        m = fit_tree(F, y)
    elif kind == "dnf":
        m = fit_dnf(F, y)
    elif kind == "junta":
        m = fit_junta(F, y, feats.n)
    elif kind == "vote":
        m = fit_vote(F, y, rng)
    elif kind == "fringe":
        m = fit_fringe(F, y)
    elif kind == "mlp":
        m = fit_mlp(F, y, rng)
    else:
        raise ValueError(kind)
    return Hyp(feats, m)
