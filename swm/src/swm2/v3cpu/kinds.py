"""Kinds of operation: every problem has an operation of its own that never comes back; what can pass from problem to problem is only the kind (results/swm3/v3cpu/DESIGN_KINDS.md).
A kind is itself drawn: a random form (population.py) with habits, i.e. how its constants, its turn and its shift are spread over its operations. So kinds, not problems, are the units of a statement.
A problem: rows x (two inputs) and v (the known value of another quantity), a known readout of (u, v), labels. The operation u = f(x) is hidden"""
import numpy as np

from ..investigation import sources as S
from . import population as PO

C, BINS, DOUBT = 4, 33, .01
GRID = np.linspace(-4, 4, BINS)


def kind(r):
    """-> function: a generator -> one operation of this kind; its text"""
    one, two = lambda: str(r.choice(list(PO.ONE))), lambda: str(r.choice(list(PO.TWO)))
    leaf = lambda: one() if r.random() < .5 else "same"
    parts, join = [(two(), leaf(), leaf(), one()) for _ in range(1 + (r.random() < .5))], two()
    centre, spread = r.uniform(.6, 2.2, (2, 3)) * r.choice([-1, 1], (2, 3)), r.choice([.1, .3, .7], (2, 3))
    turn, free, shift, wide = r.uniform(0, 2 * np.pi), r.random() < .4, r.normal(0, .5, 2), r.choice([.1, .4, .8])

    def operation(g):
        c = centre + spread * g.normal(size=(2, 3))
        w = g.uniform(0, 2 * np.pi) if free else turn + .15 * g.normal()
        s, R, sign = shift + wide * g.normal(size=2), np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]]) * np.exp(.2 * g.normal(size=(1, 2))), g.choice([-1, 1]) if free else 1

        def raw(x):
            a, b = np.moveaxis(x @ R + s, -1, 0)
            t = [PO.ONE[h](PO.TWO[o](PO.ONE[p](a, k[0]), PO.ONE[q](b, k[1])), k[2]) for (o, p, q, h), k in zip(parts, c)]
            return np.nan_to_num(sign * (PO.TWO[join](*t) if len(t) > 1 else t[0]))
        v = raw(np.random.default_rng(5).normal(size=(2048, 2)))
        m, d = v.mean(), v.std()
        return (lambda x: np.clip((raw(x) - m) / d, -4, 4)) if d > .05 else None
    return operation, dict(parts=[list(p) for p in parts], join=join if len(parts) > 1 else None, free=bool(free), spread=spread[:len(parts)].tolist(), shift=float(wide))


def fit_for_use(operation, g, tries=24):
    """Neither flat nor a function of one input nor lines, for most of its operations; how different two of its operations are"""
    x, bad, V = np.random.default_rng(6).normal(size=(4000, 2)), 0, []
    for _ in range(tries):
        f = operation(g)
        if f is None:
            bad += 1
            continue
        v = f(x)
        A = np.c_[x, np.ones(len(x))]
        lines = 1 - np.var(v - A @ np.linalg.lstsq(A, v, rcond=None)[0]) / np.var(v)
        bad += max(PO.explained(v, x[:, 0]), PO.explained(v, x[:, 1]), lines) > .85 or len(np.unique(np.round(v, 5))) < 3
        V.append(v)
    c = np.abs(np.corrcoef(np.array(V)))[np.triu_indices(len(V), 1)] if len(V) > 1 else np.ones(1)
    return bad <= tries // 4 and c.mean() < .9, float(c.mean())


def draw(salt, count):
    """``count`` kinds -> [(operation maker, facts)]"""
    r, K, out = S.rng("v3 kinds", salt), [], 0
    while len(K) < count:
        op, told = kind(r)
        ok, like = fit_for_use(op, r)
        if ok:
            K.append((op, {**told, "likeness of two operations": round(like, 3)}))
        out += not ok
        if out > 40 * count + 200:
            raise SystemExit("no room for more kinds")
    return K, out


class Readout:
    """A known random readout of two quantities, 2 to 4 classes. W, p, o, cuts are handed out: the setting is that the readout is known and the operation is not"""

    def __init__(self, g=None, **given):
        if given:
            self.__dict__.update(given)
            return
        self.W, self.p, self.o, self.k = g.normal(size=(2, 12)) * 1.2, g.uniform(0, 6.3, 12), g.normal(size=12), int(g.integers(2, C + 1))
        s = np.sort(self.score(*g.normal(size=(2, 2048))))
        self.cuts = np.array([s[j * 2048 // self.k] if j < self.k else np.inf for j in range(1, C)])

    def score(self, u, v):
        return np.sin(np.stack([u, v], -1) @ self.W + self.p) @ self.o

    def label(self, u, v):
        return (self.score(u, v)[..., None] > self.cuts).sum(-1)

    def curves(self, v, fine=8):
        """Probability of every class at the 33 values of u, averaged over the width of a cell: [rows, C, BINS]"""
        w = GRID[1] - GRID[0]
        u = GRID[:, None] + w * ((np.arange(fine) + .5) / fine - .5)
        y = self.label(np.broadcast_to(u, (len(v), BINS, fine)), np.broadcast_to(np.asarray(v)[:, None, None], (len(v), BINS, fine)))
        p = (y[..., None] == np.arange(C)).mean(2)                                           # [rows, BINS, C]
        ok = np.arange(C) < self.k
        return ((1 - DOUBT) * p + DOUBT * ok / self.k).transpose(0, 2, 1).astype(np.float32)


def either(op):
    """The kind with either sign: its mean is zero by construction, so no typical operation can be learned (R000080/F129)"""
    def signed(g):
        s, f = g.choice([-1., 1.]), op(g)
        return None if f is None else lambda x: s * f(x)
    return signed


def problem(op, g, rows, asked, pool=None, probe=None):
    """One problem -> dict; the operation matters for at least 15% of the labels. Everything handed out is in half precision, the labels belong to exactly that. ``probe``: the judge's points at which the values of the operation are wanted"""
    n = rows + asked
    for _ in range(200):
        f = op(g)
        if f is None:
            continue
        x, v, R = g.normal(size=(n, 2)).astype(np.float16).astype(float), g.normal(size=n).astype(np.float16).astype(float), Readout(g) if pool is None else pool[g.integers(len(pool))]
        u = f(x)
        y = R.label(u, v)
        if (y != R.label(g.permutation(u), v)).mean() > .15:
            return dict(x=x.astype(np.float32), v=v.astype(np.float32), y=y.astype(np.int8), u=u.astype(np.float32), k=R.k, W=R.W, p=R.p, o=R.o, cuts=R.cuts, **({} if probe is None else {"probe": np.asarray(f(probe), float)}))
    raise SystemExit("this kind gives no problems")


def twin(P):
    """The same rows, readout and questions with the operation's sign turned: only labels tell the two apart"""
    R = Readout(**{q: P[q] for q in ("W", "p", "o", "k", "cuts")})
    u = -P["u"].astype(float)
    return {**P, "u": u.astype(np.float32), "y": R.label(u, P["v"].astype(float)).astype(np.int8)}


def world(ops, key, count, rows, asked=0, pool=None, twins=False):
    """``count`` problems, the operation maker of problem i is ops[i % len(ops)]; ``twins``: problem i + count is the sign twin of problem i"""
    g = S.rng("v3 kinds problems", *key)
    P = [problem(ops[i % len(ops)], g, rows, asked, pool) for i in range(count)]
    P += [twin(p) for p in P] if twins else []
    D = {q: np.stack([p[q] for p in P]) for q in P[0]}
    D["curves"] = np.stack([Readout(**{q: p[q] for q in ("W", "p", "o", "k", "cuts")}).curves(p["v"]) for p in P])
    D["rows"] = rows
    return D
