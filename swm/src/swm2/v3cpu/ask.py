"""Which rows of a problem tell what an operation is? The operation serves every later origin, the answer to this problem only once (results/swm3/v3cpu/DESIGN_ASK.md).

A problem offers a pool of rows without labels. Eight are labelled by chance, then the learner buys one row at a time. ``Candidates`` holds many points of the learned space, weighed by all rows bought in all origins so
far; the pairs of inputs are told in every arm, their order is not."""
import itertools
import math

import numpy as np
import torch

from . import invent as IN
from . import lives as LI
from . import programs as PG
from . import space as SP

ARMS = ("chance", "word", "answer", "word, wrong", "spread")
POOL, FIRST, ROWS, QUESTIONS = 128, 8, 32, 48
ORDERS = list(itertools.product((0, 1), repeat=2))


class Host:
    """The labels of a pool. One can be had only by paying for its row"""

    def __init__(self, y):
        self._y, self.sold = np.asarray(y), []

    def buy(self, i):
        if i in self.sold or len(self.sold) >= ROWS:
            raise ValueError("sold already, or the purse is empty")
        self.sold.append(int(i))
        return int(self._y[i])


class Seen:
    """An origin as space.find and space.refind want it: bought rows of its problems, and only the two pairs that were told"""

    def __init__(self, pairs):
        self.pairs, self.rows = [tuple(p) for p in pairs], []

    def add(self, X, y, k):
        self.rows.append((np.asarray(X), np.asarray(y), int(k)))
        self.X, self.y, self.k = (torch.as_tensor(np.stack([r[0] for r in self.rows]), dtype=torch.float32), torch.as_tensor(np.stack([r[1] for r in self.rows])).long(), torch.as_tensor([r[2] for r in self.rows]))

    def columns(self, pairs):
        return torch.stack([self.X[:, :, list(q)] for q in pairs])


def world(key, op, fams, T):
    """-> pairs told, number of inputs, problems [(pool and questions in the frame of the origin, labels, classes)]"""
    dom = LI.made(key, fams, 1, True, (op,))
    P = [LI.problem(dom, (*key, t), POOL, QUESTIONS) for t in range(T)]
    m, s = np.concatenate([x[:POOL] for x, _ in P]).mean(0), np.concatenate([x[:POOL] for x, _ in P]).std(0)      # inputs are open to everybody
    pairs = list(dict.fromkeys(tuple(sorted(p[1:])) for p in dom["made"]))
    if len(pairs) < 2:
        pairs.append(next(q for q in itertools.combinations(range(dom["d"]), 2) if q != pairs[0]))
    return pairs, dom["d"], [(np.clip((x - m) / s, -8, 8).astype(np.float32), y, dom["k"]) for x, y in P]


@torch.no_grad()
def values(space, z, X, pairs):
    """z [S, d], X [rows, inputs] -> both quantities in every order of their inputs [S, orders, rows, 2]"""
    x = torch.as_tensor(X)
    v = torch.stack([space(x[:, [p, p[::-1]][o]][None].expand(len(z), -1, -1), z) for p in map(list, pairs) for o in (0, 1)], 1)        # [S, 4, rows]
    return torch.stack([torch.stack([v[:, a], v[:, 2 + b]], -1) for a, b in ORDERS], 1)


@torch.no_grad()
def forecast(V, at, y, k):
    """V [S, rows, 2]: for every candidate class probabilities of all rows from the rows ``at`` with labels y; the settings of the similarity weighed by their leave-one-out evidence, as in invent.evidence -> [S, rows, k]"""
    Z = (V - V.mean(1, keepdim=True)) / (V.std(1, keepdim=True) + 1e-4)
    d, n = ((Z[:, :, None] - Z[:, None, at]) ** 2).sum(-1), len(at)
    Y, P, W = torch.nn.functional.one_hot(torch.as_tensor(y), k).float() - 1 / k, [], []
    yy = torch.as_tensor(y)
    for w in PG.WIDTH:
        G = torch.exp(-d / (2 * w * w))
        A = torch.linalg.inv(G[:, at] + PG.NOISE * torch.eye(n))
        B = A @ Y
        f, left = G @ B, Y - B / torch.diagonal(A, dim1=1, dim2=2)[..., None]
        for t in PG.SHARP:
            P.append(torch.softmax(f * t, -1))
            W.append(torch.log_softmax(left * t, -1)[:, torch.arange(n), yy].sum(1))
    return (torch.stack(P) * torch.softmax(torch.stack(W), 0)[..., None, None]).sum(0)


class Candidates:
    """Points of the space with the log of their posterior, every origin's order of inputs summed out"""

    def __init__(self, space, seed, many=300):
        self.space, self.g, self.origins, self.many = space, torch.Generator().manual_seed(seed), [], many
        self.Z = torch.randn(2 * many, space.d, generator=self.g)
        self.e = []                                                                          # per origin [S, orders]

    def _evidence(self, X, y, k, pairs, Z=None):
        V = values(self.space, self.Z if Z is None else Z, X, pairs)
        S, O, n, _ = V.shape
        return IN.evidence(V.reshape(S * O, n, 2), torch.as_tensor(y).long()[None].expand(S * O, -1), torch.full((S * O,), int(k))).view(S, O)

    def origin(self, pairs):
        self.origins.append((pairs, []))
        self.e.append(torch.zeros(len(self.Z), len(ORDERS)))

    def learn(self, X, y, k):
        pairs, P = self.origins[-1]
        P.append((X, y, k))
        self.e[-1] = self.e[-1] + self._evidence(X, y, k, pairs)

    def near(self, z):
        """New points around the best word so far, beside new ones of the prior; all evidence is computed again"""
        w = torch.exp(-2.5 * torch.rand(self.many, 1, generator=self.g))
        self.Z = torch.cat([z[None], z + w * torch.randn(self.many, self.space.d, generator=self.g), torch.randn(self.many, self.space.d, generator=self.g)])
        self.e = [sum((self._evidence(X, y, k, pairs) for X, y, k in P), torch.zeros(len(self.Z), len(ORDERS))) for pairs, P in self.origins]

    def weights(self):
        return sum(torch.logsumexp(e, 1) for e in self.e) - .5 * (self.Z ** 2).sum(1)

    def few(self, n=16):
        """n points and orders drawn from the posterior, made flat enough that they are worth about n different ones: rivals that are still in the race -> z, order in the present origin"""
        l = (self.weights()[:, None] + self.e[-1] - torch.logsumexp(self.e[-1], 1, keepdim=True)).flatten()
        a, b = 1e-3, 1.0
        for _ in range(20):
            t = math.sqrt(a * b)
            p = torch.softmax(l * t, 0)
            a, b = (t, b) if 1 / float((p ** 2).sum()) > n else (a, t)
        i = torch.multinomial(torch.softmax(l * a, 0), n, replacement=True, generator=self.g)
        return self.Z[i // len(ORDERS)], i % len(ORDERS)


def entropy(p):
    return -(p.clamp(min=1e-9).log() * p).sum(-1)


def buy(arm, space, X, k, host, pairs, rivals, r):
    """A purse of 32 rows spent on the pool X -> rows in the order of buying, labels. ``rivals``: z, orders (none in the arms without a model). ``r`` gives the first eight rows in every arm alike"""
    order = list(r.permutation(len(X)))
    at = order[:FIRST]
    y = [host.buy(i) for i in at]
    if arm == "chance":
        at += order[FIRST:ROWS]
        return np.array(at), np.array(y + [host.buy(i) for i in at[FIRST:]])
    if arm == "spread":
        x = X[:, sorted({i for p in pairs for i in p})]
        while len(at) < ROWS:
            i = int(((x[:, None] - x[at][None]) ** 2).sum(-1).min(1).argmax())
            at.append(i)
            y.append(host.buy(i))
        return np.array(at), np.array(y)
    z, o = rivals
    V = values(space, z, X, pairs)[torch.arange(len(z)), o]
    while len(at) < ROWS:
        p = forecast(V, torch.as_tensor(at), np.array(y), k)
        s = entropy(p.mean(0))
        if arm.startswith("word"):
            s = s - entropy(p).mean(0)
        s[at] = -1e9
        i = int(s.argmax())
        at.append(i)
        y.append(host.buy(i))
    return np.array(at), np.array(y)


def find(space, origins, seed):
    first = SP.find(space, origins[:1], seed=seed)[0]
    return SP.refind(space, origins, first, seed=seed, look=len(origins))[0]


def history(space, key, op, other, fams, N=4, T=6, arms=ARMS, at=(1, 2, 4), say=None):
    """One history of N origins of ``op``. Every arm meets the same problems, pools and first rows -> {(arm, origins): Point}, rows bought {arm: [...]}"""
    seed = int(LI.S.rng("v3 ask", *key).integers(2 ** 31))
    W, out, bought = [world((*key, "origin", g), op, fams, T) for g in range(N)], {}, {}
    wrong = Candidates(space, seed + 1)                                                      # what a learner thinks who has lived through another operation, rows by chance
    if "word, wrong" in arms:
        U = [world((*key, "elsewhere", g), other, fams, T) for g in range(max(1, N - 1))]
    for arm in arms:
        C, O, bought[arm] = Candidates(space, seed), [], []
        for g, (pairs, _, P) in enumerate(W):
            C.origin(pairs)
            if arm == "word, wrong":
                if g:                                                                        # as much experience as the arm *word* has, but of the other operation
                    q, _, R = U[g - 1]
                    wrong.origin(q)
                    for x, y, k in R:
                        wrong.learn(x[:ROWS], y[:ROWS], k)
                    wrong.near(find(space, [seen(q, [(x[:ROWS], y[:ROWS], k) for x, y, k in u]) for q, _, u in U[:g]], seed).z)
                    wrong.origin(pairs)
                else:
                    wrong.origin(pairs)
            o = Seen(pairs)
            for t, (X, y, k) in enumerate(P):
                r = LI.S.rng("v3 ask first", *key, g, t)
                rivals = None if arm in ("chance", "spread") else (wrong if arm == "word, wrong" else C).few()
                at_, yy = buy(arm, space, X[:POOL], k, Host(y[:POOL]), pairs, rivals, r)
                o.add(X[at_], yy, k)
                bought[arm].append(at_.tolist())
                if arm not in ("chance", "spread"):
                    C.learn(X[at_], yy, k)
                    if g == 0:                                                               # in the first origin the cloud follows the evidence, later it is set anew after every origin
                        C.near(C.Z[int(C.weights().argmax())])
            if arm == "word, wrong":
                wrong.origins.pop()
                wrong.e.pop()
            O.append(o)
            if g + 1 in at or arm in ("word", "answer"):
                w = find(space, O, seed)
                if g + 1 in at:
                    out[arm, g + 1] = w
                if arm in ("word", "answer") and g + 1 < N:
                    C.near(w.z)
        if say:
            say(arm)
    return out, bought


def seen(pairs, P):
    o = Seen(pairs)
    for x, y, k in P:
        o.add(x, y, k)
    return o


@torch.no_grad()
def worth(m, words, key, op, fams, B=8, T=5, before=2):
    """Every word in B fresh origins on rows by chance: the order of its inputs from the first ``before`` problems, then the loss of the sequential learner that sees its two quantities -> {name: mean loss at 32 rows}"""
    from . import relations as RE
    out = {n: [] for n in words}
    for b in range(B):
        pairs, _, P = world((*key, "later", b), op, fams, T)
        for n, w in words.items():
            q = lambda X, o: np.stack([np.asarray(w(X[:, a], X[:, c]), float) for a, c in (p[::-1] if s else p for p, s in zip(pairs, o))], 1)
            e = [sum(float(IN.evidence(torch.as_tensor(q(X[:ROWS], o), dtype=torch.float32)[None], torch.as_tensor(y[:ROWS]).long()[None], torch.tensor([k]))) for X, y, k in P[:before]) for o in ORDERS]
            o, L = ORDERS[int(np.argmax(e))], []
            for X, y, k in P[before:]:
                v = q(np.r_[X[:ROWS], X[POOL:]], o)
                Z = np.zeros((len(v), m.D), np.float32)
                Z[:, :2] = np.stack([PG.standard(c) for c in v.T], 1)
                Z = torch.as_tensor(Z)[None]
                f, _ = m.acquire(Z[:, :ROWS], torch.as_tensor(y[:ROWS]).long()[None], torch.tensor([k]), (8, 16, 32), Z[:, ROWS:], False)
                L.append(float(-RE.right(f[-1][0], torch.as_tensor(y[POOL:]).long()[None]).mean()))
            out[n].append(float(np.mean(L)))
    return {n: float(np.mean(v)) for n, v in out.items()}
