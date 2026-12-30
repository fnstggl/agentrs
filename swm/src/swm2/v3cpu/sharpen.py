"""Words that go on learning: a word starts as a point of the learned space and then moves as a function of its own, by the evidence of every problem in which it is used (results/swm3/v3cpu/DESIGN_SHARPEN.md)"""
import copy
import math

import numpy as np
import torch

from . import invent as IN
from . import lives as LI

ROWS, ASKED, AT = 1024, 512, (8, 32, 128, 512, 1024)


class Free(torch.nn.Module):
    """The decoder of the space at one point, all its weights free. ``z`` None: the same network from a random start"""

    def __init__(self, space, z=None, seed=0):
        super().__init__()
        self.waves = space.waves
        self.register_buffer("turn", space.turn.clone())
        self.one, self.out = copy.deepcopy(space.one), copy.deepcopy(space.out)
        with torch.no_grad():
            q = space.two(z).clone() if z is not None else torch.zeros(space.width)
        if z is None:
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                for l in (*self.one, *self.out):
                    if hasattr(l, "reset_parameters"):
                        l.reset_parameters()
        self.q = torch.nn.Parameter(q)
        self.requires_grad_(True)

    def forward(self, x):
        """x [.., 2] -> [..]"""
        if self.waves:
            t = x @ self.turn
            x = torch.cat([x, torch.sin(t), torch.cos(t)], -1)
        return self.out(self.one(x) * (1 + self.q) + self.q)[..., 0]

    def __call__(self, a, b=None):
        if b is None:
            return super().__call__(a)
        with torch.no_grad():
            return super().__call__(torch.as_tensor(np.stack([a, b], -1), dtype=torch.float32)).double().numpy()


def problem(key, op, fams, n=ROWS, q=ASKED):
    """A problem of an origin of its own, both pairs told in their order -> (columns [rows, 4], labels, classes)"""
    dom = LI.made(key, fams, 1, True, (op,))
    X, y = LI.problem(dom, (*key, "rich"), n, q)
    X = np.clip((X - X[:n].mean(0)) / X[:n].std(0), -8, 8)
    return X[:, [i for p in dom["made"] for i in p[1:]]].astype(np.float32), np.asarray(y), int(dom["k"])


WIDTHS, NOISE, SHARP = (.15, .4, 1.), .1, (2., 5., 10.)


def left_out(Z, y, k):
    """Mean loss of every row foretold by the others with a kernel readout, its settings weighed by their evidence. Z [n, quantities], with a gradient"""
    n = len(y)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-4)
    d, Y, L = ((Z[:, None] - Z[None]) ** 2).sum(-1), torch.nn.functional.one_hot(y, k).float() - 1 / k, []
    for w in WIDTHS:
        A = torch.linalg.inv(torch.exp(-d / (2 * w * w)) + NOISE * torch.eye(n))
        f = Y - (A @ Y) / torch.diagonal(A)[:, None]
        L += [torch.log_softmax(f * t, -1)[torch.arange(n), y].sum() for t in SHARP]
    return (math.log(len(L)) - torch.logsumexp(torch.stack(L), 0)) / n


@torch.enable_grad()
def sharpen(word, problems, steps=600, lr=2e-3, rows=256, seed=0, every=100, trace=None):
    """Move the word by the evidence of the problems [(columns, labels, classes)]; a tenth of their rows is kept back and names the best state, the start among them -> a copy"""
    w, g = copy.deepcopy(word), torch.Generator().manual_seed(seed)
    P = [(torch.as_tensor(X[:ROWS]), torch.as_tensor(y[:ROWS]).long(), k) for X, y, k in problems]
    cut = ROWS - max(ROWS // 10, 96)
    see = lambda X, i: torch.stack([w(X[i][:, :2]), w(X[i][:, 2:])], -1)

    def held():
        with torch.no_grad():
            return float(np.mean([_foretell(see(X, slice(0, 384)), y[:384], see(X, slice(cut, ROWS)), y[cut:], k) for X, y, k in P]))
    best, state = held(), copy.deepcopy(w.state_dict())
    log = [round(best, 4)]
    o = torch.optim.Adam(w.parameters(), lr=lr)
    for i in range(steps):
        for p in o.param_groups:
            p["lr"] = lr * min(1, (i + 1) / 20) * (.52 + .48 * math.cos(math.pi * i / steps))
        X, y, k = P[int(torch.randint(len(P), (1,), generator=g))]
        at = torch.randperm(cut, generator=g)[:rows]
        l = left_out(see(X, at), y[at], k)
        o.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_(w.parameters(), 1.)
        o.step()
        if (i + 1) % every == 0:
            e = held()
            log.append(round(e, 4))
            if e < best:
                best, state = e, copy.deepcopy(w.state_dict())
    w.load_state_dict(state)
    if trace is not None:
        trace.append(log)
    return w.requires_grad_(False)


def _foretell(Z, y, A, a, k):
    """Loss of the rows A from the rows Z, the settings chosen inside Z"""
    m, s, n = Z.mean(0), Z.std(0) + 1e-4, len(y)
    Z, A, Y = (Z - m) / s, (A - m) / s, torch.nn.functional.one_hot(y, k).float() - 1 / k
    best = None
    for w in WIDTHS:
        K = lambda U: torch.exp(-((U[:, None] - Z[None]) ** 2).sum(-1) / (2 * w * w))
        I = torch.linalg.inv(K(Z) + NOISE * torch.eye(n))
        B = I @ Y
        f, F = Y - B / torch.diagonal(I)[:, None], K(A) @ B
        for t in SHARP:
            l = -float(torch.log_softmax(f * t, -1)[torch.arange(n), y].mean())
            if best is None or l < best[0]:
                best = (l, -float(torch.log_softmax(F * t, -1)[torch.arange(len(a)), a].mean()))
    return best[1]


def readout(X, y, k, A, seed=0, trees=150, told=False):
    """The same ordinary learner for every arm: a forest and a kernel classifier whose width, noise and sharpness are chosen by leaving one row out, mixed evenly, with even odds the more the fewer the rows -> probabilities [rows of A, k]
    ``told``: with the leave-one-out loss of the kernel part"""
    from sklearn.ensemble import ExtraTreesClassifier
    n, have, e = len(y), np.unique(y), 1 / (1 + len(y) / 8)
    if len(have) < 2:
        p = np.repeat(((np.bincount(y, minlength=k) + 1) / (n + k))[None], len(A), 0)
        return (p, float(np.log(k))) if told else p
    m, s = X.mean(0), X.std(0) + 1e-4
    X, A, Y = np.clip((X - m) / s, -8, 8).astype(float), np.clip((A - m) / s, -8, 8).astype(float), np.eye(k)[y] - 1 / k
    dist = lambda U: np.maximum((U ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * U @ X.T, 0) / X.shape[1]
    D, best = dist(X), None
    for w in (.1, .2, .4, .8, 1.6) if n > 32 else (.4, .8, 1.6):
        l, U = np.linalg.eigh(np.exp(-D / (2 * w * w)))
        for noise in (.03, .3):
            I = (U / (np.maximum(l, 0) + noise)) @ U.T
            B = I @ Y
            f = Y - B / np.diag(I)[:, None]
            for t in (2, 4, 8):
                q = f * t
                loss = float((np.logaddexp.reduce(q, 1) - q[np.arange(n), y]).mean())
                if best is None or loss < best[0]:
                    best = (loss, w, B, t)
    q = best[3] * (np.exp(-dist(A) / (2 * best[1] ** 2)) @ best[2])
    q = np.exp(q - q.max(1, keepdims=True))
    p = np.zeros((len(A), k))
    p[:, have] = ExtraTreesClassifier(trees, min_samples_leaf=1 if n > 60 else 2, max_features=None if n > 60 else "sqrt", random_state=seed, n_jobs=1).fit(X, y).predict_proba(A)
    p = (1 - e) * (.5 * p + .5 * q / q.sum(1, keepdims=True)) + e / k
    return (p, best[0]) if told else p


def flip(space, z, origins):
    """A word of the space may stand for the operation with its inputs exchanged: which way round do origins with told orders speak for? -> word whose inputs are in the told order"""
    e = [0., 0.]
    for o in origins:
        x = o.columns(o.pairs)                                                               # [pairs, problems, rows, 2]
        for t in (0, 1):
            with torch.no_grad():
                v = space(x.flip(-1) if t else x, z)
                e[t] += float(IN.evidence(v.permute(1, 2, 0), o.y, o.k).sum())
    return bool(e[1] > e[0])


class Turned:
    """A word read the other way round"""

    def __init__(self, word):
        self.word = word

    def __call__(self, a, b):
        return self.word(b, a)
