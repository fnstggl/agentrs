"""Words born without a space of words: first WHERE (which pairs of inputs matter, found with free surfaces), then WHAT (a network from random weights fitted at these places), kept only if it foretells rows kept back
(results/swm3/v3cpu/DESIGN_POPULATION.md)"""
import copy
import math

import numpy as np
import torch

from . import fast as FA
from . import ripen as RI
from . import sharpen as SH

CUT = SH.ROWS - 128


class Word(torch.nn.Module):
    """A function of two numbers from random weights: a small network that also sees fixed random waves. Nothing in it was learned before"""

    def __init__(self, seed, width=64, waves=8):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        self.register_buffer("turn", torch.randn(2, waves, generator=g) * 1.5)
        with torch.random.fork_rng():
            torch.manual_seed(int(seed))
            L = torch.nn.Linear
            self.net = torch.nn.Sequential(L(2 + 2 * waves, width), torch.nn.SiLU(), L(width, width), torch.nn.SiLU(), L(width, 1))

    def forward(self, x):
        t = x @ self.turn
        return self.net(torch.cat([x, torch.sin(t), torch.cos(t)], -1))[..., 0]

    def __call__(self, a, b=None):
        if b is None:
            return super().__call__(a)
        with torch.no_grad():
            return super().__call__(torch.as_tensor(np.stack([a, b], -1), dtype=torch.float32)).double().numpy()


def _see(words, pairs, x):
    return torch.stack([w(x[:, list(p)]) for w, p in zip(words, pairs)], -1)


def held(words, pairs, x, y, k):
    """Loss of the kept-back rows, foretold from others"""
    with torch.no_grad():
        return float(SH._foretell(_see(words, pairs, x[:512]), y[:512], _see(words, pairs, x[CUT:SH.ROWS]), y[CUT:SH.ROWS], k))


@torch.enable_grad()
def fit(words, pairs, x, y, k, steps, lr, seed=0, rows=192):
    """The two words (or one used twice) move by the left-out loss of random rows"""
    g, P = torch.Generator().manual_seed(seed), list({id(p): p for w in words for p in w.parameters()}.values())
    for p in P:
        p.requires_grad_(True)
    o = torch.optim.Adam(P, lr=lr)
    for i in range(steps):
        for q in o.param_groups:
            q["lr"] = lr * min(1, (i + 1) / 10) * (.52 + .48 * math.cos(math.pi * i / steps))
        at = torch.randperm(CUT, generator=g)[:rows]
        l = SH.left_out(_see(words, pairs, x[at]), y[at], k)
        o.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_(P, 1.)
        o.step()
    for p in P:
        p.requires_grad_(False)


def birth(X, y, k, seed=0, places=4, first=120, then=360, lr=5e-3, tied=True, told=None, again=3):
    """Proposals for one problem: at each of the likeliest places, both ways round, a new word from random weights; the best ``again`` words then look for their own place in this problem and are fitted there too; the best two go on.
    ``told``: the places, for a diagnosis -> [(kept-back loss, words, pairs)] best first, places tried"""
    x, t = torch.as_tensor(np.asarray(X[:SH.ROWS]), dtype=torch.float32), torch.as_tensor(np.asarray(y[:SH.ROWS])).long()
    where = [tuple(map(tuple, told))] if told else FA.free(X, y, k, 512)[0][:places]
    T = []

    def trial(w, p, name):
        fit(w, p, x, t, k, first, lr, seed)
        T.append((held(w, p, x, t, k), w, p))
    for i, (p, q) in enumerate(where):
        for j, r in enumerate((q, q[::-1])):
            a = Word(seed * 1000 + 10 * i + j)
            trial([a, a] if tied else [a, Word(seed * 1000 + 10 * i + j + 500)], (p, r), (i, j))
    T.sort(key=lambda q: q[0])
    seen = {(frozenset(p), frozenset(q)) for _, _, (p, q) in T} | {(frozenset(q), frozenset(p)) for _, _, (p, q) in T}
    for _, w, _ in T[:again] if tied and told is None else ():
        q, _ = FA.explain({0: w[0]}, X, y, k, 512)
        q = tuple(p for _, p in q)
        if tuple(map(frozenset, q)) not in seen:                                             # a word that is half right may know a better place than the surfaces
            a = copy.deepcopy(w[0])
            seen |= {tuple(map(frozenset, q)), tuple(map(frozenset, q[::-1]))}
            trial([a, a], q, "again")
    T.sort(key=lambda q: q[0])
    out = []
    for _, w, p in T[:2]:
        fit(w, p, x, t, k, then, lr, seed + 1)
        out.append((held(w, p, x, t, k), w, p))
    return sorted(out + T[2:], key=lambda q: q[0]), where


class Founder:
    """A learner without any word at the start. For every problem two proposals compete by the rows kept back: the words it has (the best one moved a little to this problem) and a word born for it. All words
    are moved together by all problems at 1, 2, 4, 8 ... problems, after every problem has been explained anew by the words of the day; words nobody uses are dropped"""

    def __init__(self, seed=0, steps=400, margin=0., price=.01, trim=True):
        """``price``: what one word more has to win on the rows kept back of all problems, else it is given up and its problems go to the others"""
        self.words, self.kin, self.next, self.seed, self.steps, self.margin, self.log = {}, [], 0, seed, steps, margin, []
        self.price, self.trim = price, trim

    def _old(self, X, y, k):
        if not self.words:
            return float("inf"), None, None
        q, _ = FA.explain(self.words, X, y, k, 512)
        x, t = torch.as_tensor(np.asarray(X[:SH.ROWS]), dtype=torch.float32), torch.as_tensor(np.asarray(y[:SH.ROWS])).long()
        c = {m: copy.deepcopy(self.words[m]) for m, _ in q}
        w, p = [c[m] for m, _ in q], tuple(p for _, p in q)
        before = held(w, p, x, t, k)
        fit(w, p, x, t, k, 120, 2e-3, self.seed)
        return min(before, held(w, p, x, t, k)), q, before

    def live(self, X, y, k):
        old, q, before = self._old(X, y, k)
        B, _ = birth(X, y, k, self.seed * 100 + len(self.kin))
        new = B[0][0]
        born = new < old - self.margin
        if born:
            m = self.next
            self.next += 1
            self.words[m] = B[0][1][0]
            q = [(m, p) for p in B[0][2]]
        self.kin.append((X, y, k, q))
        self.log.append(dict(old=None if old == float("inf") else round(old, 4), before=before and round(before, 4), new=round(new, 4), born=born))
        n = len(self.kin)
        if n & (n - 1) == 0:
            self.look()

    def _anew(self, words, kin, only=None):
        """The problems explained by these words (``only``: those that used this word)"""
        return [(X, y, k, FA.explain(words, X, y, k, 512)[0] if only is None or only in {m for m, _ in q} else q) for X, y, k, q in kin]

    def look(self):
        """Every problem is explained anew, unused words go, all move together, twice; between the two every word has to be worth its price"""
        given = []
        for r in range(2 if len(self.kin) > 1 else 1):
            if len(self.kin) > 1:
                self.kin = self._anew(self.words, self.kin)
                use = [m for *_, q in self.kin for m, _ in q]
                self.words = {m: w for m, w in self.words.items() if m in use}
            self.words, log = RI.ripen(self.words, self.kin, self.steps, seed=self.seed + r)
            if self.trim and r == 0 and len(self.words) > 1:
                now = min(log)
                for m in sorted(self.words, key=use.count):
                    rest = {n: w for n, w in self.words.items() if n != m}
                    if not rest:
                        break
                    kin = self._anew(rest, self.kin, m)
                    W, l = RI.ripen(rest, kin, 100, seed=self.seed)
                    if min(l) <= now + self.price:
                        self.words, self.kin, now = W, kin, min(l)
                        given.append(m)
        self.log.append(dict(look=len(self.kin), words=len(self.words), given_up=given, kept_back=min(log)))
