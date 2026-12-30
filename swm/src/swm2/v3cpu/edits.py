"""Recall with edits (DESIGN_FORMULAS.md): a stored computation is tried on the columns of a new problem as it is, with some of its inputs left empty (held at their middle: a part of the computation), and with a column it never had joined to its
number (a larger computation around it), beside a smooth remainder. A hypothesis: item, a column or nothing for every input, a joined column or none, the weight of the remainder. All are weighed by one exact evidence and pay for the number of ways
of their kind; how often each kind of edit was needed is counted over the learner's life (``Habit``) and is all that is carried besides the computations"""
import math

import numpy as np
import torch

from . import exactread as XR
from .values import REST

WIDTHS, NOISES = (.3, .7, 1.5), (.03, .2, 1.)


def kernels(V, J, S, m, V2=None, J2=None, S2=None):
    """V [H, n] numbers, J [H, n] joined column (zeros when none), S [H, n, d] columns with zeros where unused, m [H] how many are used -> squared distance of number and joined column, kernel of the remainder"""
    V2, J2, S2 = (V, J, S) if V2 is None else (V2, J2, S2)
    q = (V[:, :, None] - V2[:, None]) ** 2 + (J[:, :, None] - J2[:, None]) ** 2
    return q, torch.exp(-torch.cdist(S, S2) ** 2 / (2 * m.clamp(min=1)[:, None, None]))


class Recall:
    def __init__(self, items, X, y, k, seed=0, edits=True, start=32, sweeps=2, keep=5, habit=None):
        """items {name: (f, inputs)}; X [n, d] rows with labels y in units of the rows seen"""
        self.items, self.X, self.y, self.k, self.edits = items, torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(np.asarray(y)).long(), k, edits
        self.n, self.d, self.r, self.start, self.sweeps, self.keep, self.habit = len(y), X.shape[1], np.random.default_rng(seed), start, sweeps, keep, habit or Habit()
        self.base = (torch.bincount(self.y, minlength=k) + 1.) / (self.n + k)
        self.Y = torch.nn.functional.one_hot(self.y, k).float() - self.base

    def parts(self, f, A, X):
        """A [H, inputs + 1]: columns, d for an empty input or no joined column -> numbers, joined, used columns, how many"""
        A = torch.as_tensor(A)
        Z = torch.cat([X, torch.zeros(len(X), 1)], 1)
        V = torch.nan_to_num(f(Z[:, A[:, :-1]].transpose(0, 1)))
        M = torch.zeros(len(A), self.d + 1).scatter_(1, A, 1.)[:, :-1]
        return V, Z[:, A[:, -1]].T, X[None] * M[:, None], M.sum(1)

    def evidence(self, f, A, chunk=64):
        """-> log evidence [H, remainders], widths and noises summed out"""
        out, n, k, I = [], self.n, self.k, torch.tensor(NOISES)[:, None, None] * torch.eye(self.n)
        for a in torch.as_tensor(np.array(A)).split(chunk):
            q, s = kernels(*self.parts(f, a, self.X))
            K = torch.stack([(1 - t) * torch.exp(-q / (2 * w * w)) + t * s for t in REST for w in WIDTHS], 1)[:, :, None] + I
            c = torch.linalg.cholesky(K)
            b = torch.linalg.solve_triangular(c, self.Y.expand(*c.shape[:3], -1, -1), upper=False)
            l = -.5 * (k - 1) * (2 * c.diagonal(dim1=-1, dim2=-2).log().sum(-1) + n * ((b ** 2).sum((-1, -2)).clamp(min=1e-6) / (n * (k - 1))).log())
            out.append(l.reshape(len(a), len(REST), -1).logsumexp(2))
        return torch.cat(out).numpy()

    def ways(self, a):
        """log of the number of ways to put columns into the inputs that are filled, and to join one"""
        used = sum(j != self.d for j in a[:-1])
        return sum(math.log(self.d - i) for i in range(used)) + (math.log(self.d - used) if a[-1] != self.d else 0.)

    def one(self, name, seeds=None):
        """Ascent for one item, from chance starts or from what was likeliest with fewer labels (``seeds``) -> {assignment: weights by remainder}"""
        f, m = self.items[name]
        d, r, got, none = self.d, self.r, {}, self.d

        def look(B):
            B = [b for b in dict.fromkeys(B) if b not in got]
            if B:
                for b, l in zip(B, self.evidence(f, B)):
                    got[b] = l - self.ways(b) + self.habit.log(name, tuple(j == none for j in b[:-1]), b[-1] != none, len(self.items))
        if m > d and not self.edits:
            return got
        first = [tuple(a) for a in seeds or ()]
        for _ in range(8 if seeds else self.start):
            p = [int(j) for j in r.permutation(d)[:m]] + [none] * max(0, m - d)
            first.append((*[p[i] for i in r.permutation(m)], none))
        look(first)
        for s in range((1 if seeds else self.sweeps) * (m + bool(self.edits))):
            j, new = s % (m + bool(self.edits)), []
            for a in sorted(got, key=lambda a: -got[a].max())[:2 if seeds else self.keep]:
                for q in range(d + 1):
                    b = list(a)
                    if q == none:
                        if not self.edits:
                            continue
                        b[j] = none
                    else:
                        if q in a:
                            b[a.index(q)] = a[j]
                        b[j] = q
                    if all(c == none for c in b[:-1]) or (not self.edits and b[-1] != none):
                        continue
                    new.append(tuple(b))
            look(new)
        return got

    def search(self, only=None, seeds=None, top=8):
        """-> {item: its likeliest hypotheses, best first}"""
        out = {}
        for name in self.items if only is None else only:
            got = self.one(name, (seeds or {}).get(name))
            out[name] = sorted(((float(v) + self.habit.rest(t), name, a, t) for a in got for t, v in zip(REST, got[a])), key=lambda h: -h[0])[:top]
        return out

    def hypotheses(self, top=30, skip=()):
        return merged(self.search([q for q in self.items if q not in skip]), top)

    def answer(self, H, A, most=8, least=.02):
        """Classes at rows A, hypotheses by weight, each with its widths and noises by evidence"""
        l = np.array([h[0] for h in H])
        w, P, A, n, k = np.exp(l - l.max()), 0, torch.as_tensor(A, dtype=torch.float32), self.n, self.k
        w = w / w.sum()
        for g, (_, name, a, t) in list(zip(w, H))[:most]:
            if g < least and g != w[0]:
                continue
            f, B = self.items[name][0], np.array([a])
            v, j, s, m = self.parts(f, B, self.X)
            v2, j2, s2, _ = self.parts(f, B, A)
            q, r = kernels(v, j, s, m)
            q2, r2 = kernels(v2, j2, s2, m, v, j, s)
            L, F = [], []
            for u in WIDTHS:
                K, Q = ((1 - t) * torch.exp(-x / (2 * u * u)) + t * z for x, z in ((q[0], r[0]), (q2[0], r2[0])))
                for e in NOISES:
                    c = torch.linalg.cholesky(K + e * torch.eye(n))
                    b = torch.cholesky_solve(self.Y, c)
                    L.append(-.5 * (k - 1) * (2 * c.diagonal().log().sum() + n * ((b * self.Y).sum().clamp(min=1e-6) / (n * (k - 1))).log()))
                    F.append(Q @ b + self.base)
            p = (torch.softmax(torch.stack(L), 0)[:, None, None] * torch.stack(F)).sum(0).clamp(min=.01)
            P = P + g * p / p.sum(1, keepdim=True)
        return (P / P.sum(1, keepdim=True)).numpy()


def merged(found, top=30):
    return sorted((h for H in found.values() for h in H), key=lambda h: -h[0])[:top]


class Habit:
    """What a life has seen of how its computations are reused: which item, which part of it (which inputs stayed empty), with a joined column or not, with how much remainder. Counts, smoothed twice: a part never used is as likely as its item times
    the usual share of so many empty inputs; an item never used is as likely as any"""

    def __init__(self, learn=True, part=5., item=5.):
        self.empty, self.joined, self.left, self.uses, self.part, self.item, self.learn = np.array([4., 1., .5, .25]), np.array([4., 1.]), np.array([1., 1., 1.]), {}, part, item, learn

    def log(self, name, empty, joined, items):
        """empty: which inputs are empty; items: how many the memory holds -> log chance of this use"""
        e, all_ = sum(empty), sum(sum(q.values()) for q in self.uses.values())
        u = self.uses.get(name, {})
        p = (sum(u.values()) + self.item / items) / (all_ + self.item)
        p *= self.empty[min(e, 3)] / sum(self.empty[min(q, 3)] for q in range(len(empty))) / math.comb(len(empty), e)      # never all inputs empty
        return math.log((u.get(empty, 0.) + self.part * p) / (all_ + self.part)) + math.log(self.joined[int(joined)] / self.joined.sum())

    def rest(self, t):
        return math.log(self.left[REST.index(t)] / self.left.sum())

    def note(self, H, d, extra=0):
        """After a problem with many labels: what was needed. extra: entries of an assignment after the joined column"""
        if not self.learn:
            return
        w = np.exp(np.array([h[0] for h in H]) - H[0][0])
        for g, (_, name, a, t) in zip(w / w.sum(), H):
            a = a[:len(a) - extra]
            e = tuple(c == d for c in a[:-1])
            self.empty[min(sum(e), 3)] += g
            self.joined[int(a[-1] != d)] += g
            self.left[REST.index(t)] += g
            u = self.uses.setdefault(name, {})
            u[e] = u.get(e, 0.) + g
