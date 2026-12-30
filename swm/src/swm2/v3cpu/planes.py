"""A number as a free function of two inner sums: h(p, q), p and q sums of scaled columns (the scales of a learned language), h smooth and otherwise unknown (results/swm3/v3cpu/DESIGN_PLANES.md).
What two parts are, is searched; the operation that joins them is not on any list. Search: every pair of sums is weighed by the closed evidence of a Gaussian process on the marks of the classes (a quick stand-in: it knows neither the order of the classes nor that they are stretches);
the best few are then handed to ``correction.Corrected`` with the plane (p, q) as the domain of the free function, under the exact chance of the labels"""
import itertools
import math

import numpy as np
import torch
from scipy.stats import norm

LENGTHS, NOISES = (.5, 1.), (.1, .3)


class Planes:
    """T [columns, scales, rows]: scaled columns, the n labelled rows first, then rows without labels (for centre and spread)"""

    def __init__(self, T, y, k, keep=12, most=6):
        self.T, self.n, self.k, self.keep, self.most, self.tried = torch.as_tensor(T).double(), len(y), k, keep, most, 0
        Y = torch.nn.functional.one_hot(torch.as_tensor(np.asarray(y)).long(), k).double()
        self.Y = Y - Y.mean(0)
        self.d, self.s = self.T.shape[:2]

    def part(self, p, T=None):
        """Sum of terms (column, scale, sign) in units of its spread over all rows"""
        v = sum(w * self.T[c, a] for c, a, w in p)
        z = v if T is None else sum(w * T[c, a] for c, a, w in p)
        return (z - v.mean()) / v.std()

    def marks(self, P):
        """Coordinates P [H, n, 2] -> log evidence of the marks of the classes, best over the grid replaced by its mean [H]"""
        out = []
        D, Y, n, f = torch.cdist(P, P) ** 2, self.Y, self.n, self.k - 1
        E = torch.eye(n, dtype=torch.float64)
        for l, s in itertools.product(LENGTHS, NOISES):
            K = torch.exp(-D / (2 * l * l)) + 1. + s * E                                     # a constant is free
            R = torch.linalg.cholesky(K)
            a = torch.linalg.solve_triangular(R, Y.expand(len(P), -1, -1), upper=False)
            out.append(-f * R.diagonal(dim1=1, dim2=2).log().sum(1) - (n * f / 2) * ((a ** 2).sum((1, 2)) / (n * f)).log())
        return torch.logsumexp(torch.stack(out), 0) - math.log(len(out))

    def price(self, h):
        """log chance of a structure: number of terms halves the chance, columns and scales alike"""
        m = len(h[0]) + len(h[1])
        return -m * math.log(2 * self.d * self.s)

    @staticmethod
    def said(p, q):
        """One name for all that is the same plane: the order of the terms, of the parts, and the sign of a part do not matter"""
        def one(p):
            p = tuple(sorted(p))
            return tuple((c, a, w * p[0][2]) for c, a, w in p) if p else p
        return tuple(sorted((one(p), one(q)), key=lambda v: (-len(v), v)))

    def look(self, H, got, chunk=256):
        H = [h for h in dict.fromkeys(H) if h not in got]
        for i in range(0, len(H), chunk):
            h = H[i:i + chunk]
            P = torch.stack([torch.stack([self.part(p)[:self.n] if p else torch.zeros(self.n, dtype=torch.float64) for p in e], 1) for e in h])
            for e, v in zip(h, self.marks(P).tolist()):
                got[e] = v + self.price(e)
        self.tried += len(H)

    def search(self):
        """-> [(log evidence of the marks with price, (p, q))], best first"""
        got, one = {}, [(c, a, 1.) for c in range(self.d) for a in range(self.s)]
        self.look([self.said((x,), ()) for x in one], got)
        self.look([self.said((x,), (z,)) for x, z in itertools.combinations(one, 2) if x[0] != z[0]], got)
        done = set()
        for _ in range(self.most):
            top = [h for h in sorted(got, key=got.get, reverse=True)[:self.keep] if h not in done]
            if not top:
                break
            new = []
            for p, q in top:
                done.add((p, q))
                if len(p) + len(q) >= self.most:
                    continue
                used = {t[0] for t in p + q}
                for c, a, _ in one:
                    if c not in used:
                        for w in (1., -1.):
                            new.append(self.said(p + ((c, a, w),), q))
                            if q:
                                new.append(self.said(p, q + ((c, a, w),)))
                            elif w > 0:
                                new.append(self.said(p, ((c, a, w),)))
                for i, t in enumerate(p + q):                                                # a term taken out, moved over, turned, or on another scale
                    P, Q = tuple(u for u in p if u != t), tuple(u for u in q if u != t)
                    if P or Q:
                        new.append(self.said(P or Q, Q if P else ()))
                    if P or Q:
                        new.append(self.said(P + ((t,) if t in q else ()), Q + ((t,) if t in p else ())))
                    for v in [(t[0], a, w) for a in range(self.s) for w in (1., -1.) if (a, w) != t[1:]]:
                        new.append(self.said(P + ((v,) if t in p else ()), Q + ((v,) if t in q else ())))
            self.look([h for h in new if h[0]], got)
        return sorted(((v, h) for h, v in got.items()), key=lambda e: -e[0])


def places(M, H, T, A, most=12, near=15.):
    """The best planes of a search as "theories" for ``correction.Corrected``. T [columns, scales, rows]: as in ``Planes`` (labelled rows, then rows to centre on); A the same of the asked rows -> trends V, W (sum and difference of the parts), places, log chance before any label"""
    V, W, C, logp, n = [], [], [], [], M.n
    for v, h in H[:most]:
        if v < H[0][0] - near:
            break
        z = [torch.stack([M.part(p, Q) if p else torch.zeros(Q.shape[-1], dtype=torch.float64) for p in h], 1).numpy() for Q in (M.T, torch.as_tensor(A).double())]
        for s in (1., -1.) if h[1] else (1.,):
            t = z[0][:, 0] + s * z[0][:, 1]
            o, f = np.sort(t[n:]), lambda x: norm.ppf((np.searchsorted(o, x) + .5) / (len(o) + 1))      # places of the ranks, as the reader wants them
            V.append(f(t[:n])), W.append(f(z[1][:, 0] + s * z[1][:, 1])), C.append((z[0][:n], z[1], z[0][n:], h)), logp.append(M.price(h) - (math.log(2) if h[1] else 0.))
    return np.stack(V), np.stack(W), C, np.array(logp)
