"""Recall judged by the exact chance of the labels (DESIGN_READERS.md): a stored computation on some columns, some inputs empty, perhaps with a share of one more column added, gives one number; the classes are stretches along it (``readers.Heard``).
Same memory, same habit, same search as ``edits.Recall``, which reads the number by a smooth surface instead"""
import math

import numpy as np
import torch

from . import edits as ED, readers as RE

SHARE = (-1.6, -.8, -.4, .4, .8, 1.6)                                                        # of the added column, both in units of their own


class Sharp(ED.Recall):
    """An assignment: a column (or d for none) for every input, the added column (or d), the index of its share"""

    def __init__(self, items, X, y, k, seed=0, start=24, sweeps=2, keep=4, habit=None, blur=None):
        super().__init__(items, X, y, k, seed, True, start, sweeps, keep, habit)
        self.blur = blur or RE.Blur()
        self.heard = RE.Heard(self.y, k, self.blur)

    def number(self, f, A, X):
        """-> [H, rows]"""
        A = torch.as_tensor(np.array(A))
        Z = torch.cat([X, torch.zeros(len(X), 1)], 1)
        s = torch.tensor(SHARE)[A[:, -1]] * (A[:, -2] != self.d)
        return (torch.nan_to_num(f(Z[:, A[:, :-2]].transpose(0, 1))) + s[:, None] * Z[:, A[:, -2]].T) / (1 + s ** 2).sqrt()[:, None]

    def one(self, name, seeds=None):
        f, m = self.items[name]
        d, r, got, none = self.d, self.r, {}, self.d
        price = lambda b: self.habit.log(name, tuple(j == none for j in b[:-2]), b[-2] != none, len(self.items)) - self.ways(b[:-1]) - (math.log(len(SHARE)) if b[-2] != none else 0.)

        def look(B):
            B = [b for b in dict.fromkeys(B) if b not in got]
            if B:
                got.update({b: float(l) + price(b) for b, l in zip(B, self.heard.evidence(self.number(f, B, self.X)))})
        first = [tuple(a) for a in seeds or ()]
        for _ in range(6 if seeds else self.start):
            p = [int(j) for j in r.permutation(d)[:m]] + [none] * max(0, m - d)
            first.append((*[p[i] for i in r.permutation(m)], none, 0))
        look(first)
        for s in range((1 if seeds else self.sweeps) * (m + 1)):
            j, new = s % (m + 1), []
            for a in sorted(got, key=lambda a: -got[a])[:2 if seeds else self.keep]:
                for q in range(d + 1):
                    b = list(a)
                    if q in a[:-1] and q != none:
                        i = a.index(q)
                        b[i] = a[j] if i != j else b[i]
                    b[j] = q
                    if all(c == none for c in b[:-2]):
                        continue
                    if b[-2] == none:
                        new.append((*b[:-1], 0))
                    elif j == m:                                                             # another added column: every share
                        new += [(*b[:-1], h) for h in range(len(SHARE))]
                    else:
                        new.append(tuple(b))
            look(new)
        return got

    def search(self, only=None, seeds=None, top=8):
        out = {}
        for name in self.items if only is None else only:
            got = self.one(name, (seeds or {}).get(name))
            out[name] = sorted(((v, name, a, 0.) for a, v in got.items()), key=lambda h: -h[0])[:top]
        return out

    def answer(self, H, A, most=12, least=.01):
        l = np.array([h[0] for h in H])
        w, P, A = np.exp(l - l.max()), 0, torch.as_tensor(A, dtype=torch.float32)
        w, self.blurs = w / w.sum(), np.zeros(len(RE.SOFT))
        for g, (_, name, a, _) in list(zip(w, H))[:most]:
            if g < least and g != w[0]:
                continue
            f = self.items[name][0]
            p, b = self.heard.tell(self.number(f, [a], self.X)[0], self.number(f, [a], A)[0])
            P, self.blurs = P + g * p, self.blurs + g * b.numpy()
        self.blurs = self.blurs / self.blurs.sum()
        return (P / P.sum(1, keepdim=True)).numpy()
