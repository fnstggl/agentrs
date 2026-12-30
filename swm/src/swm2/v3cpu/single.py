"""One graph out of a belief (review R000098, F147): lock one stored computation with its places at a few labels, renew only its reading later, cut its learned part out, put it back"""
import itertools

import numpy as np
import torch

from . import edits as ED, readers as RE, sharp as SP, sums as SU


def reading(R, name, a, U, y, A, at):
    """Hypothesis (name, a) of the recall R, its borders, names and blur from the first n labels for n in ``at`` -> [labels, rows, k]"""
    v = R.number(R.items[name][0], [a], torch.cat([torch.as_tensor(U, dtype=torch.float32), torch.as_tensor(A, dtype=torch.float32)]))[0]
    return np.stack([RE.Heard(y[:n], R.k, R.blur).tell(v[:n], v[len(U):])[0].numpy() for n in at])


def lock(R, H, pool, most=24):
    """The hypothesis whose forecasts on unlabelled rows lose least if the whole belief is right -> (name, a). H: hypotheses, best first"""
    w = np.exp([h[0] - H[0][0] for h in H[:most]])
    P = np.stack([R.heard.tell(R.number(R.items[n][0], [a], R.X)[0], R.number(R.items[n][0], [a], torch.as_tensor(pool, dtype=torch.float32))[0])[0].numpy() for _, n, a, _ in H[:most]])
    belief = np.einsum("h,hrk->rk", w / w.sum(), P)
    return H[int(np.einsum("rk,hrk->h", belief, np.log(np.maximum(P, 1e-4))).argmax())][1:3]


def cut(R, name, a, nets=41, orders=120):
    """The learned part exchanged for the best of as many untaught nets on the same columns by the same labels; joined column and share stay; every order of the columns, a random 120 where there are more -> (recall over untaught nets, name, a)"""
    from . import book as BK
    m = R.items[name][1]
    T = SP.Sharp({f"net {i}": BK.blank(m, 500 + i) for i in range(nets)}, R.X.numpy(), R.y, R.k, blur=R.blur)
    p = [*dict.fromkeys(itertools.permutations(a[:-2]))]
    B = [(*p[i], *a[-2:]) for i in np.random.default_rng(0).permutation(len(p))[:orders]]
    got = [(float(l), q, b) for q in T.items for b, l in zip(B, T.heard.evidence(T.number(T.items[q][0], B, T.X)))]
    return T, *max(got, key=lambda g: g[0])[1:]


class Mind:
    """Whole computations and sums on learned scales under one belief: a hypothesis is ("whole", item, assignment) or ("sum", terms); both forms are equally likely beforehand, all is judged by the same exact chance of the labels. ``lang`` None: wholes only,
    ``items`` empty: sums only"""

    def __init__(self, items, lang, U, y, k, seed=0, blur=None, habit=None):
        self.k, self.R = k, SP.Sharp(items, U, y, k, seed=seed, blur=blur, habit=habit) if items else None
        self.Q = SU.Sums(lang, U, y, k, blur=blur) if lang is not None else None

    @classmethod
    def of(cls, R, lang):
        """Around a recall that is there already"""
        M = cls({}, lang, R.X.numpy(), R.y.numpy() if hasattr(R.y, "numpy") else R.y, R.k, blur=getattr(R, "blur", None))
        M.R = R
        return M

    def search(self, wholes=None, start=()):
        """wholes: hypotheses of the recall if they are known already -> [(log, hypothesis)], best first"""
        H = [(v, ("whole", n, a)) for v, n, a, _ in (wholes if wholes is not None else ED.merged(self.R.search()))] if self.R else []
        G = [(v, ("sum", h)) for v, h in self.Q.search(start)] if self.Q else []
        return sorted(H + G, key=lambda h: -h[0])

    def number(self, h, X):
        if h[0] == "whole":
            return self.R.number(self.R.items[h[1]][0], [h[2]], torch.as_tensor(X, dtype=torch.float32))[0]
        return self.Q.number(self.Q.terms(X), [h[1]])[0]

    def tell(self, h, A):
        T = self.R or self.Q
        return T.heard.tell(self.number(h, T.X), self.number(h, A))[0].numpy()

    def forecasts(self, H, A, most=24):
        """-> weights of the best hypotheses, their forecasts [H, rows, k]"""
        w = np.exp([v - H[0][0] for v, _ in H[:most]])
        return w / w.sum(), np.stack([self.tell(h, A) for _, h in H[:most]])

    def lock(self, H, pool):
        """The hypothesis whose forecasts on unlabelled rows lose least if the whole belief is right"""
        w, P = self.forecasts(H, pool)
        return H[int(np.einsum("rk,hrk->h", np.einsum("h,hrk->rk", w, P), np.log(np.maximum(P, 1e-4))).argmax())][1]

    def reading(self, h, U, y, A, at):
        """One hypothesis, its borders, names and blur from the first n labels -> [labels, rows, k]"""
        v, a, blur = self.number(h, U), self.number(h, A), (self.R or self.Q).heard
        out = []
        for n in at:
            H = RE.Heard(y[:n], self.k)
            H.blur = blur.blur
            out.append(H.tell(v[:n], a)[0].numpy())
        return np.stack(out)

    def cut(self, h):
        """The learned part exchanged, places, weights and labels the same -> (Mind, hypothesis): a whole for the best untaught net on its columns, the scales of a sum for plain columns"""
        X, y = (self.R or self.Q).X.numpy(), (self.R or self.Q).heard.y.numpy()
        if h[0] == "whole":
            T, n, a = cut(self.R, h[1], h[2])
            M = Mind(T.items, None, X, y, self.k)
            return M, ("whole", n, a)
        return Mind({}, SU.plain(), X, y, self.k), ("sum", tuple((c, 0, w) for c, _, w in h[1]))


def recall(items, U, y, k, seed, blur=None, habit=None):
    """-> the recall at the labels given and its hypotheses, best first"""
    R = SP.Sharp(items, U, y, k, seed=seed, blur=blur, habit=habit)
    return R, ED.merged(R.search())
