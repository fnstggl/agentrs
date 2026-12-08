"""LACE prototype: Lazily-allocated, Additive, Conjunctive, Exact learner (team X2).

Knowledge state = additive sufficient statistics over a FIXED (data-independent) dictionary of sparse
conjunctive features: for every group S of <= `order` input variables and every joint value of x_S
("cell") there is one binary feature 1[x_S = cell].  The dictionary is fixed forever (it is a
function of the input schema only); cells are instantiated lazily on first visit, which is exact
because an un-visited cell has activation 0 on every historical input.

Two readouts on the same dictionary:
  * LACE   : per output, Bayesian model over groups (Dirichlet-categorical per cell, BDeu-like
             evidence per group = mechanism discovery), prediction = Bayesian model average.
             State = counts N[g][cell, j, v]; additive (commutative monoid), subtractable (abelian group).
  * DictRidge: ridge regression on ALL dictionary features jointly (uniform prior, kernel-ridge with an
             ANOVA kernel of order <= `order`); state = Gram A, cross-moment B (additive).
LACEFork (context forking for contradictory evidence) is in lace_fork.py.
"""
import itertools
import json
import numpy as np
from scipy.special import gammaln, logsumexp
import scipy.linalg as sla
import scipy.sparse as sp


class ConjunctiveDict:
    def __init__(self, card, order=3):
        self.card = np.asarray(card, dtype=np.int64)
        V = len(card)
        self.groups = [g for r in range(order + 1) for g in itertools.combinations(range(V), r)]
        self.ncell = np.array([int(np.prod(self.card[list(g)])) if g else 1 for g in self.groups])
        self.offset = np.concatenate([[0], np.cumsum(self.ncell)[:-1]])
        self.N = int(self.ncell.sum())

    def cells(self, X, gi):
        g = self.groups[gi]
        idx = np.zeros(len(X), dtype=np.int64)
        for v in g:
            idx = idx * self.card[v] + X[:, v]
        return idx

    def all_cells(self, X):
        """(n, G) global feature indices of the active features (exactly one per group)."""
        return np.stack([self.offset[gi] + self.cells(X, gi) for gi in range(len(self.groups))], axis=1)


class LACE:
    """Additive count statistics + evidence-based structure (mechanism) selection."""

    def __init__(self, card, d_out, K, order=3, beta=0.5):
        self.D = ConjunctiveDict(card, order)
        self.d_out, self.K, self.beta = d_out, K, beta
        # one flat count array over all dictionary features: (N_features, d_out, K)
        self.C = np.zeros((self.D.N, d_out, K), dtype=np.int64)
        self.n = 0

    # ---- learning: pure addition (order-invariant, mergeable) ----
    def update(self, X, Y):
        F = self.D.all_cells(X)                       # (n, G)
        n, G = F.shape
        j = np.arange(self.d_out)
        flat = ((F[:, :, None] * self.d_out + j[None, None, :]) * self.K + Y[:, None, :])  # (n,G,d_out)
        self.C += np.bincount(flat.ravel(), minlength=self.C.size).reshape(self.C.shape)
        self.n += n

    def merge(self, other):
        self.C += other.C
        self.n += other.n

    # ---- structure evidence (Dirichlet-multinomial marginal likelihood per group, per output) ----
    def scores(self):
        # cached: the evidence is a pure function of the statistics (invalidated by update/merge via n)
        if getattr(self, "_cache_n", None) == self.n and getattr(self, "_cache_id", None) == id(self.C):
            return self._cache_S
        b, K = self.beta, self.K
        Nc = self.C.sum(-1)                                            # (N, d_out)
        per_feat = (gammaln(K * b) - gammaln(K * b + Nc)) + (gammaln(b + self.C) - gammaln(b)).sum(-1)
        # sum features within each group
        S = np.add.reduceat(per_feat, self.D.offset, axis=0)           # (G, d_out)
        self._cache_n, self._cache_id, self._cache_S = self.n, id(self.C), S
        return S

    def predict_proba(self, X, S=None, top=8):
        S = self.scores() if S is None else S
        logw = S - logsumexp(S, axis=0, keepdims=True)                 # (G, d_out)
        F = self.D.all_cells(X)                                         # (n, G)
        P = np.zeros((len(X), self.d_out, self.K))
        for j in range(self.d_out):
            gs = np.argsort(-logw[:, j])[:top]
            w = np.exp(logw[gs, j]); w /= w.sum()
            for wk, g in zip(w, gs):
                c = self.C[F[:, g], j, :].astype(float)
                P[:, j, :] += wk * (c + self.beta) / (c.sum(-1, keepdims=True) + self.K * self.beta)
        return P

    def predict(self, X):
        return self.predict_proba(X).argmax(-1)

    def map_groups(self):
        S = self.scores()
        return [self.D.groups[g] for g in S.argmax(0)]

    # ---- size accounting ----
    def state_size(self):
        visited = (self.C.sum((1, 2)) > 0)
        return {"dense_ints": int(self.C.size),
                "lazy_ints": int(visited.sum() * self.d_out * self.K),   # only instantiated cells
                "visited_cells": int(visited.sum())}

    def active_params(self):
        """Parameters actually used by the MAP structure (one group per output)."""
        S = self.scores()
        return int(sum(self.D.ncell[g] * self.K for g in S.argmax(0)))

    # ---- persistence ----
    def save(self, path):
        np.savez_compressed(path, C=self.C, n=self.n, card=self.D.card,
                            meta=json.dumps({"d_out": self.d_out, "K": self.K, "beta": self.beta,
                                             "order": max(len(g) for g in self.D.groups)}))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        m = json.loads(str(z["meta"]))
        obj = cls(z["card"], m["d_out"], m["K"], order=m["order"], beta=m["beta"])
        obj.C = z["C"].astype(np.int64)
        obj.n = int(z["n"])
        return obj


class DictRidge:
    """Exact ridge on all conjunctive features (uniform prior) -- the 'no structure learning' ablation."""

    def __init__(self, card, d_out, K, order=3, lam=1.0):
        self.D = ConjunctiveDict(card, order)
        self.d_out, self.K, self.lam = d_out, K, lam
        self.A = np.zeros((self.D.N, self.D.N))
        self.B = np.zeros((self.D.N, d_out * K))
        self.W = None

    def _phi(self, X):
        F = self.D.all_cells(X)
        n, G = F.shape
        return sp.csr_matrix((np.ones(n * G), F.ravel(), np.arange(n + 1) * G),
                             shape=(n, self.D.N))

    def update(self, X, Y):
        Phi = self._phi(X)
        T = np.zeros((len(X), self.d_out * self.K))
        T[np.arange(len(X))[:, None], np.arange(self.d_out)[None, :] * self.K + Y] = 1.0
        G = (Phi.T @ Phi).tocoo()
        self.A[G.row, G.col] += G.data          # sparse accumulate (pairs are unique within G)
        self.B += Phi.T @ T
        self.W = None

    def solve(self):
        # exact: Cholesky of (A + lam I).  Only instantiated features matter (others have w=0 exactly).
        act = np.flatnonzero(np.diag(self.A) > 0)
        W = np.zeros_like(self.B)
        if len(act):
            Aa = self.A[np.ix_(act, act)]
            Aa[np.diag_indices_from(Aa)] += self.lam
            W[act] = sla.cho_solve(sla.cho_factor(Aa, lower=True, overwrite_a=True, check_finite=False),
                                   self.B[act], check_finite=False)
        self.W = W
        return W

    def predict(self, X):
        if self.W is None:
            self.solve()
        out = self._phi(X) @ self.W
        return out.reshape(len(X), self.d_out, self.K).argmax(-1)

    def state_size(self):
        act = int((np.diag(self.A) > 0).sum())
        return {"dense_floats": int(self.A.size + self.B.size),
                "lazy_floats": int(act * act + act * self.B.shape[1]), "visited_cells": act}
