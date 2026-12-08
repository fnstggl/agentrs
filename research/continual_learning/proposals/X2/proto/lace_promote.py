"""LACE slow path: evidence-driven promotion of higher-order groups with exact backfill from the ledger (team X2).

Base: lace.LACE with an order-k dictionary (fast path = addition).  Every `every` tasks (a "sleep" phase) and for
every output j, the greedy Bayesian-network move is tried: candidates S* + {v} for the current MAP group S* of j
(including already-promoted groups); each candidate's counts are BACKFILLED from the append-only ledger (one pass
over the history), its Dirichlet evidence compared with S*'s; if it wins by `margin` nats it is promoted and from
then on updated by addition like every other group.  Because of the backfill, a promoted group's statistics equal
those of a learner that had the group from the start (exact).
"""
import numpy as np
from scipy.special import gammaln, logsumexp

from lace import LACE


class PromotingLACE(LACE):
    def __init__(self, card, d_out, K, order=3, beta=0.5, every=10, margin=3.0, max_order=6):
        super().__init__(card, d_out, K, order=order, beta=beta)
        self.every, self.margin, self.max_order = every, margin, max_order
        self.ledgerX, self.ledgerY = [], []                  # append-only experience ledger
        self.extra = [[] for _ in range(d_out)]               # per output: list of (group tuple, counts (cells,K))
        self.ntask = 0
        self.backfill_samples = 0                             # cost accounting: samples re-read from the ledger
        self.promotions = []

    def _cells(self, X, g):
        idx = np.zeros(len(X), dtype=np.int64)
        for v in g:
            idx = idx * self.D.card[v] + X[:, v]
        return idx

    def _counts(self, X, y, g):
        nc = int(np.prod(self.D.card[list(g)]))
        return np.bincount(self._cells(X, g) * self.K + y, minlength=nc * self.K).reshape(nc, self.K)

    def _ev(self, C):
        b, K = self.beta, self.K
        return float((gammaln(K * b) - gammaln(K * b + C.sum(-1)) + (gammaln(b + C) - gammaln(b)).sum(-1)).sum())

    def update(self, X, Y):
        super().update(X, Y)
        self.ledgerX.append(X); self.ledgerY.append(Y)
        for j in range(self.d_out):
            for k, (g, C) in enumerate(self.extra[j]):
                self.extra[j][k] = (g, C + self._counts(X, Y[:, j], g))
        self.ntask += 1
        if self.ntask % self.every == 0:
            self.sleep()

    def _all_scores(self, j):
        S = self.scores()[:, j]
        groups = list(self.D.groups) + [g for g, _ in self.extra[j]]
        ev = np.concatenate([S, [self._ev(C) for _, C in self.extra[j]]])
        return groups, ev

    def sleep(self):
        X = np.vstack(self.ledgerX); Y = np.vstack(self.ledgerY)
        for j in range(self.d_out):
            groups, ev = self._all_scores(j)
            best = int(np.argmax(ev)); g0 = groups[best]
            if len(g0) >= self.max_order:
                continue
            cands = [tuple(sorted(g0 + (v,))) for v in range(len(self.D.card)) if v not in g0]
            cands = [c for c in cands if c not in groups]
            if not cands:
                continue
            self.backfill_samples += len(X) * len(cands)
            Cs = [self._counts(X, Y[:, j], c) for c in cands]
            evs = [self._ev(C) for C in Cs]
            k = int(np.argmax(evs))
            if evs[k] > ev[best] + self.margin:
                self.extra[j].append((cands[k], Cs[k]))
                self.promotions.append((self.ntask, j, cands[k]))

    def predict_proba(self, X, top=8):
        P = np.zeros((len(X), self.d_out, self.K))
        Sbase = self.scores()
        F = self.D.all_cells(X)
        for j in range(self.d_out):
            groups, ev = self._all_scores(j)
            logw = ev - logsumexp(ev)
            gs = np.argsort(-logw)[:top]
            w = np.exp(logw[gs]); w /= w.sum()
            G0 = len(self.D.groups)
            for wk, gi in zip(w, gs):
                if gi < G0:
                    c = self.C[F[:, gi], j, :].astype(float)
                else:
                    g, C = self.extra[j][gi - G0]
                    c = C[self._cells(X, g)].astype(float)
                P[:, j, :] += wk * (c + self.beta) / (c.sum(-1, keepdims=True) + self.K * self.beta)
        return P

    def map_groups(self):
        out = []
        for j in range(self.d_out):
            groups, ev = self._all_scores(j)
            out.append(groups[int(np.argmax(ev))])
        return out

    def active_params(self):
        tot = 0
        for j in range(self.d_out):
            g = self.map_groups()[j]
            tot += int(np.prod(self.D.card[list(g)])) * self.K
        return tot

    def state_size(self):
        s = super().state_size()
        s["lazy_ints"] += int(sum(C.size for e in self.extra for _, C in e))
        s["ledger_ints"] = int(sum(x.size + y.size for x, y in zip(self.ledgerX, self.ledgerY)))
        s["backfill_samples"] = int(self.backfill_samples)
        s["promotions"] = len(self.promotions)
        return s
