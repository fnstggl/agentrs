"""LACE with latent-context forking (team X2): contradictory evidence forks a mechanism, it never overwrites it.

Per output j there is a list of contexts; each context holds additive counts C[c] (N_features x K) over the same
fixed conjunctive dictionary as lace.LACE.  The stream is cut into blocks of W samples (no task boundaries).
Block evidence under context c, marginalised over structures (uniform prior over groups):
     log p(block | c) = logsumexp_g S_g(C_c + M) - logsumexp_g S_g(C_c)
where S_g is the Dirichlet-multinomial log marginal likelihood of group g and M the block's counts (exact,
closed form -- no gradient steps, no replay).  The block is committed (pure addition) to the MAP context under a
CRP prior; a fresh context is opened when the block is better explained by an empty model.  Novel evidence
(unvisited cells) is predicted ~uniformly by every context, so it never triggers a fork; only contradiction
(visited cells with different outcomes) does.

mode: 'fork' (above) | 'static' (one context, plain accumulation) | 'decay' (one context, counts *= gamma per block)
"""
import numpy as np
from scipy.special import gammaln, logsumexp

from lace import ConjunctiveDict


class ForkLACE:
    def __init__(self, card, d_out, K, order=3, beta=0.5, alpha=1.0, W=10, mode="fork", gamma=0.95, top=8):
        self.D = ConjunctiveDict(card, order)
        self.gid = np.repeat(np.arange(len(self.D.groups)), self.D.ncell)    # feature -> group
        self.G = len(self.D.groups)
        self.d_out, self.K, self.beta, self.alpha, self.W = d_out, K, beta, alpha, W
        self.mode, self.gamma, self.top = mode, gamma, top
        self.ctx = [[np.zeros((self.D.N, K))] for _ in range(d_out)]       # counts per context
        self.S = [[np.zeros(self.G)] for _ in range(d_out)]                 # group scores per context
        self.nblk = [[0] for _ in range(d_out)]
        self.cur = [0] * d_out                                              # context of the last block
        self.pend_F, self.pend_Y = [], []
        self.assign_log = []

    def _cell(self, n):
        b, K = self.beta, self.K
        return gammaln(K * b) - gammaln(K * b + n.sum(-1)) + (gammaln(b + n) - gammaln(b)).sum(-1)

    def _pending(self, j):
        """Unique touched features and their pending counts M for output j."""
        if not self.pend_F:
            return np.zeros(0, dtype=np.int64), np.zeros((0, self.K))
        F = np.concatenate(self.pend_F)                         # (m*G,)
        Y = np.repeat(np.array([y[j] for y in self.pend_Y]), self.G)
        u, inv = np.unique(F, return_inverse=True)
        M = np.zeros((len(u), self.K))
        np.add.at(M, (inv, Y), 1.0)
        return u, M

    def _delta(self, j, c, u, M):
        C = self.ctx[j][c][u]
        d = self._cell(C + M) - self._cell(C)
        delta = np.zeros(self.G)
        np.add.at(delta, self.gid[u], d)
        return delta

    def _block_ll(self, j, u, M):
        """log p(pending block | context) for each existing context and for a fresh one."""
        lls = []
        for c in range(len(self.ctx[j])):
            S = self.S[j][c]
            lls.append(logsumexp(S + self._delta_cached(j, c, u, M)) - logsumexp(S))
        fresh = self._cell(M)
        dS = np.zeros(self.G)
        np.add.at(dS, self.gid[u], fresh - self._cell(np.zeros_like(M)))
        lls.append(logsumexp(dS) - np.log(self.G))
        return np.array(lls)

    def _delta_cached(self, j, c, u, M):
        return self._delta(j, c, u, M)

    def _choose(self, j, u, M):
        if self.mode != "fork":
            return 0
        lls = self._block_ll(j, u, M)
        n = np.array(self.nblk[j], dtype=float)
        tot = n.sum() + self.alpha
        # CRP prior; an existing but still empty context counts like a fresh one (and wins ties)
        logp = np.log(np.concatenate([np.where(n > 0, n, self.alpha), [self.alpha]]) / tot)
        return int(np.argmax(lls + logp))

    def predict_proba(self, x):
        Fx = self.D.all_cells(x[None])[0]
        P = np.zeros((self.d_out, self.K))
        for j in range(self.d_out):
            u, M = self._pending(j)
            c = self.cur[j] if len(u) == 0 else self._choose(j, u, M)
            if c == len(self.ctx[j]):          # fresh context: only the pending block is known
                C = np.zeros((self.D.N, self.K)); S = np.zeros(self.G)
            else:
                C = self.ctx[j][c]; S = self.S[j][c]
            if len(u):
                C = C.copy()
                dS = self._cell(C[u] + M) - self._cell(C[u])
                C[u] += M
                S = S.copy(); np.add.at(S, self.gid[u], dS)
            logw = S - logsumexp(S)
            gs = np.argsort(-logw)[: self.top]
            w = np.exp(logw[gs]); w /= w.sum()
            cnt = C[Fx[gs]]                                        # (top, K)
            P[j] = (w[:, None] * (cnt + self.beta) / (cnt.sum(-1, keepdims=True) + self.K * self.beta)).sum(0)
        return P

    def observe(self, x, y):
        self.pend_F.append(self.D.all_cells(x[None])[0])
        self.pend_Y.append(np.asarray(y))
        if len(self.pend_F) == self.W:
            self._commit()

    def _commit(self):
        rec = []
        for j in range(self.d_out):
            u, M = self._pending(j)
            c = self._choose(j, u, M)
            if c == len(self.ctx[j]):
                self.ctx[j].append(np.zeros((self.D.N, self.K)))
                self.S[j].append(np.zeros(self.G))
                self.nblk[j].append(0)
            if self.mode == "decay":
                self.ctx[j][c] *= self.gamma
                self.ctx[j][c][u] += M
                self.S[j][c] = np.add.reduceat(self._cell(self.ctx[j][c]), self.D.offset)
            else:
                d = self._delta(j, c, u, M)
                self.ctx[j][c][u] += M                             # pure addition
                self.S[j][c] += d
            self.nblk[j][c] += 1
            self.cur[j] = c
            rec.append(c)
        self.assign_log.append(rec)
        self.pend_F, self.pend_Y = [], []

    def n_contexts(self):
        return [len(c) for c in self.ctx]
