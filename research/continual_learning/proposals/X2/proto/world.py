"""Factored causal world with sparse mechanisms (team X2 prototype).

State s in {0..K-1}^d, action a in {0..A-1}.  Each next-state variable j is produced by a
*mechanism* s'_j = f_j(s_{p1(j)}, s_{p2(j)}, a), a random table over K*K*A cells; with probability
`noise` the observed value is replaced by a uniform random value.  Evaluation always uses the
noise-free mechanism output.

A *task* restricts the state distribution: variable i is drawn uniformly from a task-specific subset
V_i (size `sub`) of its values, the action from a subset of actions.  Different tasks therefore show
different (overlapping) regions of the joint space; a held-out task is an unseen combination of
subsets.  Every task obeys the same mechanisms (Experiment A) unless a regime switch is applied
(Experiment B).
"""
import numpy as np


class FactoredWorld:
    def __init__(self, d=10, K=3, A=3, n_parents=2, noise=0.1, seed=0):
        self.d, self.K, self.A, self.noise = d, K, A, noise
        rng = np.random.default_rng(seed)
        self.parents = np.stack([rng.choice(d, size=n_parents, replace=False) for _ in range(d)])
        self.n_cells = K ** n_parents * A
        self.tables = [rng.integers(0, K, size=self.n_cells) for _ in range(d)]  # regime 0
        self.card = np.array([K] * d + [A])  # cardinalities of the input variables (state..., action)

    def new_regime(self, vars_to_change, seed):
        """Return a list of tables where the mechanisms of `vars_to_change` are redrawn."""
        rng = np.random.default_rng(seed)
        tabs = [t.copy() for t in self.tables]
        for j in vars_to_change:
            new = rng.integers(0, self.K, size=self.n_cells)
            # guarantee a genuine change on most cells (contradiction, not just novelty)
            same = new == tabs[j]
            new[same] = (tabs[j][same] + 1 + rng.integers(0, self.K - 1, size=same.sum())) % self.K
            tabs[j] = new
        return tabs

    def cell(self, X, j):
        p = self.parents[j]
        idx = np.zeros(len(X), dtype=np.int64)
        for v in p:
            idx = idx * self.K + X[:, v]
        return idx * self.A + X[:, self.d]

    def clean_next(self, X, tables=None):
        tables = self.tables if tables is None else tables
        return np.stack([tables[j][self.cell(X, j)] for j in range(self.d)], axis=1)

    def sample_task(self, rng, sub=2, sub_a=2):
        V = [np.sort(rng.choice(self.K, size=sub, replace=False)) for _ in range(self.d)]
        Va = np.sort(rng.choice(self.A, size=sub_a, replace=False))
        return V, Va

    def sample(self, task, n, rng, tables=None):
        V, Va = task
        X = np.empty((n, self.d + 1), dtype=np.int64)
        for i in range(self.d):
            X[:, i] = rng.choice(V[i], size=n)
        X[:, self.d] = rng.choice(Va, size=n)
        Yc = self.clean_next(X, tables)
        flip = rng.random(Yc.shape) < self.noise
        Y = np.where(flip, rng.integers(0, self.K, size=Yc.shape), Yc)
        return X, Y, Yc


def onehot_inputs(X, card):
    off = np.concatenate([[0], np.cumsum(card)[:-1]])
    Z = np.zeros((len(X), int(card.sum())), dtype=np.float32)
    rows = np.arange(len(X))[:, None]
    Z[rows, X + off[None, :]] = 1.0
    return Z
