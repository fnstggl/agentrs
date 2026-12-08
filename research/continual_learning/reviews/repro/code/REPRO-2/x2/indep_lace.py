"""REPRO-2 independent implementation of the X2 LACE compositional-toy evaluation (item 5).

Written from the WRITTEN description only (proposals/X2/PROPOSAL.md sections 2.2-2.3 and 6 "World (Exp A/A2/B)"),
not from proposals/X2/proto/*.py.  Nothing here imports the builder's code.

World (PROPOSAL 6): d ternary state variables + one ternary action; next-state variable j = random table over
(n_par parents, action); observed value replaced by a uniform random value with prob. 0.1; evaluation against the
noise-free table.  Task = every variable restricted to a random 2-of-3 value subset (action: 2 of 3).  100 tasks x 100
train samples, 200 test samples per task, 30 held-out tasks = subset combinations not used for training.

Learner (PROPOSAL 2.2-2.3): for every output j and every candidate group S (all subsets of the d+1 inputs with
|S| <= k), Dirichlet(beta)-categorical counts per joint value of x_S.  Group evidence = exact Dirichlet-multinomial
marginal likelihood; prediction = Bayesian model average over the top-8 groups (uniform group prior).  Learning is
count addition only; no task ids, no boundaries, no parent structure, no mechanism identity are given.

Variants (privileged-information / robustness audit):
  --k            dictionary order (3 = matched to the order-3 world: the only 'privilege' LACE gets is this match)
  --corr         within-task input correlation: each state variable copies its predecessor's value (if allowed by
                 its subset) with this probability -> parents are confounded with proxies inside a task.

Metric: R[t,i] = accuracy on task i's test set after training on tasks 0..t (every task, every t: full matrix).
Forgetting F_i = max_{k in [i, T-1]} R[k,i] - R[T-1,i] (src/clr/evalx/PROTOCOL.md section 5 C).
Outputs one JSON per (seed, variant) with the full R matrix, held-out curve, structure recovery.
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
from scipy.special import gammaln


def make_world(seed, d=10, n_par=2, K=3, A=3):
    g = np.random.default_rng(10_000_000 + seed)          # own seed stream (independent of the builder's)
    parents = [tuple(sorted(g.choice(d, size=n_par, replace=False).tolist())) for _ in range(d)]
    tables = [g.integers(0, K, size=(K,) * n_par + (A,)) for _ in range(d)]
    return dict(d=d, K=K, A=A, parents=parents, tables=tables)


def clean_next(w, X):
    d = w["d"]
    out = np.empty((len(X), d), dtype=np.int64)
    for j in range(d):
        idx = tuple(X[:, p] for p in w["parents"][j]) + (X[:, d],)
        out[:, j] = w["tables"][j][idx]
    return out


def draw_task(w, g):
    V = [np.sort(g.choice(w["K"], 2, replace=False)) for _ in range(w["d"])]
    Va = np.sort(g.choice(w["A"], 2, replace=False))
    return V, Va


def task_key(t):
    return tuple(tuple(int(x) for x in v) for v in t[0]) + (tuple(int(x) for x in t[1]),)


def sample(w, task, n, g, corr=0.0, noise=0.1):
    V, Va = task
    d = w["d"]
    X = np.empty((n, d + 1), dtype=np.int64)
    for i in range(d):
        X[:, i] = V[i][g.integers(0, 2, n)]
        if corr > 0 and i > 0:
            # copy the predecessor's value where the task allows that value for variable i
            cp = (g.random(n) < corr) & np.isin(X[:, i - 1], V[i])
            X[cp, i] = X[cp, i - 1]
    X[:, d] = Va[g.integers(0, 2, n)]
    Yc = clean_next(w, X)
    flip = g.random(Yc.shape) < noise
    Y = np.where(flip, g.integers(0, w["K"], Yc.shape), Yc)
    return X, Y, Yc


class CountBMA:
    """Independent LACE-style learner: dense count tensors per candidate group (only visited cells are non-zero)."""

    def __init__(self, n_in, card, d_out, K, k=3, beta=0.5, top=8):
        self.groups = [S for r in range(k + 1) for S in itertools.combinations(range(n_in), r)]
        self.card, self.d_out, self.K, self.beta, self.top = card, d_out, K, beta, top
        self.ncell = [int(np.prod([card[v] for v in S])) if S else 1 for S in self.groups]
        self.counts = [np.zeros((nc, d_out, K), dtype=np.int64) for nc in self.ncell]
        self._ev = None

    def _cell(self, X, S):
        c = np.zeros(len(X), dtype=np.int64)
        for v in S:
            c = c * self.card[v] + X[:, v]
        return c

    def learn(self, X, Y):
        for gi, S in enumerate(self.groups):
            c = self._cell(X, S)
            for j in range(self.d_out):
                np.add.at(self.counts[gi][:, j, :], (c, Y[:, j]), 1)
        self._ev = None

    def evidence(self):
        if self._ev is None:
            b, K = self.beta, self.K
            ev = np.empty((len(self.groups), self.d_out))
            for gi, N in enumerate(self.counts):
                tot = N.sum(-1)                                            # (ncell, d_out)
                lm = gammaln(K * b) - gammaln(K * b + tot) + (gammaln(N + b) - gammaln(b)).sum(-1)
                ev[gi] = lm.sum(0)
            self._ev = ev
        return self._ev

    def predict(self, X):
        ev = self.evidence()
        out = np.empty((len(X), self.d_out), dtype=np.int64)
        for j in range(self.d_out):
            order = np.argsort(-ev[:, j])[:self.top]
            w = np.exp(ev[order, j] - ev[order, j].max()); w /= w.sum()
            P = np.zeros((len(X), self.K))
            for wk, gi in zip(w, order):
                N = self.counts[gi][self._cell(X, self.groups[gi]), j, :].astype(float)
                P += wk * (N + self.beta) / (N.sum(-1, keepdims=True) + self.K * self.beta)
            out[:, j] = P.argmax(-1)
        return out

    def map_groups(self):
        ev = self.evidence()
        return [self.groups[i] for i in ev.argmax(0)]


def run(seed, k, n_par, corr, T=100, n_train=100, n_test=200, n_held=30):
    w = make_world(seed, n_par=n_par)
    g = np.random.default_rng(20_000_000 + seed)
    d = w["d"]
    tasks = [draw_task(w, g) for _ in range(T)]
    seen = {task_key(t) for t in tasks}
    held = []
    while len(held) < n_held:
        t = draw_task(w, g)
        if task_key(t) not in seen and task_key(t) not in {task_key(h) for h in held}:
            held.append(t)
    train = [sample(w, t, n_train, g, corr)[:2] for t in tasks]
    test = [sample(w, t, n_test, g, corr) for t in tasks]
    htest = [sample(w, t, n_test, g, corr) for t in held]
    trainX = {tuple(x) for X, _ in train for x in X}
    novelty = float(np.mean([tuple(x) not in trainX for X, _, _ in htest for x in X]))
    card = [w["K"]] * d + [w["A"]]
    L = CountBMA(d + 1, card, d, w["K"], k=k)
    R = np.full((T, T), np.nan)
    held_curve = []
    struct = []
    truth = [tuple(sorted(list(w["parents"][j]) + [d])) for j in range(d)]
    t0 = time.time()
    for t in range(T):
        L.learn(*train[t])
        for i in range(t + 1):
            X, _, Yc = test[i]
            R[t, i] = float((L.predict(X) == Yc).mean())
        held_curve.append(float(np.mean([(L.predict(X) == Yc).mean() for X, _, Yc in htest])))
        struct.append(float(np.mean([tuple(sorted(S)) == tr for S, tr in zip(L.map_groups(), truth)])))
    fin = R[T - 1]
    best = np.nanmax(R, axis=0)
    forg = best - fin
    return dict(seed=seed, k=k, n_par=n_par, corr=corr, R=R.tolist(), heldout_curve=held_curve,
                structure_recovery=struct, novelty_heldout_configs=novelty,
                final_seen=float(fin.mean()), worst_seen=float(fin.min()), heldout_final=held_curve[-1],
                forgetting_mean=float(forg[:T - 1].mean()), forgetting_max=float(forg[:T - 1].max()),
                min_R_ever_after_learning=float(np.nanmin([R[t, i] for i in range(T) for t in range(i, T)])),
                wall_s=time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--n_par", type=int, default=2)
    ap.add_argument("--corr", type=float, default=0.0)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = run(a.seed, a.k, a.n_par, a.corr, T=a.T)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({k: v for k, v in res.items() if k not in ("R", "heldout_curve", "structure_recovery")}))
