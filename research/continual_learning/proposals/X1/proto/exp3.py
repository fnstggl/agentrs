"""Exp3: contradictory evidence / changing mechanism (failure mode F2 and a local remedy).
Low-dim stream of Exp1 (100 tasks). After task 50 the mechanism changes on half of the input space:
f'(x) = f(x) + 1.5 * sigmoid((x_1 - 0.5)/0.03). Final evaluation is against the CURRENT mechanism, separately on
test sets of regions in the changed half (x_1 centre > 0.6) and the unchanged half (< 0.4).
Methods: AEN (pure commutative evidence = joint ridge, revises only by dilution), AEN with global exponential
forgetting (EW-RLS), AEN with surprise-gated local re-weighting (contradicted features' old evidence is shrunk,
everything else untouched), MLP sequential, MLP replay-all. Usage: exp3.py <seed>"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from aen import AEN, TilingFamily  # noqa: E402
from baselines import MLPLearner  # noqa: E402
from common import save_json  # noqa: E402
from streams import stream_lowdim  # noqa: E402

seed = int(sys.argv[1])
S = stream_lowdim(seed)
tasks, d, f = S["tasks"], S["d"], S["f"]
T, T_change = len(tasks), 50
rng = np.random.default_rng(seed + 4242)


def shift(X):
    return 1.5 / (1.0 + np.exp(-(X[:, 0] - 0.5) / 0.03))


# rewrite targets of post-change tasks with the new mechanism
for i, t in enumerate(tasks):
    if i >= T_change:
        t["ytr"] = f(t["Xtr"]) + shift(t["Xtr"]) + S["noise"] * rng.normal(size=len(t["ytr"]))
    t["f_new"] = f(t["Xte"]) + shift(t["Xte"])
centres = np.array([t["Xte"][:, 0].mean() for t in tasks])
changed = [i for i in range(T) if centres[i] > 0.6]
unchanged = [i for i in range(T) if centres[i] < 0.4]
widths = [0.5, 0.25, 0.125, 0.0625]


def fam():
    return TilingFamily("base", np.eye(d), np.zeros(d), np.ones(d), widths, 4, seed=seed * 101 + 1)


class AENGlobalDecay(AEN):
    def __init__(self, *a, gamma=0.9, **k):
        super().__init__(*a, **k); self.gamma = gamma

    def train_task(self, X, y):
        self.A = self.A * self.gamma; self.b = self.b * self.gamma
        self.observe(X, y)


class AENLocalRevision(AEN):
    """Before adding a batch, test whether it contradicts the current evidence: per active feature i, the mean
    residual of the batch samples activating i, standardised by the noise estimate, |z_i| > tau.
    Contradicted features get their OLD evidence shrunk (A <- D A D, b <- D b, D_ii = sqrt(rho)), which is an exact
    ridge problem on a well-defined re-weighted history; non-contradicted features are untouched."""

    def __init__(self, *a, tau=4.0, rho=0.02, **k):
        super().__init__(*a, **k); self.tau, self.rho = tau, rho; self.n_revisions = 0
        self.level_of = np.zeros(0, dtype=int)

    def train_task(self, X, y):
        if self.n > 0:
            Phi = self.features(X, grow=False)
            e = y - Phi @ self.solve()[:Phi.shape[1]]
            w = self.w
            sig2 = max((self.yy - 2 * w @ self.b + w @ (self.A @ w)) / self.n, 1e-6)
            cnt = np.asarray(Phi.sum(0)).ravel()
            mres = np.asarray(Phi.T @ e).ravel() / np.maximum(cnt, 1)
            z = np.abs(mres) * np.sqrt(np.maximum(cnt, 1)) / np.sqrt(sig2)
            # only features that already carry substantial old evidence (contradiction, not novelty), and not the
            # coarsest level (which pools many regions); thresholds fixed a priori, not tuned
            if len(self.level_of) < self.n_feat:
                lv = np.zeros(self.n_feat, dtype=int)
                for key, idx in self.index.items():
                    lv[idx] = key[1] if len(key) > 1 else -1
                self.level_of = lv
            old_ev = self.A.diagonal()[: len(cnt)]
            flag = (cnt >= 5) & (z > self.tau) & (old_ev >= 10) & (self.level_of[: len(cnt)] >= 1)
            flag[0] = False  # never revise the bias
            if flag.any():
                dvec = np.ones(self.n_feat); dvec[: len(flag)][flag] = np.sqrt(self.rho)
                Dm = sp.diags(dvec)
                self.A = (Dm @ self.A @ Dm).tocsr(); self.b = dvec * self.b
                self.n_revisions += int(flag.sum()); self.dirty = True
        self.observe(X, y)


def evaluate(predict):
    Xall = np.concatenate([t["Xte"] for t in tasks]); p = predict(Xall)
    errs, o = [], 0
    for t in tasks:
        n = len(t["f_new"]); errs.append(float(np.mean((p[o:o + n] - t["f_new"]) ** 2))); o += n
    errs = np.array(errs)
    return {"mse_changed_half": float(errs[changed].mean()), "mse_unchanged_half": float(errs[unchanged].mean()),
            "mse_all": float(errs.mean())}


out = {"seed": seed, "n_changed_tasks": len(changed), "n_unchanged_tasks": len(unchanged), "methods": {}}
learners = {"AEN_commutative": AEN([fam()], lam=1.0),
            "AEN_globaldecay0.9": AENGlobalDecay([fam()], lam=1.0, gamma=0.9),
            "AEN_localrevision": AENLocalRevision([fam()], lam=1.0),
            "MLP_seq": MLPLearner(d, seed=seed), "MLP_replayAll": MLPLearner(d, seed=seed, replay_size=20000)}
for name, L in learners.items():
    t0 = time.time()
    pre = None
    for i, t in enumerate(tasks):
        L.train_task(t["Xtr"], t["ytr"])
        if i == T_change - 1:
            pre = {"mse_unchanged_half_vs_old_truth_before_change": float(np.mean(
                [np.mean((L.predict(tasks[j]["Xte"]) - tasks[j]["fte"]) ** 2) for j in unchanged]))}
    r = evaluate(L.predict); r.update(pre); r["sec"] = time.time() - t0
    if hasattr(L, "n_revisions"):
        r["n_feature_revisions"] = L.n_revisions
    out["methods"][name] = r
    print(name, r, flush=True)
save_json(out, os.path.join(HERE, "results", f"exp3_seed{seed}.json"))
