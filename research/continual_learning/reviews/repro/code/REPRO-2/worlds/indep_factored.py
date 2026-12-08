"""REPRO-2 item 7: independent implementation (from results/worlds/REPORT.md only; no import of clr.planning,
clr.analytic, clr.core.run_stream) of the key comparison 'factored per-variable mechanism library vs monolithic
model on held-out variants (new combinations of known mechanisms)'.

Environment = the benchmark generator clr.worlds.transition_stream (same configuration as the builder's
T100_V20_codes run: 100 tasks, 20 recurring variants, 8 mechanisms, codes context, 10 held-out variants).
x = [s, a, code_1..code_n], y = delta s.

Learners (all exact ridge on fixed random Fourier features, numpy, own code):
  ind-mono      : one ridge model on RFF(x) of the FULL input incl. codes (monolithic; sees codes)
  ind-mono-win20: ind-mono + a ridge residual correction fitted on the same 20 labelled transitions of the held-out
                  variant that the idwin20 router uses (fairness check for the window privilege)
  ind-fact      : per-variable library on RFF([s, a]); allocation at task boundaries: block of variable j goes to the
                  existing module with the lowest MSE if that MSE <= 1.5 x the 2-fold CV MSE of a fresh fit on the
                  block, else a new module.  Test-time routing variants:
                    code   : module last trained under the same code of variable j (needs codes + layout)
                    idwin20: module with the lowest MSE on 20 labelled transitions of the target variant (no codes)
                    oracle : module holding most training data of the TRUE mechanism (evaluator ground truth;
                             diagnostic upper bound only)
RFF lengthscale: 1 (default, 'unit') or sqrt(input dim) ('sqrtd', argv[3]) - a robustness check of our own choice.
Scores: pooled R^2 floored at -1 (builder's definition) on each held-out variant's in-distribution test set.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "src"))
from clr import worlds as W  # noqa: E402
from clr.streams import split_heldout  # noqa: E402


def r2(p, y):
    y = y.reshape(len(y), -1); p = p.reshape(len(p), -1)
    return max(-1.0, float(1 - ((p - y) ** 2).mean() / ((y - y.mean(0)) ** 2).mean()))


class RFF:
    def __init__(self, din, d, seed, scale=1.0):
        g = np.random.default_rng(4242 + seed)
        self.O = g.standard_normal((din, d)) / scale
        self.p = g.uniform(0, 2 * np.pi, d)

    def __call__(self, x):
        return np.concatenate([np.sqrt(2.0 / self.O.shape[1]) * np.cos(x @ self.O + self.p), np.ones((len(x), 1))], 1)


class Ridge:
    def __init__(self, d, k, lam=1e-2):
        self.A = np.zeros((d, d)); self.B = np.zeros((d, k)); self.lam = lam; self.W = None; self.n = 0

    def add(self, Z, Y):
        self.A += Z.T @ Z; self.B += Z.T @ Y.reshape(len(Z), -1); self.W = None; self.n += len(Z)

    def pred(self, Z):
        if self.W is None:
            self.W = np.linalg.solve(self.A + self.lam * np.eye(len(self.A)), self.B)
        return Z @ self.W


def main(seed, out, ls_mode="unit"):
    t0 = time.time()
    st = W.transition_stream(W.WorldSpec(seed=seed, n_mech=8), n_tasks=100, n_variants=20, context="codes",
                             n_train=100, n_test=200, n_heldout_variants=10, seed=seed)
    train, held = split_heldout(st)
    n = st.out_dim; c = 3; m = st.in_dim - n * (1 + c); sa = n + m
    # monolithic
    ls = (lambda d: 1.0) if ls_mode == "unit" else (lambda d: float(np.sqrt(d)))   # RFF lengthscale
    fm = RFF(st.in_dim, 1000, seed, scale=ls(st.in_dim))
    mono = Ridge(1001, n)
    for t in train.tasks:
        mono.add(fm(t.x_train), t.y_train)
    # factored library
    ff = RFF(sa, 300, seed + 1, scale=ls(sa))
    mods = [[] for _ in range(n)]
    codemap = [dict() for _ in range(n)]
    truth_of = [dict() for _ in range(n)]          # evaluator-only bookkeeping: module -> counts of true mech ids
    for t in train.tasks:
        Z = ff(t.x_train[:, :sa]); Y = t.y_train
        for j in range(n):
            y = Y[:, j]
            h = len(Z) // 2
            cv = []
            for tr, te in ((slice(0, h), slice(h, None)), (slice(h, None), slice(0, h))):
                r = Ridge(301, 1); r.add(Z[tr], y[tr]); cv.append(float(((r.pred(Z[te])[:, 0] - y[te]) ** 2).mean()))
            errs = [float(((mm.pred(Z)[:, 0] - y) ** 2).mean()) for mm in mods[j]]
            if errs and min(errs) <= 1.5 * np.mean(cv):
                k = int(np.argmin(errs))
            else:
                mods[j].append(Ridge(301, 1)); k = len(mods[j]) - 1
            mods[j][k].add(Z, y)
            code = tuple(np.round(t.x_train[0, sa + j * c: sa + (j + 1) * c], 9))
            codemap[j][code] = k
            tid = int(t.meta["mech_ids"][j]); truth_of[j].setdefault(k, {}); truth_of[j][k][tid] = truth_of[j][k].get(tid, 0) + 1
    res = dict(seed=seed, ls_mode=ls_mode, modules=int(sum(len(x) for x in mods)),
               true_pairs=len({(j, int(t.meta["mech_ids"][j])) for t in train.tasks for j in range(n)}),
               scores={"ind-mono": [], "ind-fact-code": [], "ind-fact-idwin20": [], "ind-fact-oracle": []},
               code_unknown=0)
    for t in held:
        res["scores"]["ind-mono"].append(r2(mono.pred(fm(t.x_test)), t.y_test))
        # fairness check: the monolithic model gets the same 20 labelled transitions of the held-out variant as the
        # idwin20 router, used as a residual correction (ridge, lam = 1, on a copy; the library itself is unchanged)
        Fw = fm(t.x_train[:20]); resid = t.y_train[:20] - mono.pred(Fw)
        rc = Ridge(Fw.shape[1], n, lam=1.0); rc.add(Fw, resid)
        res["scores"].setdefault("ind-mono-win20", []).append(r2(mono.pred(fm(t.x_test)) + rc.pred(fm(t.x_test)), t.y_test))
        Zt = ff(t.x_test[:, :sa]); Zw = ff(t.x_train[:20, :sa])
        pc, pw, po = (np.zeros_like(t.y_test) for _ in range(3))
        for j in range(n):
            code = tuple(np.round(t.x_test[0, sa + j * c: sa + (j + 1) * c], 9))
            kc = codemap[j].get(code)
            if kc is None:
                res["code_unknown"] += 1
                kc = 0
            kw = int(np.argmin([((mm.pred(Zw)[:, 0] - t.y_train[:20, j]) ** 2).mean() for mm in mods[j]]))
            tid = int(t.meta["mech_ids"][j])
            cand = [(cnt.get(tid, 0), k) for k, cnt in truth_of[j].items()]
            ko = max(cand)[1]
            pc[:, j] = mods[j][kc].pred(Zt)[:, 0]; pw[:, j] = mods[j][kw].pred(Zt)[:, 0]; po[:, j] = mods[j][ko].pred(Zt)[:, 0]
        res["scores"]["ind-fact-code"].append(r2(pc, t.y_test))
        res["scores"]["ind-fact-idwin20"].append(r2(pw, t.y_test))
        res["scores"]["ind-fact-oracle"].append(r2(po, t.y_test))
    res["means"] = {k: float(np.mean(v)) for k, v in res["scores"].items()}
    res["wall_s"] = time.time() - t0
    with open(out + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(out + ".tmp", out)
    print(json.dumps({k: res[k] for k in ("seed", "modules", "true_pairs", "means", "code_unknown", "wall_s")}))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "unit")
