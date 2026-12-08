"""R2-GEN check X1-b: do AEN's immutable view families generalise to NOVEL COMBINATIONS of seen factor values?

Stream (built here, d = 4): x = U s + Q z with U (4x2) orthonormal, z ~ N(0, 0.3^2) nuisance in the complement, and an
ADDITIVE target y = g1(s1) + g2(s2) + 0.1 noise (g_i random 1-D sums of sines). 60 training tasks are blobs (std 0.15)
centred on the diagonal band s2 = s1 + U[-0.25, 0.25], s1 in [-1.5, 1.5]: every value of s1 and of s2 is seen, but only
in diagonal combinations. Test sets: 'diag' = fresh blobs on the band (in-distribution); 'offdiag' = blobs with
|s1 - s2| >= 1 (novel combinations of seen marginal values; the generalisation the directive asks for).
This is the most favourable possible case for an additive-view learner: the target is exactly additive.

Methods (all exact joint ridge on their ledger unless stated; X1 code):
  AEN_joint2D_oracle  one tile family (3 levels x 4 tilings) on the TRUE 2-D view U (X1 Exp2 'oracle view')
  AEN_joint2D_hat     same view, hat basis
  AEN_add1D_oracle    two hat families on the TRUE 1-D views u1, u2 (an additive ledger; oracle)
  AEN1_agop2D         what AEN-1 builds: ONE family on the top-2 AGOP directions of a residual MLP (aen_growth code)
  AEN1_agop_add1D     the same AGOP directions, but admitted as two separate 1-D families (a possible fix)
  AEN0_ident4D        one hat family on the raw 4-D input (X1 Exp1 style)
  RFridge             D = 1478, lengthscale chosen on dev seed 100 from {0.5, 1, 2} by 'diag' validation only
  MLP_replayAll       X1's MLP + reservoir replay holding all data (lr 1e-3, 30 epochs, untuned)
  kNN20_log           uniform 20-NN over the raw log
Metric: MSE against the noiseless target / Var(target on the union of test sets).

Run: taskset -c 50 env OMP_NUM_THREADS=1 ... /workspace/venvs/clr/bin/python reviews/R2/checks/R2-GEN_on_X1_novelcombo.py
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "X1", "proto"))
import torch  # noqa: E402

torch.set_num_threads(1)
from aen import AEN, TilingFamily  # noqa: E402
from aen_growth import agop_directions  # noqa: E402
from baselines import MLPLearner, RFExact  # noqa: E402
from streams import _sum_of_sines  # noqa: E402

OUT_JSON = os.path.join(HERE, "R2-GEN_on_X1_novelcombo.json")


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def make(seed, n_tasks=60, n_train=200, n_test=200, d=4, blob=0.15, perp=0.3, noise=0.1):
    rng = np.random.default_rng(seed)
    Qf, _ = np.linalg.qr(rng.normal(size=(d, d)))
    U, Qp = Qf[:, :2], Qf[:, 2:]
    g1 = _sum_of_sines(rng, 1, 8, 2.0)
    g2 = _sum_of_sines(rng, 1, 8, 2.0)

    def target(S):
        return g1(S[:, :1]) + g2(S[:, 1:2])

    def draw(c, n):
        S = c + blob * rng.normal(size=(n, 2))
        X = S @ U.T + perp * rng.normal(size=(n, d - 2)) @ Qp.T
        return X, S

    def diag_centre():
        a = rng.uniform(-1.5, 1.5)
        return np.array([a, a + rng.uniform(-0.25, 0.25)])

    def off_centre():
        while True:
            a, b = rng.uniform(-1.5, 1.5, 2)
            if abs(a - b) >= 1.0:
                return np.array([a, b])

    tasks = []
    for _ in range(n_tasks):
        X, S = draw(diag_centre(), n_train)
        tasks.append(dict(Xtr=X, ytr=target(S) + noise * rng.normal(size=n_train)))
    tests = {}
    for name, cf in (("diag", diag_centre), ("offdiag", off_centre)):
        Xs, Ss = zip(*[draw(cf(), n_test) for _ in range(20)])
        tests[name] = (np.concatenate(Xs), target(np.concatenate(Ss)), np.concatenate(Ss))
    Str = np.concatenate([t["Xtr"] for t in tasks]) @ U
    cov = {}
    for k, (_, _, S) in tests.items():
        inr = [(S[:, j] >= Str[:, j].min()) & (S[:, j] <= Str[:, j].max()) for j in range(2)]
        cov[k] = float(np.mean(inr[0] & inr[1]))
    return dict(tasks=tasks, tests=tests, U=U, d=d, marginal_coverage=cov)


class KNNLog:
    def __init__(self, k):
        self.k, self.X, self.y = k, [], []

    def train_task(self, X, y):
        self.X.append(X); self.y.append(y)

    def predict(self, Q):
        X = np.concatenate(self.X); y = np.concatenate(self.y)
        D = ((Q[:, None, :] - X[None]) ** 2).sum(-1)
        idx = np.argpartition(D, self.k, axis=1)[:, :self.k]
        return y[idx].mean(1)


def fam(fid, P, X0, kind, seed, widths=(1.0, 0.5, 0.25)):
    P = np.asarray(P, float).reshape(X0.shape[1], -1)
    s = (X0 @ P).std(0) + 1e-12
    return TilingFamily(fid, P, np.zeros(X0.shape[1]), s, list(widths), 4 if kind == "tile" else 1, seed, kind=kind)


def learners(S, seed, rf_ls):
    d, U = S["d"], S["U"]
    X0 = S["tasks"][0]["Xtr"]
    Xall = np.concatenate([t["Xtr"] for t in S["tasks"]]); yall = np.concatenate([t["ytr"] for t in S["tasks"]])
    # AEN-1's discovery step, exactly as aen_growth.AEN1.consolidate (residual of the bias-only predictor, k = 2)
    V, ev = agop_directions(Xall, yall - yall.mean(), 2, seed=seed * 1000 + 3)
    cosU = float(np.linalg.svd(U.T @ V, compute_uv=False).min())
    out = {
        "AEN_joint2D_oracle": lambda: AEN([fam("o2", U, X0, "tile", 5)], lam=1.0),
        "AEN_joint2D_hat": lambda: AEN([fam("o2h", U, X0, "hat", 5)], lam=1.0),
        "AEN_add1D_oracle": lambda: AEN([fam("u1", U[:, 0], X0, "hat", 6), fam("u2", U[:, 1], X0, "hat", 7)], lam=1.0),
        "AEN1_agop2D": lambda: AEN([fam("a2", V, Xall, "tile", 8)], lam=1.0),
        "AEN1_agop_add1D": lambda: AEN([fam("a1", V[:, 0], Xall, "hat", 9), fam("a2", V[:, 1], Xall, "hat", 10)],
                                       lam=1.0),
        "AEN0_ident4D": lambda: AEN([fam("id", np.eye(d), X0, "hat", 11)], lam=1.0),
        "RFridge": lambda: RFExact(d, 1478, rf_ls, 1e-2, seed=seed),
        "MLP_replayAll": lambda: MLPLearner(d, seed=seed, lr=1e-3, replay_size=len(yall)),
        "kNN20_log": lambda: KNNLog(20),
    }
    return out, {"agop_view_min_principal_cos_to_U": cosU, "agop_top_eigs": ev[:4].tolist()}


def evaluate(L, S):
    for t in S["tasks"]:
        L.train_task(t["Xtr"], t["ytr"])
    allf = np.concatenate([v[1] for v in S["tests"].values()])
    var = float(np.var(allf))
    return {k: float(np.mean((L.predict(X) - f) ** 2) / var) for k, (X, f, _) in S["tests"].items()}


def main():
    out = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {"seeds": {}}
    if "rf_ls" not in out:      # dev seed 100: choose RF lengthscale on in-distribution ('diag') error only
        Sd = make(100)
        sel = {}
        for ls in (0.5, 1.0, 2.0):
            sel[ls] = evaluate(RFExact(Sd["d"], 1478, ls, 1e-2, seed=100), Sd)["diag"]
        out["rf_dev_diag_nmse"] = {str(k): v for k, v in sel.items()}
        out["rf_ls"] = float(min(sel, key=sel.get))
        atomic_json(out, OUT_JSON)
        print("dev RF ls selection (diag nMSE):", sel, "->", out["rf_ls"], flush=True)
    for seed in (0, 1, 2):
        if str(seed) in out["seeds"]:
            continue
        S = make(seed)
        L, info = learners(S, seed, out["rf_ls"])
        rec = {"marginal_coverage": S["marginal_coverage"], **info, "methods": {}}
        for name, mk in L.items():
            t0 = time.time()
            r = evaluate(mk(), S)
            r["sec"] = time.time() - t0
            rec["methods"][name] = r
            print(seed, name, {k: round(v, 4) for k, v in r.items()}, flush=True)
        out["seeds"][str(seed)] = rec
        atomic_json(out, OUT_JSON)
    names = list(out["seeds"]["0"]["methods"].keys())
    agg = {n: {k: [float(np.mean([out["seeds"][s]["methods"][n][k] for s in out["seeds"]])),
                   float(np.std([out["seeds"][s]["methods"][n][k] for s in out["seeds"]], ddof=1)),
                   [out["seeds"][s]["methods"][n][k] for s in out["seeds"]]]
               for k in ("diag", "offdiag")} for n in names}
    out["aggregate_nmse_mean_sd_values"] = agg
    out["complete"] = True
    atomic_json(out, OUT_JSON)
    print("\nmarginal coverage of test points (both s1 and s2 inside the trained range):",
          {s: out["seeds"][s]["marginal_coverage"] for s in out["seeds"]})
    print("AGOP view min principal cosine to true U:",
          {s: round(out["seeds"][s]["agop_view_min_principal_cos_to_U"], 4) for s in out["seeds"]})
    print(f"\n{'method':20s} {'diag (in-dist)':>22s} {'offdiag (novel combos)':>26s}")
    for n in names:
        print(f"{n:20s} {agg[n]['diag'][0]:12.4f} ({agg[n]['diag'][1]:.4f}) {agg[n]['offdiag'][0]:16.4f} "
              f"({agg[n]['offdiag'][1]:.4f})")


if __name__ == "__main__":
    main()
