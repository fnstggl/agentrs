"""R2-GEN check X1-a: does AEN's exact, local, lazily materialised ledger generalise beyond the visited blobs?

X1 Exp1 evaluates every task on FRESH samples from the SAME Gaussian blob it was trained on (std 0.08 in [0,1]^4),
and 60 of its 100 tasks revisit one of 40 regions. That is the most favourable test for a local basis. Here the same
target f and the same 40 region centres as X1 `stream_lowdim(seed)` are regenerated (identical RNG call order,
asserted below), 10 regions are held out from training, the other 30 regions are streamed for 100 task shifts
(30 first visits + 70 revisits, X1 protocol), and the FINAL predictor is scored on four input sets:
  inblob : fresh samples from the trained blobs (what X1 reports)
  tail   : trained blobs, Mahalanobis radius in [3, 4] (beyond ~99% of chi_4 mass; boundary region)
  unseen : fresh samples from the 10 held-out blobs (never trained; unseen input region)
  global : uniform on [0.15, 0.85]^4 (the hull of the region centres)
Methods use X1's own code and its final hyper-parameters (proto/README.md): AEN-0 hat (widths .5,.25,.125, L=1,
lam 0.1), AEN-0 tile (4 levels, L=4, lam 1), RF ridge (D=1478, ls 0.2, lam 1e-3), MLP + replay(all) (lr 1e-3,
30 epochs, untuned as in X1), plus kNN over the raw log (k = 5 and 20, not tuned; the competitor X1 itself named in
PROPOSAL §5 but did not run). Error = MSE against the noiseless target / Var(f on the global set).
Also reported: the fraction of a test point's hat/tile features that are materialised (a point whose features are
unmaterialised is predicted from coarser levels / bias only).

Run: taskset -c 50 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_THREADS=1 \
     /workspace/venvs/clr/bin/python reviews/R2/checks/R2-GEN_on_X1_regions.py [seeds...]
Output: R2-GEN_on_X1_regions.json / .out next to this file (atomic writes, per-seed resumable).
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
X1 = os.path.join(ROOT, "proposals", "X1", "proto")
sys.path.insert(0, X1)
import torch  # noqa: E402

torch.set_num_threads(1)
from aen import AEN, TilingFamily  # noqa: E402
from baselines import MLPLearner, RFExact  # noqa: E402
from streams import _sum_of_sines, stream_lowdim  # noqa: E402

OUT_JSON = os.path.join(HERE, "R2-GEN_on_X1_regions.json")


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def make(seed, n_hold=10, n_tasks=100, n_regions=40, d=4, n_train=200, n_test=200, blob_std=0.08, noise=0.1,
         freq=2 * np.pi):
    rng = np.random.default_rng(seed)
    f = _sum_of_sines(rng, d, 12, freq)
    centres = rng.uniform(0.15, 0.85, size=(n_regions, d))
    # sanity: same target as X1's stream_lowdim(seed)
    ref = stream_lowdim(seed)
    probe = np.random.default_rng(1).uniform(0, 1, (50, d))
    assert np.array_equal(ref["f"](probe), f(probe)), "target differs from X1 stream_lowdim"
    r2 = np.random.default_rng(seed + 7777)
    held = sorted(r2.choice(n_regions, n_hold, replace=False).tolist())
    train_regions = [r for r in range(n_regions) if r not in held]
    order = list(r2.permutation(train_regions)) + list(r2.choice(train_regions, n_tasks - len(train_regions)))

    def blob(r, n):
        return np.clip(centres[r] + blob_std * r2.normal(size=(n, d)), 0.0, 1.0)

    def tail(r, n):
        u = r2.normal(size=(n, d))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        rad = r2.uniform(3.0, 4.0, size=(n, 1))
        return np.clip(centres[r] + blob_std * rad * u, 0.0, 1.0)

    tasks = []
    for r in order:
        X = blob(r, n_train)
        tasks.append(dict(region=int(r), Xtr=X, ytr=f(X) + noise * r2.normal(size=n_train)))
    tests = {
        "inblob": np.concatenate([blob(r, n_test) for r in train_regions]),
        "tail": np.concatenate([tail(r, n_test) for r in train_regions]),
        "unseen": np.concatenate([blob(r, n_test) for r in held]),
        "global": r2.uniform(0.15, 0.85, size=(4000, d)),
    }
    trc = centres[train_regions]
    dist = {k: np.sqrt(((v[:, None, :] - trc[None]) ** 2).sum(-1)).min(1) for k, v in tests.items()}
    return dict(f=f, tasks=tasks, tests=tests, dist=dist, held=held, d=d)


class KNNLog:
    """Distance-weighted? No: plain uniform-weight kNN regression over the raw experience log (stores all samples)."""

    def __init__(self, k):
        self.k, self.X, self.y = k, [], []

    def train_task(self, X, y):
        self.X.append(X); self.y.append(y)

    def predict(self, Q):
        X = np.concatenate(self.X); y = np.concatenate(self.y)
        out = np.empty(len(Q))
        for s in range(0, len(Q), 500):
            q = Q[s:s + 500]
            D = ((q[:, None, :] - X[None]) ** 2).sum(-1)
            idx = np.argpartition(D, self.k, axis=1)[:, :self.k]
            out[s:s + 500] = y[idx].mean(1)
        return out

    def memory(self):
        return {"log_floats": int(sum(x.size + len(t) for x, t in zip(self.X, self.y)))}


def active_fraction(model, Q):
    Phi = model.features(Q, grow=False)
    full = 1 + sum(f.n_active() for f in model.families)
    return (np.diff(Phi.tocsr().indptr) / full)


def run_seed(seed):
    S = make(seed)
    d = S["d"]
    fvals = {k: S["f"](v) for k, v in S["tests"].items()}
    var = float(np.var(fvals["global"]))
    learners = {
        "AEN0_hat": lambda: AEN([TilingFamily("base", np.eye(d), np.zeros(d), np.ones(d), [0.5, 0.25, 0.125], 1,
                                              seed=seed * 101 + 1, kind="hat")], lam=0.1),
        "AEN0_tile4L": lambda: AEN([TilingFamily("base", np.eye(d), np.zeros(d), np.ones(d),
                                                 [0.5, 0.25, 0.125, 0.0625], 4, seed=seed * 101 + 1)], lam=1.0),
        "RFridge_D1478": lambda: RFExact(d, 1478, 0.2, 1e-3, seed=seed),
        "MLP_replayAll": lambda: MLPLearner(d, seed=seed, lr=1e-3, replay_size=20000),
        "kNN5_log": lambda: KNNLog(5),
        "kNN20_log": lambda: KNNLog(20),
    }
    res = {"held_regions": S["held"], "var_f_global": var,
           "median_dist_to_nearest_train_centre": {k: float(np.median(v)) for k, v in S["dist"].items()},
           "methods": {}}
    for name, mk in learners.items():
        t0 = time.time()
        L = mk()
        for t in S["tasks"]:
            L.train_task(t["Xtr"], t["ytr"])
        m = {}
        for k, Q in S["tests"].items():
            p = L.predict(Q)
            m[k] = float(np.mean((p - fvals[k]) ** 2) / var)
        if isinstance(L, AEN):
            for k, Q in S["tests"].items():
                m["active_frac_" + k] = float(np.mean(active_fraction(L, Q)))
            m["n_features"] = int(L.n_feat)
            m["memory"] = L.memory()
        elif hasattr(L, "memory"):
            m["memory"] = L.memory()
        m["sec"] = time.time() - t0
        res["methods"][name] = m
        print(seed, name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k != "memory"},
              flush=True)
    return res


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    out = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {"seeds": {}}
    for s in seeds:
        if str(s) in out["seeds"]:
            print("skip seed", s, "(done)")
            continue
        out["seeds"][str(s)] = run_seed(s)
        atomic_json(out, OUT_JSON)
    # aggregate
    names = list(next(iter(out["seeds"].values()))["methods"].keys())
    agg = {}
    for n in names:
        agg[n] = {}
        for k in ("inblob", "tail", "unseen", "global"):
            v = np.array([out["seeds"][s]["methods"][n][k] for s in out["seeds"]])
            agg[n][k] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, v.tolist()]
    out["aggregate_nmse_mean_sd_values"] = agg
    out["complete"] = sorted(out["seeds"].keys()) == ["0", "1", "2"]
    atomic_json(out, OUT_JSON)
    print("\nnMSE vs noiseless target / Var(f on global), mean (sd) over seeds", sorted(out["seeds"].keys()))
    print(f"{'method':16s} " + " ".join(f"{k:>18s}" for k in ("inblob", "tail", "unseen", "global")))
    for n in names:
        print(f"{n:16s} " + " ".join(f"{agg[n][k][0]:10.4f} ({agg[n][k][1]:.4f})" for k in
                                     ("inblob", "tail", "unseen", "global")))


if __name__ == "__main__":
    main()
