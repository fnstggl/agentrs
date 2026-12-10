"""The coordinator's required control (critic K-RD, F-K-3): random features declared at t = 0 with an EXACT
cumulative ridge head (archive-free, joint-equivalent), plus its kNN / NCM / SLDA variants over the same stores.

Two random dictionaries on the same split_cifar100(seed, 10) stream (tasks 0-7 trained, 8-9 held out):
  rf2048 : 8 random conv families (RD's rdlib.Family(16, 2), seeds seed*1000+j, exactly as the critic's feat_rand.py),
           2,048-d; each family's scale is fixed on TASK 0 data (so the dictionary is fully declared at t = 0)
  rf256  : a random-init copy of Team E's own CNN (cls_lab.Net), 256-d penultimate = equal width to our learners
Head: RD's ridge statistics (S, B, n) with bias, lambda = n / 1000 (the critic's rule), prediction restricted to seen
classes; evaluated after every task (row) -> accuracy matrix -> scorecard. Also: SLDA (all-data, shrinkage 0.1),
cosine NCM over all-data class means, and kNN(5) / NCM over the item-identical reservoir stores of cls_lab
(M = 180 / 720 / 3600 / 36000), and the novel-class few-shot NCM probe in each space.
Output: res/exact/cifar_randfeat_s<seed>.json (not picked up by aggregate.load).

    PYTHONPATH=. taskset -c 52 python dni/teams/E/randfeat_baseline.py 0
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "RD"))
import cls_lab as L  # noqa: E402
from rdlib import Family, Stats, solve, predict  # noqa: E402  (read-only use of Team RD's module)

torch.set_num_threads(1)


@torch.no_grad()
def feats(fn, X: torch.Tensor, bs: int = 500) -> np.ndarray:
    return np.concatenate([fn(X[i:i + bs]).numpy() for i in range(0, len(X), bs)]).astype(np.float32)


def build(seed, tasks):
    """Return {name: feature_fn} with dictionaries fully declared from task-0 data only."""
    fams = []
    for j in range(8):
        torch.manual_seed(seed * 1000 + j)
        f = Family(16, 2, n_prev=j, c_prev=16, lateral=False).eval()
        z = feats(lambda x: f(x)[0], tasks[0]["X"][:2000])
        f.scale.fill_(float(np.sqrt((z ** 2).mean())))
        fams.append(f)

    def rf2048(x):
        return torch.cat([f(x)[0] for f in fams], 1)
    torch.manual_seed(seed * 1000 + 999)                   # the same random net as cls_lab's "randfeat"
    net = L.Net("cifar", 100).eval()

    def rf256(x):
        return net(x, feats=True)[1]
    return {"rf2048": rf2048, "rf256": rf256}


class MnistFamily(torch.nn.Module):
    """rdlib.Family's architecture for 1-channel 28x28 inputs (3 random convs, 2x2 average pool, 4c*4 dims)."""

    def __init__(self, c=16, pool=2):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, c, 3, padding=1)
        self.conv2 = torch.nn.Conv2d(c, 2 * c, 3, padding=1)
        self.conv3 = torch.nn.Conv2d(2 * c, 4 * c, 3, padding=1)
        self.pool = pool
        self.register_buffer("scale", torch.ones(()))

    def forward(self, x):
        F_ = torch.nn.functional
        h = F_.max_pool2d(F_.relu(self.conv1(x)), 2)
        h = F_.max_pool2d(F_.relu(self.conv2(h)), 2)
        h = F_.relu(self.conv3(h))
        return F_.adaptive_avg_pool2d(h, self.pool).flatten(1) / self.scale


def main_mnist(seed: int):
    """Domain-incremental MNIST rotations: random 2,048-d conv features (8 families, declared on task-0 data) and the
    random-init cls_lab MNIST net (128-d) with exact ridge heads (10 classes), plus the 36-angle grid (unseen
    rotations) and kNN / NCM over the item-identical stores."""
    t0 = time.process_time()
    tasks, n_train, n_out = L.load_stream("mnist", seed)
    fams = []
    for j in range(8):
        torch.manual_seed(seed * 1000 + j)
        f = MnistFamily().eval()
        with torch.no_grad():
            z = f(tasks[0]["X"][:1000])
        f.scale.fill_(float(z.pow(2).mean().sqrt()))
        fams.append(f)
    torch.manual_seed(seed * 1000 + 999)
    net = L.Net("mnist", 10).eval()
    spaces = {"rf2048": lambda x: torch.cat([f(x) for f in fams], 1), "rf128": lambda x: net(x, feats=True)[1]}
    from dni.lab.data import load
    d = load("mnist")
    sel = np.random.default_rng([seed, 31]).permutation(len(d["y_val"]))[:500]
    xv, yv = d["x_val"][sel], d["y_val"][sel]
    trained = np.array([T["transform"][1] for T in tasks[:n_train]])
    out = {"seed": seed, "kind": "mnist", "lambda_rule": "n/1000"}
    for name, fn in spaces.items():
        Ztr = [feats(fn, T["X"]) for T in tasks]
        Zva = [feats(fn, T["Xv"]) for T in tasks]
        st = Stats(Ztr[0].shape[1], n_cls=10)
        A = np.zeros((n_train, n_train))
        for t in range(n_train):
            st.add(Ztr[t], tasks[t]["y_train"])
            W = solve(st, 1.0 * st.n / 1000.0, list(range(10)))
            for k in range(n_train):
                A[t, k] = float((predict(W, Zva[k], list(range(10))) == tasks[k]["y_val"]).mean())
        grid = []
        for a in range(0, 360, 10):
            Z = feats(fn, L.to_tensor(L._rotate(xv, float(a)), "mnist"))
            dist = float(np.min(np.abs((trained - a + 180) % 360 - 180)))
            grid.append({"angle": a, "dist": dist, "acc": float((predict(W, Z, list(range(10))) == yv).mean())})
        far = [g["acc"] for g in grid if g["dist"] >= 15]
        unseen = [g["acc"] for g in grid if g["dist"] >= 5]
        r = {"A": A.tolist(), "ridge_final_avg": float(A[-1].mean()), "dim": int(Ztr[0].shape[1]),
             "grid": grid, "unseen_angle": float(np.mean(unseen)), "far_angle": float(np.mean(far)),
             "head_state_MB_fp32": (Ztr[0].shape[1] + 1) ** 2 * 4 / 1e6, "store": {}}
        for M, ins1 in ((100, 0), (400, 0), (2000, 0), (20000, 1)):
            cfg = dict(L.DEFAULTS)
            cfg["ins1"] = ins1
            store, seen = L.final_store("mnist", tasks, n_train, n_out, M, seed, cfg)
            Fs = torch.from_numpy(feats(fn, store.x[:store.size()]))
            ys = store.y[:store.size()]
            knn = [L.acc(L.knn_predict(Fs, ys, torch.from_numpy(Zva[k]), 5, 10), tasks[k]["Yv"]) for k in range(n_train)]
            r["store"][M] = {"knn5": float(np.mean(knn))}
        out[name] = r
        print(name, "ridge", round(r["ridge_final_avg"], 4), "unseen", round(r["unseen_angle"], 3), "far",
              round(r["far_angle"], 3), "store", r["store"], f"cpu {time.process_time() - t0:.0f}s", flush=True)
    out["cpu_s"] = time.process_time() - t0
    json.dump(out, open(os.path.join(HERE, "res", "exact", f"mnist_randfeat_s{seed}.json"), "w"))


def main(seed: int):
    t0 = time.process_time()
    tasks, n_train, n_out = L.load_stream("cifar", seed)
    out = {"seed": seed, "lambda_rule": "n/1000"}
    for name, fn in build(seed, tasks).items():
        Ztr = [feats(fn, T["X"]) for T in tasks]
        Zva = [feats(fn, T["Xv"]) for T in tasks]
        st = Stats(Ztr[0].shape[1])
        A = np.full((n_train, len(tasks)), np.nan)
        for t in range(n_train):
            st.add(Ztr[t], tasks[t]["y_train"])
            classes = sorted(sum((tt["classes"] for tt in tasks[:t + 1]), []))
            W = solve(st, 1.0 * st.n / 1000.0, classes)
            for k in range(len(tasks)):
                A[t, k] = float((predict(W, Zva[k], classes) == tasks[k]["y_val"]).mean()) if k <= t else 0.0
        r = {"A": A.tolist(), "ridge_final_avg": float(np.mean(A[-1, :n_train])), "dim": int(Ztr[0].shape[1]),
             "head_state_MB_fp32": (Ztr[0].shape[1] + 1) ** 2 * 4 / 1e6}
        # exact all-data statistics in this space
        ft = [{**T, "X": torch.from_numpy(Ztr[i]), "Xv": torch.from_numpy(Zva[i])} for i, T in enumerate(tasks)]
        r["exact"] = {k: float(np.mean(v)) for k, v in L.exact_stats(ft, n_train).items()}
        # retrieval over the item-identical reservoir stores, in this space
        r["store"] = {}
        for M, ins1 in ((180, 0), (720, 0), (3600, 0), (36000, 1)):
            cfg = dict(L.DEFAULTS)
            cfg["ins1"] = ins1
            store, seen = L.final_store("cifar", tasks, n_train, n_out, M, seed, cfg)
            Fs = torch.from_numpy(feats(fn, store.x[:store.size()]))
            ys = store.y[:store.size()]
            knn, ncm = [], []
            for k in range(n_train):
                Fq = torch.from_numpy(Zva[k])
                knn.append(L.acc(L.knn_predict(Fs, ys, Fq, 5, n_out, seen), tasks[k]["Yv"]))
                ncm.append(L.acc(L.ncm_predict(Fs, ys, Fq, n_out), tasks[k]["Yv"]))
            r["store"][M] = {"knn5": float(np.mean(knn)), "ncm": float(np.mean(ncm)),
                             "checksum": float(store.x[:store.size()].sum()) + float(ys.sum())}
        r["novel_probe"] = L.novel_probe(tasks, n_train, lambda X: torch.from_numpy(feats(fn, X)))
        out[name] = r
        print(name, "ridge", round(r["ridge_final_avg"], 4), "exact", {k: round(v, 3) for k, v in r["exact"].items()},
              "store", {M: {k: round(v, 3) for k, v in d.items() if k != "checksum"} for M, d in r["store"].items()},
              "novel", r["novel_probe"], f"cpu {time.process_time() - t0:.0f}s", flush=True)
    out["cpu_s"] = time.process_time() - t0
    os.makedirs(os.path.join(HERE, "res", "exact"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "res", "exact", f"cifar_randfeat_s{seed}.json"), "w"))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "mnist":
        main_mnist(int(sys.argv[1]))
    else:
        main(int(sys.argv[1]))
