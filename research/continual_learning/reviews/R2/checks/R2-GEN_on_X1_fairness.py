"""R2-GEN check X1-d: baseline fairness on X1 Exp1 (d = 4, 100 task shifts with recurrence).

X1's tuning budgets on dev seed 100 (proto/results/dev_tune_*): AEN-0 hat 4 configs, AEN-0 tile 6, RF ridge 9,
TileSGD 4, RF-SGD 2 -- and the MLP baselines ZERO (one fixed config: Adam lr 1e-3, 30 epochs, width 256, 1:1 replay).
The competitor X1 itself names as 'natural given F4' (kNN / kernel regression over the raw log, PROPOSAL §5) was never
run. AEN's claimed advantage is uniform retention (lowest worst-task error and max forgetting, PROPOSAL §6.1).
This check gives (i) MLP + reservoir replay (1k buffer, X1's own MLPLearner) and (ii) kNN over the raw log an equal
6-config budget on dev seed 100 (selection by final mean MSE, the criterion X1's dev logs show), then runs the
selected configs on seeds 0-2 with X1's own evaluation (common.run_stream / metrics: R[t, i] after EVERY task,
MSE against the noiseless target). Compare to X1's published rows (PROPOSAL §6.1 table):
  AEN-0 hat: final nMSE 0.0116 +- 0.006, worst-task MSE 0.026 +- 0.019, mean forgetting 0.00009, max 0.0007,
  0.55 M evidence floats (+ the log is NOT needed);  MLP+replay 1k (untuned): 0.0126, 0.052, 0.0040, 0.021.
kNN predictions are evaluated on all 100 tasks after the 50th and 100th task only (cost); its forgetting is therefore sampled on a
coarser grid (it can only be UNDER-estimated; reported as such).
Run: taskset -c 50 env OMP_NUM_THREADS=1 ... /workspace/venvs/clr/bin/python reviews/R2/checks/R2-GEN_on_X1_fairness.py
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
from baselines import MLPLearner  # noqa: E402
from common import metrics, run_stream  # noqa: E402
from streams import stream_lowdim  # noqa: E402

OUT_JSON = os.path.join(HERE, "R2-GEN_on_X1_fairness.json")
MLP_GRID = [dict(lr=1e-3, epochs=30, h=256),      # X1's fixed config
            dict(lr=3e-3, epochs=30, h=256),
            dict(lr=3e-4, epochs=30, h=256),
            dict(lr=1e-3, epochs=60, h=256),
            dict(lr=1e-3, epochs=15, h=256),
            dict(lr=1e-3, epochs=30, h=512)]
KNN_GRID = [1, 3, 5, 10, 20, 50]


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


class KNNLog:
    def __init__(self, k):
        self.k, self.X, self.y = k, [], []

    def train_task(self, X, y):
        self.X.append(X); self.y.append(y)

    def predict(self, Q):
        X = np.concatenate(self.X); y = np.concatenate(self.y)
        k = min(self.k, len(y))
        out = np.empty(len(Q))
        for s in range(0, len(Q), 400):
            q = Q[s:s + 400]
            D = ((q[:, None, :] - X[None]) ** 2).sum(-1)
            idx = np.argpartition(D, k - 1, axis=1)[:, :k] if k < len(y) else np.tile(np.arange(len(y)), (len(q), 1))
            out[s:s + 400] = y[idx].mean(1)
        return out

    def memory(self):
        return {"log_floats": int(sum(x.size + len(t) for x, t in zip(self.X, self.y)))}


def run(L, seed, eval_every):
    S = stream_lowdim(seed)
    tasks = S["tasks"]
    yvar = float(np.var(np.concatenate([t["ytr"] for t in tasks])))
    t0 = time.time()
    R, _ = run_stream(L, tasks, eval_every=eval_every)
    m = metrics(R, yvar)
    m["sec"] = time.time() - t0
    m["memory"] = L.memory() if hasattr(L, "memory") else None
    return m


def main():
    out = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {"dev": {}, "seeds": {}}
    for i, g in enumerate(MLP_GRID):
        k = f"mlp{i}"
        if k not in out["dev"]:
            out["dev"][k] = {"cfg": g, **run(MLPLearner(4, seed=100, replay_size=1000, **g), 100, 1)}
            atomic_json(out, OUT_JSON)
            print("dev", k, g, {kk: round(v, 5) for kk, v in out["dev"][k].items() if isinstance(v, float)}, flush=True)
    for kk in KNN_GRID:
        k = f"knn{kk}"
        if k not in out["dev"]:
            out["dev"][k] = {"cfg": {"k": kk}, **run(KNNLog(kk), 100, 50)}
            atomic_json(out, OUT_JSON)
            print("dev", k, {a: round(v, 5) for a, v in out["dev"][k].items() if isinstance(v, float)}, flush=True)
    best_mlp = min([k for k in out["dev"] if k.startswith("mlp")], key=lambda k: out["dev"][k]["final_mse_mean"])
    best_knn = min([k for k in out["dev"] if k.startswith("knn")], key=lambda k: out["dev"][k]["final_mse_mean"])
    out["selected"] = {"mlp": best_mlp, "mlp_cfg": out["dev"][best_mlp]["cfg"], "knn": best_knn,
                       "knn_cfg": out["dev"][best_knn]["cfg"]}
    atomic_json(out, OUT_JSON)
    print("selected", out["selected"], flush=True)
    for seed in (0, 1, 2):
        for name, mk, ev in (("MLP_replay1k_tuned", lambda: MLPLearner(4, seed=seed, replay_size=1000,
                                                                       **out["selected"]["mlp_cfg"]), 1),
                             ("kNN_log_tuned", lambda: KNNLog(out["selected"]["knn_cfg"]["k"]), 50)):
            key = f"{name}/s{seed}"
            if key in out["seeds"]:
                continue
            if name.startswith("MLP") and out["selected"]["mlp"] == "mlp0":
                out["seeds"][key] = {"note": "selected config == X1's untuned config; X1's published rows apply"}
                atomic_json(out, OUT_JSON)
                continue
            out["seeds"][key] = run(mk(), seed, ev)
            atomic_json(out, OUT_JSON)
            print(key, {a: round(v, 5) for a, v in out["seeds"][key].items() if isinstance(v, float)}, flush=True)
    agg = {}
    for name in ("MLP_replay1k_tuned", "kNN_log_tuned"):
        rows = [out["seeds"][f"{name}/s{s}"] for s in (0, 1, 2) if "final_nmse_mean" in out["seeds"].get(f"{name}/s{s}", {})]
        if rows:
            agg[name] = {m: [float(np.mean([r[m] for r in rows])), float(np.std([r[m] for r in rows], ddof=1)),
                             [r[m] for r in rows]]
                         for m in ("final_nmse_mean", "final_mse_worst", "forgetting_mean", "forgetting_max")}
    out["aggregate_mean_sd_values"] = agg
    out["complete"] = True
    atomic_json(out, OUT_JSON)
    print("\nX1 Exp1 (seeds 0-2), mean (sd)    final nMSE | worst-task MSE | mean forgetting | max forgetting")
    print("AEN-0 hat (X1 published)          0.0116 (0.006) | 0.026 (0.019) | 0.00009 (0.00008) | 0.0007 (0.0005)")
    print("MLP+replay1k untuned (X1 publ.)   0.0126 (0.0032) | 0.052 (0.030) | 0.0040 (0.0011) | 0.021 (0.008)")
    for n, a in agg.items():
        print(f"{n:32s}  " + " | ".join(f"{a[m][0]:.5f} ({a[m][1]:.5f})" for m in
                                        ("final_nmse_mean", "final_mse_worst", "forgetting_mean", "forgetting_max")))


if __name__ == "__main__":
    main()
