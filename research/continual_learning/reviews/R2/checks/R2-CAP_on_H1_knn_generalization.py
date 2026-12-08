"""R2-CAP check on H1 E4/E5: a k-nearest-neighbour memory at the SAME persistent bytes as H1's dual/kernel learners.

H1's exact dual / kernel learners persist exactly the raw training data (E4 'persistent bytes' 921,600 on comp,
3,168,000 on cigauss, 745,328 on digits) -- the same bytes a kNN memory needs.  DIRECTIVE Part 5 §19 asks for
nearest-neighbour comparisons; H1 ran MLP + replay but no kNN.  This script runs a plain kNN memory (store every
sample; regression = mean of the k nearest targets, classification = majority vote; Euclidean) through H1's own
evaluation loop (proto/common.py continual_eval, read-only import) on H1's three streams, k and weighting tuned on
stream seed 99 exactly as H1 tuned its learners (objective = final trained score + held-out score), evaluated on
seeds 0, 1, 2, and prints H1's recorded numbers for rbf-Dinf, rff-D4096, routed-B16-b256, mlp-replay-full next to it.
Run: taskset -c 49, 1 thread, ~2-4 CPU-min.
"""
import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
H1P = os.path.join(ROOT, "proposals/H1/proto")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, H1P)
import numpy as np  # noqa: E402
import common  # noqa: E402,F401  (H1 helper: path setup + continual_eval; no files written)
from common import continual_eval  # noqa: E402
from clr.core import BaseLearner  # noqa: E402
from exp_generalize import make_stream  # noqa: E402

H1RES = os.path.join(ROOT, "proposals/H1/results")


class KNNMemory(BaseLearner):
    def __init__(self, in_dim, out_dim, k, weighted, classification):
        super().__init__()
        self.k, self.weighted, self.cls, self.out_dim = k, weighted, classification, out_dim
        self.X = np.zeros((0, in_dim)); self.Y = np.zeros((0,)) if classification else np.zeros((0, out_dim))
        self.name = f"knn[k={k},{'w' if weighted else 'u'}]"

    def observe(self, x, y, task_id=None):
        self.X = np.concatenate([self.X, np.asarray(x, np.float64)])
        y = np.asarray(y)
        self.Y = np.concatenate([self.Y, y if self.cls else y.reshape(len(y), -1)])

    def predict(self, x, task_id=None):
        x = np.asarray(x, np.float64)
        k = min(self.k, len(self.X))
        sq = (self.X ** 2).sum(1)
        out = []
        for s in range(0, len(x), 1024):
            d2 = np.maximum(sq[None, :] - 2 * x[s:s + 1024] @ self.X.T + (x[s:s + 1024] ** 2).sum(1)[:, None], 0)
            idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
            w = 1.0 / (np.sqrt(np.take_along_axis(d2, idx, 1)) + 1e-9) if self.weighted else np.ones(idx.shape)
            if self.cls:
                votes = np.zeros((len(idx), self.out_dim))
                lab = self.Y[idx].astype(int)
                for j in range(k):
                    votes[np.arange(len(idx)), lab[:, j]] += w[:, j]
                out.append(votes)
            else:
                out.append((w[:, :, None] * self.Y[idx]).sum(1) / w.sum(1, keepdims=True))
        return np.concatenate(out)

    def resources(self):
        return {"persistent_bytes": int(self.X.nbytes + 8 * len(self.Y) * (1 if self.cls else self.out_dim)),
                "stored_samples": len(self.X), "n_params_total": 0}


def h1_ref(stream):
    ref = {}
    for grp in ("hybrid", "kernel", "routed", "mlp"):
        p = os.path.join(H1RES, f"E4_{stream}_{grp}.json")
        if not os.path.exists(p):
            continue
        for r in json.load(open(p)):
            if r["config"] in ("rbf-Dinf", "rff-D4096", "routed-B16-b256", "mlp-replay-full"):
                ref.setdefault(r["config"], []).append((r["acc_final"], r["heldout_final"], r["forgetting_max"],
                                                        r["resources"].get("persistent_bytes")))
    return ref


def main():
    t0 = time.time()
    out = {"check": "R2-CAP_on_H1_knn_generalization", "streams": {}}
    lines = []
    for stream in ("comp", "cigauss", "digits"):
        st, held, cls = make_stream(stream, 99)
        grid = []
        for k in (1, 2, 4, 8, 16, 32):
            for wtd in (False, True):
                L = KNNMemory(st.in_dim, st.out_dim, k, wtd, cls)
                r = continual_eval(L, st.tasks, held, eval_every=len(st.tasks), diag=False)
                obj = r["acc_final"] + (r["heldout_final"] if held else 0.0)
                grid.append({"k": k, "weighted": wtd, "acc": r["acc_final"], "held": r["heldout_final"], "obj": obj})
        best = max(grid, key=lambda g: g["obj"])
        evals = []
        for seed in (0, 1, 2):
            st, held, cls = make_stream(stream, seed)
            L = KNNMemory(st.in_dim, st.out_dim, best["k"], best["weighted"], cls)
            r = continual_eval(L, st.tasks, held, eval_every=max(1, len(st.tasks) // 10), diag=True)
            evals.append({"seed": seed, "acc_final": r["acc_final"], "acc_final_min": r["acc_final_min"],
                          "heldout_final": r["heldout_final"], "forgetting_max": r["forgetting_max"],
                          "learning_acc": r["learning_acc"], "persistent_bytes": r["resources"]["persistent_bytes"]})
        ref = h1_ref(stream)
        out["streams"][stream] = {"tuning_grid": grid, "best": best, "knn": evals, "h1_reference": ref}
        f = lambda key: np.mean([e[key] for e in evals])  # noqa: E731
        lines.append(f"[{stream}] kNN (k={best['k']}, {'inv-dist' if best['weighted'] else 'uniform'}, tuned seed 99): "
                     f"final {f('acc_final'):.3f} min {f('acc_final_min'):.3f} held-out {f('heldout_final'):.3f} "
                     f"forg_max {f('forgetting_max'):.3f} bytes {int(f('persistent_bytes')):,}  (per seed final "
                     f"{[round(e['acc_final'], 3) for e in evals]}, held {[round(e['heldout_final'], 3) for e in evals]})")
        for name, vals in ref.items():
            a = np.array([v[:3] for v in vals], float)
            lines.append(f"    H1 {name:16s} final {a[:, 0].mean():.3f} held-out {np.nanmean(a[:, 1]) if held else float('nan'):.3f} "
                         f"forg_max {a[:, 2].mean():.3f} bytes {vals[0][3]:,}")
        print("\n".join(lines[-1 - len(ref):]), flush=True)
    out["wall_s"] = time.time() - t0
    base = os.path.join(HERE, "R2-CAP_on_H1_knn_generalization")
    with open(base + ".json.tmp", "w") as fo:
        json.dump(out, fo, indent=1, default=float)
    os.replace(base + ".json.tmp", base + ".json")
    with open(base + ".out", "w") as fo:
        fo.write("\n".join(lines) + f"\n(total {out['wall_s']:.0f}s)\n")


if __name__ == "__main__":
    main()
