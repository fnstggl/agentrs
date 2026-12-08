"""R2-CAP check on X2 Exp A (order-3 world, C-X2-5/6): baselines at LACE's OWN persistent budget.

X2's Exp A baselines have unequal budgets (LACE 149,520 integers; RF ridge 17.0 M; dictridge 25.0 M; mlp_joint
292 k incl. data; mlp_replay 103 k with a 1,000-sample reservoir; kNN 210 k = all data).  DIRECTIVE Part 5 §19 asks
for equally budgeted plain hash maps, nearest neighbours, random-feature ridge and MLP replay.  Here every baseline
gets ~149,520 stored numbers (one input/label integer or one float = one number):
  hashmap     plain dict: full input x -> per-output label counts (memoriser; unseen x -> per-output majority)
              (budget not binding: it stores <= #distinct x seen; reported)
  knn_eq      k = 7 Hamming kNN over a reservoir of 7,120 samples (7,120 x 21 = 149,520)
  rf_eq       exact ridge on D = 357 frozen random ReLU features (D^2 + D*30 + 34*D = 149,583 floats), lam 30
  mlp_rep_eq  X2's MLP (82,206 params) + reservoir of 3,205 samples (67,305 ints) = 149,511, 30 epochs/task
  lace        X2's LACE (order 3), rerun on the same data
Same data generation as proto/exp_a.py (seed s, rng seed+1000), seeds 0,1,2, T = 100 tasks; metrics: held-out
(unseen task combinations) accuracy at t = 5, 10, 100; final seen-task accuracy; forgetting over checkpoints.
Run: taskset -c 49, 1 thread, ~8 CPU-min.
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../proposals/X2/proto")))
from world import FactoredWorld  # noqa: E402
from lace import LACE  # noqa: E402
from baselines import MLP, RFRidge, KNN  # noqa: E402

CKPTS = [5, 10, 20, 50, 100]
BUDGET = 149_520


class HashMap:
    def __init__(self, d_out, K):
        self.d, self.d_out, self.K = {}, d_out, K
        self.glob = np.zeros((d_out, K), dtype=np.int64)

    def update(self, X, Y):
        for x, y in zip(map(tuple, X.tolist()), Y):
            c = self.d.get(x)
            if c is None:
                c = self.d[x] = np.zeros((self.d_out, self.K), dtype=np.int64)
            c[np.arange(self.d_out), y] += 1
        self.glob[np.arange(self.d_out)[None, :].repeat(len(Y), 0), Y] += 1

    def predict(self, X):
        out = np.empty((len(X), self.d_out), dtype=np.int64)
        g = self.glob.argmax(-1)
        for i, x in enumerate(map(tuple, X.tolist())):
            c = self.d.get(x)
            out[i] = g if c is None else c.argmax(-1)
        return out

    def state_size(self):
        return {"numbers": len(self.d) * (11 + self.d_out * self.K)}


class ReservoirKNN(KNN):
    def __init__(self, d_out, K, cap, seed, k=7):
        super().__init__(d_out, K, k=k)
        self.cap, self.rng, self.seen = cap, np.random.default_rng(seed + 55), 0

    def update(self, X, Y):
        for x, y in zip(X, Y):
            self.seen += 1
            if self.X is None:
                self.X, self.Y = x[None].copy(), y[None].copy()
            elif len(self.X) < self.cap:
                self.X = np.vstack([self.X, x[None]]); self.Y = np.vstack([self.Y, y[None]])
            else:
                j = self.rng.integers(0, self.seen)
                if j < self.cap:
                    self.X[j], self.Y[j] = x, y


def data(seed, T=100):
    world = FactoredWorld(d=10, K=3, A=3, n_parents=2, noise=0.1, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    tasks = [world.sample_task(rng) for _ in range(T)]
    key = lambda t: (tuple(map(tuple, t[0])), tuple(t[1]))  # noqa: E731
    seen_keys = {key(t) for t in tasks}
    held = []
    while len(held) < 30:
        t = world.sample_task(rng)
        if key(t) not in seen_keys:
            held.append(t)
    train = [world.sample(t, 100, rng)[:2] for t in tasks]
    test = [world.sample(t, 200, rng) for t in tasks]
    htest = [world.sample(t, 200, rng) for t in held]
    return world, train, test, htest


def acc(p, y):
    return float((p == y).mean())


def run(name, seed):
    torch.manual_seed(seed)
    world, train, test, htest = data(seed)
    card, d, K = world.card, world.d, world.K
    if name == "lace":
        m = LACE(card, d, K, order=3)
    elif name == "hashmap":
        m = HashMap(d, K)
    elif name == "knn_eq":
        m = ReservoirKNN(d, K, cap=BUDGET // 21, seed=seed)
    elif name == "rf_eq":
        m = RFRidge(card, d, K, D=357, lam=30.0, seed=seed)
    elif name == "mlp_rep_eq":
        m = MLP(card, d, K, epochs=30, replay=3205, seed=seed)
    t0 = time.process_time()
    R, H = {}, {}
    for t in range(100):
        m.update(*train[t])
        if t + 1 in CKPTS:
            R[t + 1] = [acc(m.predict(test[i][0]), test[i][2]) for i in range(t + 1)]
            H[t + 1] = float(np.mean([acc(m.predict(Xh), Yh) for Xh, _, Yh in htest]))
    final = np.array(R[100])
    best = np.array([max(R[c][i] for c in CKPTS if c > i) for i in range(100)])
    forg = best - final
    size = m.state_size() if hasattr(m, "state_size") else {}
    if name == "lace":
        size = {"numbers": size["lazy_ints"]}
    elif name == "mlp_rep_eq":
        size = {"numbers": size["params"] + size["buffer_ints"]}
    elif name == "knn_eq":
        size = {"numbers": int(m.X.size + m.Y.size)}
    elif name == "rf_eq":
        size = {"numbers": size["floats"] + 30 * 357}
    return {"method": name, "seed": seed, "heldout": H, "final_seen": float(final.mean()),
            "worst_seen": float(final.min()), "forget_mean": float(forg.mean()), "forget_max": float(forg.max()),
            "stored_numbers": size.get("numbers"), "cpu_s": time.process_time() - t0}


def main():
    torch.set_num_threads(1)
    methods = sys.argv[1].split(",") if len(sys.argv) > 1 else ["hashmap", "knn_eq", "rf_eq", "lace", "mlp_rep_eq"]
    base = os.path.join(HERE, "R2-CAP_on_X2_equal_budget_baselines")
    out = json.load(open(base + ".json")) if os.path.exists(base + ".json") else {"check": os.path.basename(base), "runs": []}
    done = {(r["method"], r["seed"]) for r in out["runs"]}
    for name in methods:
        for seed in (0, 1, 2):
            if (name, seed) in done:
                continue
            r = run(name, seed)
            out["runs"].append(r)
            print(f"{name:10s} s{seed} held@5/10/100 {r['heldout'][5]:.3f}/{r['heldout'][10]:.3f}/{r['heldout'][100]:.3f} "
                  f"final {r['final_seen']:.3f} worst {r['worst_seen']:.3f} forget {100*r['forget_mean']:.2f}/{100*r['forget_max']:.2f} pp "
                  f"stored {r['stored_numbers']:,} cpu {r['cpu_s']:.0f}s", flush=True)
            with open(base + ".json.tmp", "w") as f:
                json.dump(out, f, indent=1)
            os.replace(base + ".json.tmp", base + ".json")
    # summary
    lines = ["method      held@5   held@10  held@100  final  worst  forget mean/max (pp)  stored numbers  (mean of 3 seeds)"]
    for name in ["lace", "hashmap", "knn_eq", "rf_eq", "mlp_rep_eq"]:
        rs = [r for r in out["runs"] if r["method"] == name]
        if not rs:
            continue
        g = lambda k: np.mean([r[k] for r in rs])  # noqa: E731
        h = lambda c: np.mean([r["heldout"][str(c)] if str(c) in r["heldout"] else r["heldout"][c] for r in rs])  # noqa: E731
        lines.append(f"{name:10s}  {h(5):.3f}    {h(10):.3f}    {h(100):.3f}    {g('final_seen'):.3f}  {g('worst_seen'):.3f}"
                     f"  {100*g('forget_mean'):.2f} / {100*g('forget_max'):.2f}            {int(g('stored_numbers')):,}")
    txt = "\n".join(lines)
    print(txt)
    with open(base + ".out", "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
