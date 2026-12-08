"""R2-CAUSAL check on X2 (LACE): can Bayesian-evidence structure learning + greedy promotion recover interactions of
order > k and 'derived variables'?

X2's claim (PROPOSAL §2.3 rule 4, H2, Exp A2): interactions of order k+1 are recovered by a slow promotion step that
tries "MAP parent set + one variable" on the ledger (exact backfill); on A2 (random order-4 tables) it fires at the
first sleep and recovers 100% of structures.  A random table has strong lower-order marginal signal, so the greedy path
MAP(3) -> MAP(3)+1 exists.  Two mechanism classes without such a path:

  parity : y_j = (x_p1 + x_p2 + x_p3 + x_p4) mod 3 over 4 random inputs (uniform full-support inputs): every proper
           subset of the parents carries ZERO information about y_j, so no order-<=3 group has an evidence advantage
           and the greedy step has nothing to extend.  (The information IS in the data: an order-4 dictionary finds it.)
  count  : y_j = 1[ #{i in S_j : x_i = 2} >= 3 ] over a random 8-subset S_j of the 11 inputs: a 'derived variable'
           (a count) that is linear in the order-1 one-hot features but whose single-group representation needs order 8.

Learners (X2 code, unchanged): lace (order 3, BMA), lace_p (order 3 + promotion every 5 tasks, margin 3 nats,
max_order 6, exact ledger backfill), lace4 (order-4 dictionary, parity only), ridge1 (X2's DictRidge on the order-1
dictionary = additive one-hot ridge, lam 1), mlp_joint (X2's MLP 256x256 trained jointly, 30 epochs).
World: d=10 ternary state inputs + ternary action, outputs = next state (10), 10% label noise, full-support i.i.d.
inputs, 40 tasks x 100 samples (no regions), test = 2000 fresh samples vs clean labels.  Seeds 0,1,2.
Output: R2-CAUSAL_on_X2_structure_limits.json/.out
"""
import sys
sys.dont_write_bytecode = True
import json, os, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "X2", "proto"))
from lace import LACE, DictRidge             # noqa: E402
from lace_promote import PromotingLACE      # noqa: E402
from baselines import MLP                   # noqa: E402

torch.set_num_threads(1)
d, K, A = 10, 3, 3
card = np.array([K] * d + [A])
V = d + 1


def world(kind, seed):
    rng = np.random.default_rng(seed + 31337)
    if kind == "parity":
        P = [np.sort(rng.choice(V, size=4, replace=False)) for _ in range(d)]
        f = lambda X: np.stack([X[:, P[j]].sum(1) % 3 for j in range(d)], 1)
    else:
        P = [np.sort(rng.choice(V, size=8, replace=False)) for _ in range(d)]
        f = lambda X: np.stack([((X[:, P[j]] == 2).sum(1) >= 3).astype(np.int64) for j in range(d)], 1)
    return P, f


def sample(f, n, rng, noise=0.1):
    X = rng.integers(0, 3, size=(n, V))
    Yc = f(X)
    flip = rng.random(Yc.shape) < noise
    Y = np.where(flip, rng.integers(0, 3, size=Yc.shape), Yc)
    return X, Y, Yc


def run(kind, seed, T=40, n_task=100):
    P, f = world(kind, seed)
    rng = np.random.default_rng(seed + 4242)
    train = [sample(f, n_task, rng)[:2] for _ in range(T)]
    Xt, _, Yt = sample(f, 2000, rng)
    methods = ["lace", "lace_p", "ridge1", "mlp_joint"] + (["lace4"] if kind == "parity" else [])
    out = {}
    for name in methods:
        t0 = time.time()
        if name == "lace":
            m = LACE(card, d, K, order=3)
        elif name == "lace4":
            m = LACE(card, d, K, order=4)
        elif name == "lace_p":
            m = PromotingLACE(card, d, K, order=3, every=5, margin=3.0, max_order=6)
        elif name == "ridge1":
            m = DictRidge(card, d, K, order=1, lam=1.0)
        elif name == "mlp_joint":
            m = MLP(card, d, K, seed=seed)
        curve = []
        if name == "mlp_joint":
            Xa = np.vstack([x for x, _ in train]); Ya = np.vstack([y for _, y in train])
            m.fit_joint(Xa, Ya, epochs=30)
        else:
            for t, (X, Y) in enumerate(train):
                m.update(X, Y)
                if (t + 1) in (5, 10, 20, 40):
                    curve.append([t + 1, float((m.predict(Xt) == Yt).mean())])
        acc = float((m.predict(Xt) == Yt).mean())
        r = dict(test_acc=acc, curve=curve, time_s=time.time() - t0)
        if name.startswith("lace"):
            mg = m.map_groups()
            r["map_groups"] = [list(map(int, g)) for g in mg]
            r["map_contains_all_parents"] = float(np.mean([set(P[j]).issubset(set(g)) for j, g in enumerate(mg)]))
            r["map_order"] = [len(g) for g in mg]
        if name == "lace_p":
            r["promotions"] = [(int(a), int(b), list(map(int, c))) for a, b, c in m.promotions]
            r["backfill_samples"] = int(m.backfill_samples)
        out[name] = r
        print(kind, seed, name, f"acc={acc:.3f}", {k: v for k, v in r.items() if k in ("curve", "map_order",
              "map_contains_all_parents")}, f"{r['time_s']:.0f}s", flush=True)
    out["true_parents"] = [list(map(int, p)) for p in P]
    return out


def main():
    res = dict(config=dict(d=d, K=K, A=A, T=40, n_task=100, noise=0.1, test=2000), runs={})
    for kind in ("parity", "count"):
        for seed in (0, 1, 2):
            res["runs"][f"{kind}_s{seed}"] = run(kind, seed)
    summ = {}
    for kind in ("parity", "count"):
        rs = [res["runs"][f"{kind}_s{s}"] for s in (0, 1, 2)]
        summ[kind] = {m: [round(float(np.mean([r[m]["test_acc"] for r in rs])), 3),
                          round(float(np.std([r[m]["test_acc"] for r in rs])), 3)]
                      for m in rs[0] if m != "true_parents"}
        summ[kind]["lace_p_promotions_per_run"] = [len(r["lace_p"]["promotions"]) for r in rs]
        summ[kind]["lace_p_map_contains_parents"] = [r["lace_p"]["map_contains_all_parents"] for r in rs]
    res["summary"] = summ
    print(json.dumps(summ, indent=1))
    p = os.path.join(HERE, "R2-CAUSAL_on_X2_structure_limits.json")
    json.dump(res, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)


if __name__ == "__main__":
    main()
