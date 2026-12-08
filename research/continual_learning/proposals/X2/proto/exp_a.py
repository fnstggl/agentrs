"""Experiment A (X2): 100-task compositional causal stream.  Retention, zero-shot transfer to unseen task
combinations, growth, cost.  Usage:
  taskset -c 48-55,96-103 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
     /workspace/venvs/clr/bin/python exp_a.py --seed 0 --methods lace,dictridge,rfridge,mlp_seq,mlp_replay,mlp_joint,knn
"""
import argparse
import json
import os
import time
import numpy as np
import torch

from world import FactoredWorld
from lace import LACE, DictRidge
from lace_promote import PromotingLACE
from baselines import MLP, RFRidge, KNN

CKPTS = [1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def acc(pred, Yc):
    return float((pred == Yc).mean())


def make_method(name, world, seed, args):
    card, d, K = world.card, world.d, world.K
    if name == "lace":
        return LACE(card, d, K, order=3, beta=args.beta)
    if name == "lace4":   # order-4 dictionary == order-3 LACE after promoting all 4-groups with exact backfill
        return LACE(card, d, K, order=4, beta=args.beta)
    if name == "lace_p":  # order-3 LACE + sleep-phase promotion with exact ledger backfill every 5 tasks
        return PromotingLACE(card, d, K, order=3, beta=args.beta, every=5)
    if name == "dictridge":
        return DictRidge(card, d, K, order=3, lam=args.lam_dict)
    if name == "rfridge":
        return RFRidge(card, d, K, D=args.rf_D, lam=args.lam_rf, seed=seed)
    if name == "mlp_seq":
        return MLP(card, d, K, epochs=args.epochs, seed=seed)
    if name == "mlp_replay":
        return MLP(card, d, K, epochs=args.epochs, replay=args.buffer, seed=seed)
    if name == "mlp_joint":
        return MLP(card, d, K, seed=seed)
    if name == "knn":
        return KNN(d, K, k=7)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", default="lace,dictridge,rfridge,mlp_seq,mlp_replay,mlp_joint,knn")
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--n_heldout", type=int, default=30)
    ap.add_argument("--d", type=int, default=10)
    ap.add_argument("--n_parents", type=int, default=2)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--lam_dict", type=float, default=1.0)
    ap.add_argument("--lam_rf", type=float, default=1.0)
    ap.add_argument("--rf_D", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--buffer", type=int, default=1000)
    ap.add_argument("--joint_epochs", type=int, default=30)
    ap.add_argument("--diag", type=int, default=1, help="evaluate R[i,i] after every task")
    ap.add_argument("--out", default="results_a")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    world = FactoredWorld(d=args.d, K=3, A=3, n_parents=args.n_parents, noise=0.1, seed=args.seed)
    rng = np.random.default_rng(args.seed + 1000)
    tasks = [world.sample_task(rng) for _ in range(args.T)]
    key = lambda t: (tuple(map(tuple, t[0])), tuple(t[1]))
    seen_keys = {key(t) for t in tasks}
    held = []
    while len(held) < args.n_heldout:
        t = world.sample_task(rng)
        if key(t) not in seen_keys:
            held.append(t)
    train = [world.sample(t, args.n_train, rng)[:2] for t in tasks]
    test = [world.sample(t, args.n_test, rng) for t in tasks]
    htest = [world.sample(t, args.n_test, rng) for t in held]
    # fraction of held-out test inputs whose exact joint configuration appears in training data
    allX = {tuple(x) for X, _ in train for x in X}
    novelty = float(np.mean([tuple(x) not in allX for X, _, _ in htest for x in X]))

    for name in args.methods.split(","):
        m = make_method(name, world, args.seed, args)
        res = {"method": name, "seed": args.seed, "args": vars(args), "ckpts": [], "R": [], "diag": [],
               "heldout": [], "size": [], "heldout_config_novelty": novelty}
        t0 = time.time()
        allXs, allYs = [], []
        for t in range(args.T):
            X, Y = train[t]
            allXs.append(X); allYs.append(Y)
            if name == "mlp_joint":
                if (t + 1) not in CKPTS:
                    continue
                m.fit_joint(np.vstack(allXs), np.vstack(allYs), epochs=args.joint_epochs)
            else:
                m.update(X, Y)
            if args.diag and name != "mlp_joint":
                Xt, _, Yc = test[t]
                res["diag"].append(acc(m.predict(Xt), Yc))
            if (t + 1) in CKPTS:
                row = [acc(m.predict(test[i][0]), test[i][2]) for i in range(t + 1)]
                hrow = [acc(m.predict(Xh), Yh) for Xh, _, Yh in htest]
                res["ckpts"].append(t + 1); res["R"].append(row)
                res["heldout"].append(float(np.mean(hrow)))
                res["size"].append(m.state_size())
                extra = ""
                if name.startswith("lace"):
                    mg = m.map_groups()
                    truth = [tuple(sorted(list(world.parents[j]) + [world.d])) for j in range(world.d)]
                    rec = float(np.mean([tuple(sorted(g)) == tr for g, tr in zip(mg, truth)]))
                    res.setdefault("structure_recovery", []).append(rec)
                    res.setdefault("active_params", []).append(m.active_params())
                    extra = f" struct={rec:.2f}"
                print(f"[{name} s{args.seed}] t={t+1} seen={np.mean(row):.4f} held={res['heldout'][-1]:.4f}"
                      f" {time.time()-t0:.1f}s{extra}", flush=True)
        res["time_s"] = time.time() - t0
        if name == "lace":
            m.save(os.path.join(args.out, f"lace_state_s{args.seed}.npz"))
            np.save(os.path.join(args.out, f"lace_pred_s{args.seed}.npy"),
                    np.stack([m.predict(Xh) for Xh, _, _ in htest]))
        with open(os.path.join(args.out, f"{name}_s{args.seed}.json"), "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
