"""Experiment B (X2): changing mechanisms, contradictory evidence and recurrence, no task boundaries given.

Stream of 80 tasks x 100 samples (each task = new region of the joint space, as in Exp A).  Mechanisms of
variables {0,1} follow regime A for tasks 0-29, regime B for 30-49, A again for 50-69, B again for 70-79.
Prequential (predict-then-learn) accuracy against the noise-free mechanism of the CURRENT regime.
"""
import argparse
import json
import os
import time
import numpy as np
import torch

from world import FactoredWorld, onehot_inputs
from lace_fork import ForkLACE
from baselines import MLP

PHASES = [(0, 30, "A"), (30, 50, "B"), (50, 70, "A"), (70, 80, "B")]


class OnlineMLP(MLP):
    def __init__(self, *a, steps=10, **k):
        super().__init__(*a, **k)
        self.steps = steps
        self.blkX, self.blkY = [], []

    def predict_proba1(self, x):
        return self.predict(x[None])[0]

    def observe(self, x, y, W=10):
        self.blkX.append(x); self.blkY.append(y)
        if len(self.blkX) == W:
            X, Y = np.array(self.blkX), np.array(self.blkY)
            Z = torch.tensor(onehot_inputs(X, self.card)); Yt = torch.tensor(Y, dtype=torch.long)
            for _ in range(self.steps):
                Zb, Yb = Z, Yt
                if self.replay and self.bufX is not None and len(self.bufX):
                    r = self.rng.integers(0, len(self.bufX), size=len(X))
                    Zb = torch.cat([Z, torch.tensor(onehot_inputs(self.bufX[r], self.card))])
                    Yb = torch.cat([Yt, torch.tensor(self.bufY[r], dtype=torch.long)])
                self._step(Zb, Yb)
            if self.replay:
                self._reservoir(X, Y)
            self.blkX, self.blkY = [], []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", default="fork,static,decay,mlp_seq,mlp_replay")
    ap.add_argument("--d", type=int, default=6)
    ap.add_argument("--n_task", type=int, default=100)
    ap.add_argument("--out", default="results_b")
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    world = FactoredWorld(d=args.d, K=3, A=3, n_parents=2, noise=0.1, seed=args.seed)
    tabs = {"A": world.tables, "B": world.new_regime([0, 1], seed=args.seed + 777)}
    rng = np.random.default_rng(args.seed + 2000)
    stream = []
    for a, b, reg in PHASES:
        for t in range(a, b):
            task = world.sample_task(rng)
            X, Y, Yc = world.sample(task, args.n_task, rng, tables=tabs[reg])
            stream.append((t, reg, X, Y, Yc))

    for name in args.methods.split(","):
        if name in ("fork", "static", "decay"):
            m = ForkLACE(world.card, world.d, world.K, mode=name)
        elif name == "mlp_seq":
            m = OnlineMLP(world.card, world.d, world.K, lr=3e-3, seed=args.seed)
        elif name == "mlp_replay":
            m = OnlineMLP(world.card, world.d, world.K, lr=3e-3, replay=500, seed=args.seed)
        t0 = time.time()
        correct = []      # per sample: (task, d) bool
        for t, reg, X, Y, Yc in stream:
            for x, y, yc in zip(X, Y, Yc):
                if isinstance(m, ForkLACE):
                    pred = m.predict_proba(x).argmax(-1)
                else:
                    pred = m.predict_proba1(x)
                correct.append(pred == yc)
                m.observe(x, y)
        C = np.array(correct, dtype=float).reshape(len(stream), args.n_task, world.d)
        res = {"method": name, "seed": args.seed, "time_s": time.time() - t0,
               "task_acc_affected": C[:, :, :2].mean((1, 2)).tolist(),
               "task_acc_unaffected": C[:, :, 2:].mean((1, 2)).tolist(),
               "switch_first50_affected": {}}
        for a, b, reg in PHASES[1:]:
            res["switch_first50_affected"][f"{reg}@{a}"] = float(C[a, :50, :2].mean())
        for a, b, reg in PHASES:
            res[f"phase_{reg}{a}_affected"] = float(C[a:b, :, :2].mean())
            res[f"phase_{reg}{a}_unaffected"] = float(C[a:b, :, 2:].mean())
        if isinstance(m, ForkLACE):
            res["n_contexts"] = m.n_contexts()
            res["assign"] = m.assign_log
        print(name, args.seed, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()
                                if k.startswith("phase") or k.startswith("switch") or k == "n_contexts"},
              f"{res['time_s']:.0f}s", flush=True)
        with open(os.path.join(args.out, f"{name}_s{args.seed}.json"), "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
