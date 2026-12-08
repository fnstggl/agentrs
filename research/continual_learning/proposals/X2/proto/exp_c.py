"""Experiment C (X2): incompressible random facts under a fixed memory budget (DIRECTIVE stage 1).

Stream of T tasks x n facts; each fact = (random 32-bit key, random label in 0..9).  Recall of trained facts is
measured per task after the whole stream.  Learners with the SAME number of stored numbers:
  * hashed additive memory (LACE with one group = the key, cells hashed into m buckets; counts add) -- capacity
    errors are collisions, which do not depend on time order (Thm 1);
  * MLP (32 -> h -> 10), sequential fine-tuning -- capacity errors concentrate on early tasks (recency);
  * MLP with the same parameter count + reservoir replay (buffer counted on top, reported).
Prediction E7: per-task accuracy is flat in task index for the hashed memory and increasing for SGD.
"""
import argparse
import json
import os
import numpy as np
import torch
import torch.nn as nn


def bits(keys):
    return ((keys[:, None] >> np.arange(32)[None, :]) & 1).astype(np.float32)


class HashMem:
    def __init__(self, m, L=10, seed=0):
        self.m, self.L = m, L
        self.C = np.zeros((m, L), dtype=np.int64)
        self.a = np.uint64(np.random.default_rng(seed).integers(1, 2**61) | 1)

    def h(self, keys):
        return ((keys.astype(np.uint64) * self.a) >> np.uint64(40)) % np.uint64(self.m)

    def update(self, keys, y):
        np.add.at(self.C, (self.h(keys).astype(np.int64), y), 1)

    def predict(self, keys):
        return self.C[self.h(keys).astype(np.int64)].argmax(-1)


class Net:
    def __init__(self, h, L=10, epochs=30, lr=1e-3, replay=0, seed=0):
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(32, h), nn.ReLU(), nn.Linear(h, L))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.epochs, self.replay = epochs, replay
        self.rng = np.random.default_rng(seed)
        self.bk = np.zeros(0, dtype=np.int64); self.by = np.zeros(0, dtype=np.int64); self.seen = 0

    def update(self, keys, y):
        X = torch.tensor(bits(keys)); Y = torch.tensor(y)
        for _ in range(self.epochs):
            perm = self.rng.permutation(len(keys))
            for s in range(0, len(keys), 32):
                b = perm[s:s + 32]
                xb, yb = X[b], Y[b]
                if self.replay and len(self.bk):
                    r = self.rng.integers(0, len(self.bk), size=len(b))
                    xb = torch.cat([xb, torch.tensor(bits(self.bk[r]))]); yb = torch.cat([yb, torch.tensor(self.by[r])])
                self.opt.zero_grad()
                nn.functional.cross_entropy(self.net(xb), yb).backward()
                self.opt.step()
        if self.replay:
            for k, l in zip(keys, y):
                self.seen += 1
                if len(self.bk) < self.replay:
                    self.bk = np.append(self.bk, k); self.by = np.append(self.by, l)
                else:
                    j = self.rng.integers(0, self.seen)
                    if j < self.replay:
                        self.bk[j], self.by[j] = k, l

    @torch.no_grad()
    def predict(self, keys):
        return self.net(torch.tensor(bits(keys))).argmax(-1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=int, default=50)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--m", type=int, default=4096)
    ap.add_argument("--out", default="results/c")
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    keys = rng.choice(2**32, size=args.T * args.n, replace=False).astype(np.int64)
    ys = rng.integers(0, 10, size=len(keys))
    tasks = [(keys[t * args.n:(t + 1) * args.n], ys[t * args.n:(t + 1) * args.n]) for t in range(args.T)]
    budget = args.m * 10
    h = (budget - 10) // 43                                        # 32h + h + 10h + 10 params
    res = {"seed": args.seed, "budget_numbers": budget, "mlp_hidden": h, "facts": len(keys)}
    for name, mk in [("hashmem", lambda: HashMem(args.m, seed=args.seed)),
                     ("hashmem_reversed", lambda: HashMem(args.m, seed=args.seed)),
                     ("mlp_seq", lambda: Net(h, seed=args.seed)),
                     ("mlp_replay", lambda: Net(h, replay=1000, seed=args.seed))]:
        m = mk()
        order = range(args.T)[::-1] if name.endswith("reversed") else range(args.T)
        for t in order:
            m.update(*tasks[t])
        res[name] = [float((m.predict(k) == y).mean()) for k, y in tasks]
        a = np.array(res[name])
        print(name, args.seed, f"mean={a.mean():.3f} first10={a[:10].mean():.3f} last10={a[-10:].mean():.3f}", flush=True)
    res["hashmem_order_invariant"] = res["hashmem"] == res["hashmem_reversed"]
    with open(os.path.join(args.out, f"c_s{args.seed}.json"), "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
