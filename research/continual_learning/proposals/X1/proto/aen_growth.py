"""AEN-1: AEN + representation growth by *appending* learned immutable feature families.

Every `every` tasks a consolidation step runs:
  1. discovery  -- fit a small MLP to the residual of the current exact predictor on the discovery
                   data (full log in 'log' mode, a bounded reservoir otherwise) and take the top-k
                   eigenvectors V of its average gradient outer product (AGOP);
  2. proposal   -- a new immutable multi-resolution tiling family on the view u = (x - c) V / s;
  3. transaction-- admit it (mode 'log' exact backfill / 'res' reservoir estimate / 'zero' zero-pad),
                   re-solve, compare held-out validation error, commit or roll back.
Nothing that already exists is ever modified: old families, their registry and their evidence stay.
"""
import os

import numpy as np
import torch
import torch.nn as nn

from aen import AEN, TilingFamily

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))


def agop_directions(X, r, k, seed, hidden=64, steps=1500, lr=3e-3, batch=256, wd=1e-4):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xt = torch.as_tensor(X, dtype=torch.float32); rt = torch.as_tensor(r, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                        nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        idx = torch.as_tensor(rng.integers(0, len(r), size=min(batch, len(r))))
        loss = ((net(Xt[idx]).squeeze(-1) - rt[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    Xg = Xt.clone().requires_grad_(True)
    net(Xg).sum().backward()
    G = Xg.grad.detach().numpy().astype(float)
    M = G.T @ G / len(G)
    ev, evec = np.linalg.eigh(M)
    order = np.argsort(ev)[::-1]
    return evec[:, order[:k]], ev[order]


class Reservoir:
    def __init__(self, size, d, seed):
        self.X = np.zeros((size, d)); self.y = np.zeros(size); self.size = size; self.seen = 0
        self.rng = np.random.default_rng(seed)

    def add(self, X, y):
        for x, t in zip(X, y):
            if self.seen < self.size:
                self.X[self.seen] = x; self.y[self.seen] = t
            else:
                j = self.rng.integers(0, self.seen + 1)
                if j < self.size:
                    self.X[j] = x; self.y[j] = t
            self.seen += 1

    def data(self):
        n = min(self.seen, self.size)
        return self.X[:n], self.y[:n]


class AEN1:
    def __init__(self, base_fams, d, k, mode, seed, lam=1.0, widths=(1.0, 0.5, 0.25), L=4, every=10,
                 res_size=2000, val_frac=0.1, val_size=1000, accept_tol=0.02, max_families=None, schedule=None):
        self.m = AEN(base_fams, lam=lam, keep_log=(mode == "log"))
        self.d, self.k, self.mode, self.seed = d, k, mode, seed
        self.widths, self.L, self.every = list(widths), L, every
        self.val = Reservoir(val_size, d, seed + 1)
        self.res = Reservoir(res_size, d, seed + 2)
        self.val_frac, self.accept_tol, self.max_families = val_frac, accept_tol, max_families
        self.rng = np.random.default_rng(seed + 3)
        self.schedule = set(schedule) if schedule is not None else None
        self.t = 0
        self.events = []
        self.n_learned = 0

    def train_task(self, X, y):
        n = len(y)
        perm = self.rng.permutation(n)
        nv = int(round(self.val_frac * n))
        vi, ti = perm[:nv], perm[nv:]
        self.val.add(X[vi], y[vi])
        self.m.observe(X[ti], y[ti])
        if self.mode != "log":
            self.res.add(X[ti], y[ti])
        self.t += 1
        due = (self.t in self.schedule) if self.schedule is not None else (self.t % self.every == 0)
        if due and (self.max_families is None or self.n_learned < self.max_families):
            self.consolidate()

    def _val_mse(self):
        Xv, yv = self.val.data()
        return float(np.mean((self.m.predict(Xv) - yv) ** 2))

    def consolidate(self):
        if self.mode == "log":
            Xd = np.concatenate(self.m.logX); yd = np.concatenate(self.m.logy)
        else:
            Xd, yd = self.res.data()
        r = yd - self.m.predict(Xd)
        V, ev = agop_directions(Xd, r, self.k, seed=self.seed * 1000 + self.t)
        c = Xd.mean(0)
        s = ((Xd - c) @ V).std(0) + 1e-12
        fam = TilingFamily(f"learned{self.t}", V, c, s, self.widths, self.L, seed=self.seed * 7919 + self.t)
        before = self._val_mse()
        snap = self.m.snapshot()
        decide_mode = "res" if self.mode == "zero" else self.mode
        if decide_mode == "log":
            self.m.admit(fam, "log")
        else:
            Xr, yr = self.res.data()
            self.m.admit(fam, "res", Xr, yr, n_hist=self.m.n)
        after = self._val_mse()
        accept = after < before * (1.0 - self.accept_tol)
        ev_rec = {"t": self.t, "val_before": before, "val_after": after, "accepted": bool(accept),
                  "agop_top_eigs": ev[:4].tolist(), "n_feat_after": int(self.m.n_feat)}
        if not accept:
            self.m.restore(snap)
        elif self.mode == "zero":
            self.m.restore(snap)
            self.m.admit(fam, "zero")
            ev_rec["val_after_zero_commit"] = self._val_mse()
        if accept:
            self.n_learned += 1
            self.last_V = V
        self.events.append(ev_rec)

    def predict(self, X):
        return self.m.predict(X)

    def memory(self):
        mem = self.m.memory()
        mem["reservoir_floats"] = int(min(self.res.seen, self.res.size) * (self.d + 1)) if self.mode != "log" else 0
        mem["val_floats"] = int(min(self.val.seen, self.val.size) * (self.d + 1))
        return mem
