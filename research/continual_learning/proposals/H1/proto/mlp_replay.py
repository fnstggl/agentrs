"""Baseline: trained MLP + reservoir replay (torch, CPU) with explicit persistent-memory accounting.

Persistent bytes = parameters (fp32) + Adam moments (fp32, needed to resume training exactly) + replay buffer (fp32
inputs + targets) + RNG state. The buffer size is derived from a byte budget so the baseline can be matched to the
analytic memory's persistent bytes.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from clr.core import BaseLearner


class MLPReplay(BaseLearner):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256, depth: int = 2, budget_bytes: int = 1 << 20,
                 lr: float = 1e-3, iters: int = 4, replay_batch: int = 64, classification: bool = False,
                 seed: int = 0, threads: int = 2):
        super().__init__()
        torch.set_num_threads(threads)
        self.g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        layers, d = [], in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)  # float32
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.in_dim, self.out_dim, self.classification = in_dim, out_dim, classification
        self.iters, self.replay_batch = iters, replay_batch
        n_par = sum(p.numel() for p in self.net.parameters())
        per_sample = 4 * (in_dim + (1 if classification else out_dim))
        self.capacity = max(0, int((budget_bytes - 3 * 4 * n_par) // per_sample))
        self.bx = np.zeros((self.capacity, in_dim), np.float32)
        self.by = np.zeros((self.capacity,) if classification else (self.capacity, out_dim), np.float32)
        self.seen = 0
        self.rng = np.random.default_rng(seed)
        self.name = f"mlp+replay[h={hidden},cap={self.capacity}]"

    def _add(self, x, y):
        for i in range(len(x)):
            if self.seen < self.capacity:
                self.bx[self.seen], self.by[self.seen] = x[i], y[i]
            elif self.capacity > 0:
                j = self.rng.integers(0, self.seen + 1)
                if j < self.capacity:
                    self.bx[j], self.by[j] = x[i], y[i]
            self.seen += 1

    def _loss(self, out, y):
        if self.classification:
            return nn.functional.cross_entropy(out, torch.as_tensor(y, dtype=torch.long))
        return ((out - torch.as_tensor(np.asarray(y, np.float32)).reshape(out.shape)) ** 2).mean()

    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float64)
        y = np.asarray(y)
        nb = min(self.seen, self.capacity)
        for _ in range(self.iters):
            xb, yb = x, y
            if nb > 0:
                idx = self.rng.integers(0, nb, min(self.replay_batch, nb))
                xb = np.concatenate([x, self.bx[idx]])
                yb = np.concatenate([y if self.classification else y.reshape(len(y), -1), self.by[idx]])
            self.opt.zero_grad()
            loss = self._loss(self.net(torch.as_tensor(np.asarray(xb, np.float32))), yb)
            loss.backward()
            self.opt.step()
        self._add(x, y if self.classification else y.reshape(len(y), -1))
        self.n_observed += len(x)

    @torch.no_grad()
    def predict(self, x, task_id=None):
        return self.net(torch.as_tensor(np.asarray(x, np.float32))).numpy().astype(np.float64)

    def state_dict(self):
        return {"net": {k: v.numpy().copy() for k, v in self.net.state_dict().items()},
                "opt": self.opt.state_dict(), "bx": self.bx, "by": self.by, "seen": self.seen,
                "rng": self.rng.bit_generator.state}

    def load_state_dict(self, sd):
        self.net.load_state_dict({k: torch.as_tensor(v) for k, v in sd["net"].items()})
        self.opt.load_state_dict(sd["opt"])
        self.bx, self.by, self.seen = np.array(sd["bx"]), np.array(sd["by"]), int(sd["seen"])
        self.rng.bit_generator.state = sd["rng"]

    def resources(self):
        n_par = sum(p.numel() for p in self.net.parameters())
        stored = min(self.seen, self.capacity)
        return {"n_params_total": n_par, "n_params_active": n_par,
                "persistent_bytes": 3 * 4 * n_par + self.capacity * 4 * (self.in_dim + (1 if self.classification else self.out_dim)),
                "stored_samples": stored, "active_flops_per_query": 2 * n_par}
