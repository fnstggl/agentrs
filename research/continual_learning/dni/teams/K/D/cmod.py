"""K-D control with EGL's inductive bias but none of its explain-then-grow machinery: a Mendez & Eaton (ICLR 2021,
arXiv:2007.07732)-style lifelong soft-modular learner, given

  * EGL's exact module class (D's `Mod`: radius-1 circular conv, hidden 48) and interface (softmax token distributions);
  * a bank of K = 10 modules (true primitive count 8 is NOT given; 10 is generous) and D = 3 slots with an identity
    option (max trained depth 3, like EGL's d_max);
  * the same stream in the same order (the curriculum), processed task by task:
      assimilation  - fit only the new context's structure logits psi (modules frozen), then
      accommodation - train modules + all seen contexts' psi on ALL data seen so far (generous joint replay);
    a small entropy penalty pushes structures toward one-hot;
  * the same test-time search EGL uses at adaptation: exhaustive enumeration of HARD programs over the bank (depth
    <= 4 here, more than EGL's 3 symbols), chosen by log-likelihood on the k = 8 shots. The CAVIA/Mendez alternative
    (fit a new psi on the 8 shots) is reported too.

If this closes the gap, EGL's specific mechanism (explain-then-grow, frozen modules, deferral, macros) is not what
produces the held-out result; the module class + curriculum + discrete test-time search are.
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dni.teams.D.learner.egl import BatchedMods, onehot

torch.set_num_threads(1)


class CMod:
    def __init__(self, V, L, K=10, D=3, hidden=48, budget_s=1200.0, assim_steps=150, batch=32, lr=3e-3,
                 ent=0.003, adapt_depth=4, seed=0, verbose=True, hard_init=0.0):
        self.V, self.L, self.K, self.D = V, L, K, D
        self.budget_s, self.assim_steps, self.batch, self.lr, self.ent = budget_s, assim_steps, batch, lr, ent
        self.adapt_depth, self.verbose, self.hard_init = adapt_depth, verbose, hard_init
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.bank = BatchedMods(K, V, hidden, 1)
        self.psi = {}
        self.data, self.order = {}, []
        self.n_stream = None
        self.t_used = 0.0
        self.progs = {}            # ctx -> hard program (held-out, after discrete adaptation)
        self.mode = "soft"
        self.log = []

    # ---------------------------------------------------------------- model
    def _mods(self, p):
        """p (n, V, L) -> softmax outputs of all K modules (n, K, V, L)."""
        return F.softmax(self.bank(p.repeat(1, self.K, 1)), 2)

    def _forward(self, psis, p):
        """psis (n, D, K+1) structure logits per sample; p (n, V, L) -> log-probs (n, V, L)."""
        for d in range(self.D):
            w = F.softmax(psis[:, d], 1)                              # (n, K+1)
            m = self._mods(p)
            p = (w[:, :self.K, None, None] * m).sum(1) + w[:, self.K, None, None] * p
        return torch.log(p.clamp_min(1e-6))

    def _new_psi(self):
        if self.hard_init:      # Mendez & Eaton: start each task from a random (near) one-hot structure
            z = torch.zeros(self.D, self.K + 1)
            z[torch.arange(self.D), torch.from_numpy(self.rng.integers(0, self.K + 1, self.D))] = self.hard_init
            return nn.Parameter(z + 0.1 * torch.randn(self.D, self.K + 1))
        return nn.Parameter(0.5 * torch.randn(self.D, self.K + 1))

    def _batch(self, ctxs):
        ks = self.rng.choice(len(ctxs), self.batch)
        xs, ys, ps = [], [], []
        for k in ks:
            X, Y = self.data[ctxs[k]]
            i = int(self.rng.integers(len(X)))
            xs.append(X[i]); ys.append(Y[i]); ps.append(ctxs[k])
        return onehot(np.stack(xs), self.V), torch.from_numpy(np.stack(ys)), ps

    def _step(self, opt, ctxs):
        p, y, cs = self._batch(ctxs)
        psis = torch.stack([self.psi[c] for c in cs])
        loss = F.nll_loss(self._forward(psis, p), y)
        w = F.softmax(psis, 2)
        loss = loss + self.ent * (-(w * torch.log(w + 1e-9)).sum(2).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        return float(loss.detach())

    # ---------------------------------------------------------------- protocol
    def learn(self, ctx, x, y):
        t0 = time.process_time()
        x, y = np.asarray(x), np.asarray(y)
        if ctx in self.data:
            X0, Y0 = self.data[ctx]
            self.data[ctx] = (np.concatenate([X0, x]), np.concatenate([Y0, y]))
        else:
            self.data[ctx] = (x, y)
            self.order.append(ctx)
            self.psi[ctx] = self._new_psi()
        # assimilation: structure only
        for prm in self.bank.parameters():
            prm.requires_grad_(False)
        opt = torch.optim.Adam([self.psi[ctx]], lr=3e-2)
        for _ in range(self.assim_steps if len(self.order) > 1 else 0):
            self._step(opt, [ctx])
        for prm in self.bank.parameters():
            prm.requires_grad_(True)
        # accommodation: modules + all structures on all data so far (time-budgeted per stream task)
        per_task = self.budget_s / max(1, self.n_stream or 32)
        opt = torch.optim.Adam([{"params": self.bank.parameters(), "lr": self.lr},
                                {"params": [self.psi[c] for c in self.order], "lr": 3e-2}])
        t1 = time.process_time()
        st = 0
        while time.process_time() - t1 < per_task:
            # half the batch from the current task, half replay (current task emphasised, all data kept)
            loss = self._step(opt, [ctx] * len(self.order) + self.order)
            st += 1
        self.t_used += time.process_time() - t0
        if self.verbose:
            print(f"    task {len(self.order):2d} ctx {ctx} steps {st} loss {loss:.3f} "
                  f"train-acc {self._train_acc(ctx):.3f}", flush=True)
        self.log.append((len(self.order), st, round(loss, 4)))

    @torch.no_grad()
    def _train_acc(self, ctx):
        X, Y = self.data[ctx]
        out = self._forward(self.psi[ctx].unsqueeze(0).expand(len(X), -1, -1), onehot(X, self.V)).argmax(1).numpy()
        return float(((out == Y).mean() - 1 / self.V) / (1 - 1 / self.V))

    @torch.no_grad()
    def _hard_search(self, X, Y):
        p0 = onehot(X, self.V)
        y = torch.from_numpy(Y)
        outs = {(): p0}
        best = (-math.inf, None)
        for d in range(1, self.adapt_depth + 1):
            for prog in itertools.product(range(self.K), repeat=d):
                par = outs[prog[:-1]]
                key = prog[:-1]                     # all K modules evaluated once per prefix (grouped conv)
                if ("all", key) not in outs:
                    outs[("all", key)] = self.bank(par.repeat(1, self.K, 1))           # (n, K, V, L) logits
                lg = outs[("all", key)][:, prog[-1]]
                if d < self.adapt_depth:
                    outs[prog] = F.softmax(lg, 1)
                ll = -F.cross_entropy(lg, y, reduction="sum").item() - d * math.log(self.K)
                if ll > best[0]:
                    best = (ll, prog)
        return best[1]

    def adapt(self, ctx, x, y):
        x, y = np.asarray(x), np.asarray(y)
        if self.mode == "hard":
            self.progs[ctx] = self._hard_search(x, y)
            return
        self.data[ctx] = (x, y)
        self.psi[ctx] = self._new_psi()
        for prm in self.bank.parameters():
            prm.requires_grad_(False)
        opt = torch.optim.Adam([self.psi[ctx]], lr=3e-2)
        for _ in range(300):
            self._step(opt, [ctx])
        for prm in self.bank.parameters():
            prm.requires_grad_(True)

    @torch.no_grad()
    def predict(self, ctx, x):
        p = onehot(np.asarray(x), self.V)
        if ctx in self.progs:
            for k in self.progs[ctx]:
                p = F.softmax(self.bank(p.repeat(1, self.K, 1))[:, k], 1)
            return p.argmax(1).numpy()
        return self._forward(self.psi[ctx].unsqueeze(0).expand(len(x), -1, -1), p).argmax(1).numpy()

    def program(self, ctx):
        return self.progs.get(ctx)

    def stats(self):
        n = int(sum(p.numel() for p in self.bank.parameters()))
        return {"total_params": n + self.D * (self.K + 1) * len(self.psi), "n_modules": self.K,
                "cpu_train_s": self.t_used}
