"""REX prototype (SYN-SIMPLE feasibility checks only; NOT library code, NOT an evaluator result).

REX = Replay-trained encoder + eXact versioned readout.  See reviews/R3/SYN-SIMPLE/DESIGN.md §1.

Deployed function:  f(x) = W_c^T z_v(x),  z_v(x) = [x (skip), phi_v(x), 1],  phi_v = FROZEN snapshot (version v) of the
working network's last hidden layer; W_c = exact ridge solution of readout context c on (A_c, B_c) (float64).
Learning:
  * every event: exact accumulation A_c += z z^T, B_c += z t^T on the pinned feature version (+ context choice c);
  * every event: the WORKING copy of the network takes `steps` Adam steps on incoming + replayed archive rows
    (archive = stratified reservoir; a validation slice of the archive is never used for gradient steps);
  * every `commit_every` events: candidate version = working copy; re-encode the archive, rebuild (A, B) per context
    from the archive with Horvitz-Thompson weights n_seen/held per stratum; gate = exact ridge leave-one-out loss of
    old vs candidate on the validation slice, overall and per arrival-time bin; commit or reject.
  * optional context library (k_max > 1): per-context readouts selected by an EWMA of prequential log-likelihood,
    spawn on sustained misfit (warm-started from the current readout), per-context heads on the working network.
Single thread, deterministic given the seed.
"""
from __future__ import annotations

import copy
import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg as sla

from clr.core import BaseLearner
from clr.neural_base import MLP, set_threads


class REX(BaseLearner):
    name = "rex"

    def __init__(self, in_dim, out_dim, kind="regression", hidden=(128, 128), archive=1000, lr=3e-3, steps=4,
                 seed=0, lam_x=1e-8, lam_phi=1.0, skip=True, commit_every=50, val_mod=5, gate_rel=0.10,
                 gate_bins=8, balance=True, k_max=1, spawn_ratio=4.0, spawn_patience=3, ewma=0.5,
                 gate=True, name=None):
        super().__init__()
        set_threads(1)
        self.in_dim, self.out_dim, self.kind = int(in_dim), int(out_dim), kind
        self.hidden = tuple(int(h) for h in hidden)
        self.M, self.lr, self.steps, self.seed = int(archive), float(lr), int(steps), int(seed)
        self.lam_x, self.lam_phi, self.skip = float(lam_x), float(lam_phi), bool(skip)
        self.commit_every, self.val_mod, self.gate_rel, self.gate_bins = int(commit_every), int(val_mod), \
            float(gate_rel), int(gate_bins)
        self.balance, self.k_max = bool(balance), int(k_max)
        self.spawn_ratio, self.spawn_patience, self.ewma_a = float(spawn_ratio), int(spawn_patience), float(ewma)
        self.use_gate = bool(gate)
        if name:
            self.name = name
        self.gen = torch.Generator().manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed + 7919)
        self.k_out = self.out_dim
        # working network: hidden layers shared, one output head per context (k_max heads)
        self.work = MLP(self.in_dim, self.hidden, self.k_out * self.k_max, "relu", gen=self.gen)
        self.opt = torch.optim.Adam(self.work.parameters(), lr=self.lr)
        self.dep = copy.deepcopy(self.work)          # deployed snapshot (version v); only hidden layers are used
        for p in self.dep.parameters():
            p.requires_grad_(False)
        self.version = 0
        H = self.hidden[-1]
        self.D = (self.in_dim if self.skip else 0) + H + 1
        self.reg = np.concatenate([np.full(self.in_dim if self.skip else 0, self.lam_x), np.full(H, self.lam_phi),
                                   [self.lam_x]])
        self.A = [np.zeros((self.D, self.D))]
        self.B = [np.zeros((self.D, self.k_out))]
        self.W = [np.zeros((self.D, self.k_out))]
        self.sig2 = [None]                            # running residual variance per context (prequential)
        self.n_ctx_rows = [0]
        self.dirty = [True]
        self.cur = 0
        self.ll = np.zeros(1)
        self.misfit_run = 0
        # archive (stratified reservoir)
        self.ax = np.zeros((self.M, self.in_dim), np.float32)
        self.ay = np.zeros((self.M, self.k_out), np.float32) if kind == "regression" else np.zeros(self.M, np.int64)
        self.atag = np.zeros(self.M, np.int32)        # context tag
        self.astr = np.zeros(self.M, np.int64)        # stratum
        self.aarr = np.zeros(self.M, np.int64)        # arrival index
        self.awA = np.zeros(self.M)                   # weight of this row inside the current (A, B)
        self.size = 0
        self.n_seen = {}                               # stratum -> rows seen
        self.held = {}                                 # stratum -> rows held
        self.n_rows = 0
        self.events = 0
        self.log = {"commits": 0, "rejects": 0, "spawns": 0, "gate": []}

    # ---------------------------------------------------------------------------------------------------------------
    def _feat(self, net, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            X = torch.as_tensor(np.asarray(x, np.float32))
            _, _, hs = net(X, collect=True)
            phi = hs[-1].double().numpy()
        parts = ([np.asarray(x, np.float64)] if self.skip else []) + [phi, np.ones((len(phi), 1))]
        return np.concatenate(parts, 1)

    def _targets(self, y):
        if self.kind == "classification":
            t = np.zeros((len(y), self.k_out))
            t[np.arange(len(y)), np.asarray(y, np.int64).reshape(-1)] = 1.0
            return t
        return np.asarray(y, np.float64).reshape(len(y), -1)

    def _solve(self, c):
        if self.dirty[c]:
            Areg = self.A[c] + np.diag(self.reg)
            cf = sla.cho_factor(Areg, lower=True, check_finite=False)
            self.W[c] = sla.cho_solve(cf, self.B[c], check_finite=False)
            self.dirty[c] = False
        return self.W[c]

    def _new_ctx(self, warm_from: Optional[int]):
        self.A.append(np.zeros((self.D, self.D)))
        B0 = np.zeros((self.D, self.k_out))
        if warm_from is not None:     # ridge toward the current readout: B0 = Lambda W_cur (exact prior mean)
            B0 = np.diag(self.reg) @ self._solve(warm_from)
        self.B.append(B0)
        self.W.append(np.zeros((self.D, self.k_out)))
        self.sig2.append(None)
        self.n_ctx_rows.append(0)
        self.dirty.append(True)
        self.ll = np.append(self.ll, self.ll.max() if len(self.ll) else 0.0)
        self.log["spawns"] += 1
        return len(self.A) - 1

    # ---------------------------------------------------------------------------------------------------------------
    def _choose_context(self, Z, T) -> int:
        if self.k_max <= 1:
            return 0
        K = len(self.A)
        mse = np.array([float(np.mean((Z @ self._solve(k) - T) ** 2)) for k in range(K)])
        s2 = np.array([(self.sig2[k] if self.sig2[k] is not None else np.nan) for k in range(K)])
        ref = np.nanmedian(s2) if np.isfinite(s2).any() else np.nan
        s2 = np.where(np.isfinite(s2), s2, ref if np.isfinite(ref) else max(mse.min(), 1e-6))
        s2 = np.maximum(s2, 1e-6)
        ll = -0.5 * mse / s2 - 0.5 * np.log(s2)
        self.ll = self.ewma_a * self.ll + (1 - self.ewma_a) * ll
        c = int(np.argmax(self.ll))
        # sustained misfit of the best context -> spawn (if room)
        best = int(np.argmin(mse))
        if self.n_ctx_rows[c] > 4 * len(Z) and mse[best] > self.spawn_ratio * s2[best]:
            self.misfit_run += 1
        else:
            self.misfit_run = 0
        if self.misfit_run >= self.spawn_patience and K < self.k_max:
            c = self._new_ctx(warm_from=self.cur)
            self.misfit_run = 0
            self.ll[:] = -np.inf
            self.ll[c] = 0.0
        self.cur = c
        return c

    def _stratum(self, y_row, tag) -> int:
        if self.kind == "classification" and self.balance:
            return int(y_row)
        return int(tag) if self.k_max > 1 else 0

    def _insert(self, x, y, tag):
        for i in range(len(x)):
            s = self._stratum(y[i], tag)
            self.n_seen[s] = self.n_seen.get(s, 0) + 1
            arr = self.n_rows + i
            if self.size < self.M:
                j = self.size
                self.size += 1
            else:
                q = self.M // max(1, len(self.n_seen))
                if self.held.get(s, 0) < q:          # under-quota stratum: evict from the largest stratum
                    big = max(self.held, key=lambda k: self.held[k])
                    cand = np.flatnonzero(self.astr[:self.size] == big)
                    j = int(cand[self.rng.integers(0, len(cand))])
                    self.held[big] -= 1
                else:                                 # reservoir within the stratum
                    if self.rng.random() >= self.held[s] / self.n_seen[s]:
                        continue
                    cand = np.flatnonzero(self.astr[:self.size] == s)
                    j = int(cand[self.rng.integers(0, len(cand))])
                    self.held[s] -= 1
            self.ax[j] = x[i]
            self.ay[j] = y[i]
            self.atag[j], self.astr[j], self.aarr[j], self.awA[j] = tag, s, arr, 1.0
            self.held[s] = self.held.get(s, 0) + 1

    def _train_slots(self):
        idx = np.arange(self.size)
        return idx[(self.aarr[:self.size] % self.val_mod) != 0]

    def _work_loss(self, X, Y, tags):
        out = self.work(X).view(len(X), self.k_max, self.k_out)
        out = out[torch.arange(len(X)), torch.as_tensor(tags, dtype=torch.long)]
        if self.kind == "classification":
            return F.cross_entropy(out, Y)
        return F.mse_loss(out, Y)

    # ---------------------------------------------------------------------------------------------------------------
    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float32).reshape(len(x), -1)
        T = self._targets(y)
        Z = self._feat(self.dep, x)
        c = self._choose_context(Z, T)
        # prequential residual variance of the chosen context (before the update)
        if self.n_ctx_rows[c] > 0:
            r2 = float(np.mean((Z @ self._solve(c) - T) ** 2))
            self.sig2[c] = r2 if self.sig2[c] is None else 0.9 * self.sig2[c] + 0.1 * r2
        self.A[c] += Z.T @ Z
        self.B[c] += Z.T @ T
        self.dirty[c] = True
        self.n_ctx_rows[c] += len(x)
        # working network
        Xt = torch.as_tensor(x)
        if self.kind == "classification":
            Yt = torch.as_tensor(np.asarray(y, np.int64).reshape(-1))
        else:
            Yt = torch.as_tensor(T.astype(np.float32))
        tr = self._train_slots()
        for _ in range(self.steps):
            Xb, Yb, tg = Xt, Yt, np.full(len(x), c)
            if len(tr):
                j = tr[self.rng.integers(0, len(tr), len(x))]
                Xb = torch.cat([Xt, torch.as_tensor(self.ax[j])])
                Yb = torch.cat([Yt, torch.as_tensor(self.ay[j])])
                tg = np.concatenate([tg, self.atag[j]])
            self.opt.zero_grad(set_to_none=True)
            loss = self._work_loss(Xb, Yb, tg)
            loss.backward()
            self.opt.step()
            self.train_flops += 6.0 * sum(p.numel() for p in self.work.parameters()) * len(Xb)
        yy = np.asarray(y, np.int64).reshape(-1) if self.kind == "classification" else T.astype(np.float32)
        self._insert(x, yy, c)
        self.n_rows += len(x)
        self.n_observed += len(x)
        self.events += 1
        if self.commit_every and self.events % self.commit_every == 0:
            self._try_commit()

    # ---------------------------------------------------------------------------------------------------------------
    def _loo_losses(self, Zs, Ts, A, B, w, slots_ctx):
        """Exact weighted-ridge leave-one-out squared error for rows (Zs, Ts) with weights w inside (A, B)."""
        out = np.zeros(len(Zs))
        for k in np.unique(slots_ctx):
            m = slots_ctx == k
            Areg = A[k] + np.diag(self.reg)
            cf = sla.cho_factor(Areg, lower=True, check_finite=False)
            Wk = sla.cho_solve(cf, B[k], check_finite=False)
            Z, Tm = Zs[m], Ts[m]
            G = sla.cho_solve(cf, Z.T, check_finite=False)       # A^-1 z
            h = w[m] * np.einsum("ij,ji->i", Z, G)
            p = Z @ Wk
            loo = (p - h[:, None] * Tm) / (1.0 - h)[:, None]
            out[m] = np.mean((loo - Tm) ** 2, 1)
        return out

    def _try_commit(self):
        n = self.size
        if n < 20:
            return
        X = self.ax[:n]
        T = self._targets(self.ay[:n]) if self.kind == "classification" else self.ay[:n].astype(np.float64)
        tags = self.atag[:n]
        strata = self.astr[:n]
        w_new = np.array([self.n_seen[s] / self.held[s] for s in strata])
        cand = copy.deepcopy(self.work)
        for p in cand.parameters():
            p.requires_grad_(False)
        Zc = self._feat(cand, X)
        K = len(self.A)
        Ac = [np.zeros((self.D, self.D)) for _ in range(K)]
        Bc = [np.zeros((self.D, self.k_out)) for _ in range(K)]
        for k in range(K):
            m = tags == k
            if m.any():
                Zk = Zc[m] * w_new[m, None]
                Ac[k] = Zk.T @ Zc[m]
                Bc[k] = Zk.T @ T[m]
        val = (self.aarr[:n] % self.val_mod) == 0
        accept = True
        info = {"event": self.events, "n_val": int(val.sum())}
        if self.use_gate and val.sum() >= 10:
            Zo = self._feat(self.dep, X[val])
            lo = self._loo_losses(Zo, T[val], self.A, self.B, self.awA[:n][val], tags[val])
            lc = self._loo_losses(Zc[val], T[val], Ac, Bc, w_new[val], tags[val])
            arr = self.aarr[:n][val]
            order = np.argsort(arr, kind="stable")
            bins = np.array_split(order, min(self.gate_bins, len(order)))
            worst = max((lc[b].mean() - lo[b].mean()) / max(lo[b].mean(), 1e-12) for b in bins if len(b))
            info.update(old=float(lo.mean()), cand=float(lc.mean()), worst_bin_rel=float(worst))
            accept = lc.mean() <= lo.mean() and worst <= self.gate_rel
        info["accept"] = bool(accept)
        self.log["gate"].append(info)
        if accept:
            self.dep = cand
            self.A, self.B = Ac, Bc
            self.dirty = [True] * K
            self.awA[:n] = w_new
            self.version += 1
            self.log["commits"] += 1
        else:
            self.log["rejects"] += 1

    # ---------------------------------------------------------------------------------------------------------------
    def predict(self, x, task_id=None):
        Z = self._feat(self.dep, np.asarray(x, np.float32).reshape(len(x), -1))
        return Z @ self._solve(self.cur)

    def state_dict(self):
        return {"work": {k: v.numpy().copy() for k, v in self.work.state_dict().items()},
                "dep": {k: v.numpy().copy() for k, v in self.dep.state_dict().items()},
                "A": self.A, "B": self.B, "W": self.W, "archive": [self.ax, self.ay, self.atag, self.astr, self.aarr,
                                                                     self.awA]}

    def load_state_dict(self, sd):  # pragma: no cover (not used by the feasibility checks)
        raise NotImplementedError

    def persistent_bytes(self) -> int:
        P = sum(p.numel() for p in self.work.parameters())
        net = 4 * P * 4                                  # working (fp32) + Adam m, v + deployed snapshot
        K = len(self.A)
        stats = K * 8 * (self.D * (self.D + 1) // 2 + 2 * self.D * self.k_out)   # A (triangle), B, W
        row = 4 * self.in_dim + (4 * self.k_out if self.kind == "regression" else 8) + 4 + 8 + 8 + 8
        return int(net + stats + self.M * row)

    def resources(self):
        P = sum(p.numel() for p in self.work.parameters())
        return {"n_params_total": int(P), "persistent_bytes": self.persistent_bytes(), "stored_samples": int(self.size),
                "train_flops": float(self.train_flops), "version": self.version, "contexts": len(self.A),
                "commits": self.log["commits"], "rejects": self.log["rejects"], "spawns": self.log["spawns"]}
