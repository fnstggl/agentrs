"""REX full-design prototype for the post-registration feasibility checks (DESIGN.md §1, §3). NOT library code.

Differences from checks/rex.py (check A's version): fixed random features psi (width R = H), block ridge prior
Lambda = diag(lam_x [x], lam_phi [psi], lam_phi [phi], lam_x [1]), the §3 byte rule (`from_budget`), working-copy
rollback after 10 consecutive gate rejections, and the REX-C context detector of DESIGN.md §1.3 step 2
(prequential local-vs-cumulative CUSUM, spawn with exact retraction of the change-point rows, re-activation).
Single thread; deterministic given the seed.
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

RNG_BYTES = 5400  # torch generator state (5,056 B) + numpy PCG64 + counters (DESIGN.md §3 "F")


def _model_bytes(d, k, H, K=1, psi=True, skip=True):
    R = H if psi else 0
    D = (d if skip else 0) + R + H + 1
    Pw = (d + 1) * H + (H + 1) * H + K * (H + 1) * k
    Ph = (d + 1) * H + (H + 1) * H
    ro = 4 * D * (D + 1) + 16 * D * k + 64
    return 12 * Pw + 4 * Ph + 8 * (d + 1) * R + K * ro + RNG_BYTES, ro


def budget_rule(d, k, B, mode="rex0", classification=False):
    """DESIGN.md §3 configuration rule. Returns dict(H, psi, skip, K_max, M) or None (excluded)."""
    row = 4 * d + (8 if classification else 4 * k) + 2 + 8 + 8
    choice = None
    for H in (256, 128, 64, 32, 16, 8):
        mb, ro = _model_bytes(d, k, H)
        if mb <= 0.4 * B:
            choice = dict(H=H, psi=True, skip=True)
            break
    if choice is None:
        mb, ro = _model_bytes(d, k, 8, psi=False, skip=False)
        choice = dict(H=8, psi=False, skip=False)
        if B - mb < 32 * row:
            return None
    K = 1
    if mode == "rexc":
        K = int(min(8, 1 + max(0, (0.5 * B - mb) // ro)))
    tot = _model_bytes(d, k, choice["H"], K, choice["psi"], choice["skip"])[0]
    M = int((B - tot) // row)
    if M < 32:
        return None
    return {**choice, "K_max": K, "M": M, "model_bytes": tot}


class REX2(BaseLearner):
    name = "rex2"

    def __init__(self, in_dim, out_dim, kind="regression", H=64, psi=True, skip=True, M=1000, K_max=1, lr=3e-3,
                 steps=4, seed=0, lam_x=1e-8, lam_phi=0.1, commit_every=50, val_mod=5, gate_rel=0.10, gate_bins=8,
                 balance=True, gate=True, w=4, kappa=0.5, h=5.0, max_rejects=10, name=None):
        super().__init__()
        set_threads(1)
        self.in_dim, self.k_out, self.kind = int(in_dim), int(out_dim), kind
        self.H, self.R = int(H), (int(H) if psi else 0)
        self.skip = bool(skip)
        self.M, self.K_max, self.lr, self.steps, self.seed = int(M), int(K_max), float(lr), int(steps), int(seed)
        self.lam_x, self.lam_phi = float(lam_x), float(lam_phi)
        self.commit_every, self.val_mod, self.gate_rel, self.gate_bins = int(commit_every), int(val_mod), \
            float(gate_rel), int(gate_bins)
        self.balance, self.use_gate, self.w, self.kappa, self.h = bool(balance), bool(gate), int(w), float(kappa), \
            float(h)
        self.max_rejects = int(max_rejects)
        if name:
            self.name = name
        self.gen = torch.Generator().manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed + 7919)
        prng = np.random.default_rng(self.seed + 104729)
        self.psiW = prng.standard_normal((self.in_dim, self.R)) / math.sqrt(self.in_dim)
        self.psib = prng.standard_normal(self.R) * 0.5
        self.work = MLP(self.in_dim, (self.H, self.H), self.k_out * self.K_max, "relu", gen=self.gen)
        self.opt = torch.optim.Adam(self.work.parameters(), lr=self.lr)
        self.dep = self._snapshot(self.work)
        self.version = 0
        self.D = (self.in_dim if self.skip else 0) + self.R + self.H + 1
        self.reg = np.concatenate([np.full(self.in_dim if self.skip else 0, self.lam_x),
                                   np.full(self.R + self.H, self.lam_phi), [self.lam_x]])
        self.Lam = np.diag(self.reg)
        self.ctx = []
        self._new_ctx(None)
        self.cur = 0
        self.S = 0.0
        self.run_start = None
        self.react_count = {}
        self.window = []                               # [(event_idx, Z, T)] of the current context
        # archive
        self.ax = np.zeros((self.M, self.in_dim), np.float32)
        self.ay = np.zeros((self.M, self.k_out), np.float32) if kind == "regression" else np.zeros(self.M, np.int64)
        self.atag = np.zeros(self.M, np.int32)
        self.astr = np.zeros(self.M, np.int64)
        self.aarr = np.zeros(self.M, np.int64)
        self.awA = np.zeros(self.M)
        self.aev = np.zeros(self.M, np.int64)          # event index of the row (for retraction re-tagging)
        self.size = 0
        self.n_seen, self.held = {}, {}
        self.n_rows = 0
        self.events = 0
        self.rejects_in_row = 0
        self.log = {"commits": 0, "rejects": 0, "rollbacks": 0, "spawns": 0, "reactivations": 0, "evict_blocked": 0,
                    "gate": [], "switch_events": [], "max_cond": 0.0}

    # ------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _snapshot(net):
        s = copy.deepcopy(net)
        for p in s.parameters():
            p.requires_grad_(False)
        return s

    def _feat(self, net, x):
        x = np.asarray(x, np.float32).reshape(len(x), -1)
        with torch.no_grad():
            _, _, hs = net(torch.as_tensor(x), collect=True)
            phi = hs[-1].double().numpy()
        x64 = x.astype(np.float64)
        parts = [x64] if self.skip else []
        if self.R:
            parts.append(np.maximum(0.0, x64 @ self.psiW + self.psib))
        parts += [phi, np.ones((len(x), 1))]
        return np.concatenate(parts, 1)

    def _targets(self, y):
        if self.kind == "classification":
            t = np.zeros((len(y), self.k_out))
            t[np.arange(len(y)), np.asarray(y, np.int64).reshape(-1)] = 1.0
            return t
        return np.asarray(y, np.float64).reshape(len(y), -1)

    def _new_ctx(self, warm_W):
        B0 = np.zeros((self.D, self.k_out)) if warm_W is None else self.Lam @ warm_W
        self.ctx.append({"A": np.zeros((self.D, self.D)), "B": B0, "W": None, "dirty": True, "sig2": None,
                         "rows": 0, "last": self.events if hasattr(self, "events") else 0})
        return len(self.ctx) - 1

    def _solve(self, c):
        C = self.ctx[c]
        if C["dirty"] or C["W"] is None:
            Areg = C["A"] + self.Lam
            cf = sla.cho_factor(Areg, lower=True, check_finite=False)
            C["W"] = sla.cho_solve(cf, C["B"], check_finite=False)
            C["dirty"] = False
        return C["W"]

    # ------------------------------------------------------------------------------------------------------------
    def _ll(self, c, Z, T):
        C = self.ctx[c]
        s2 = max(C["sig2"] if C["sig2"] is not None else 1.0, 1e-8)
        r = ((Z @ self._solve(c) - T) ** 2).sum()
        return -0.5 * r / s2 - 0.5 * len(Z) * T.shape[1] * math.log(s2), r / T.size

    def _context_step(self, Z, T) -> int:
        """REX-C detector (DESIGN.md §1.3 step 2). Returns the context that receives this event."""
        if self.K_max <= 1:
            return 0
        c = self.cur
        if self.ctx[c]["rows"] < 4 * len(Z):           # let a fresh context accumulate before testing it
            return c
        ll = {k: self._ll(k, Z, T)[0] for k in range(len(self.ctx))}
        # re-activation of an old context
        best_other = max((k for k in ll if k != c), key=lambda k: ll[k], default=None)
        if best_other is not None and ll[best_other] - ll[c] > self.kappa * len(Z):
            self.react_count[best_other] = self.react_count.get(best_other, 0) + 1
            if self.react_count[best_other] >= 2:
                self.react_count = {}
                self.log["reactivations"] += 1
                self.log["switch_events"].append(("react", self.events, best_other))
                self._switch(best_other)
                return best_other
        else:
            self.react_count = {}
        # local-vs-cumulative CUSUM on the current context
        if len(self.window) >= 2:
            Zw = np.concatenate([z for _, z, _ in self.window])
            Tw = np.concatenate([t for _, _, t in self.window])
            Wc = self._solve(c)
            Aloc = self.Lam + Zw.T @ Zw
            Bloc = self.Lam @ Wc + Zw.T @ Tw
            Wloc = sla.cho_solve(sla.cho_factor(Aloc, lower=True, check_finite=False), Bloc, check_finite=False)
            s2 = max(self.ctx[c]["sig2"] or 1.0, 1e-8)
            llr = (((Z @ Wc - T) ** 2).sum() - ((Z @ Wloc - T) ** 2).sum()) / (2 * s2)
            prevS = self.S
            self.S = max(0.0, self.S + llr - self.kappa * len(Z))
            if prevS == 0.0 and self.S > 0.0:
                self.run_start = self.events
            if self.S > self.h * len(Z) and len(self.ctx) < self.K_max:
                return self._spawn(Wc)
            if self.S > self.h * len(Z):
                self.log["evict_blocked"] += 1
                self.S = 0.0
        return c

    def _switch(self, k):
        self.cur = k
        self.S, self.run_start, self.window = 0.0, None, []

    def _spawn(self, Wc):
        old = self.cur
        k = self._new_ctx(Wc)
        C, O = self.ctx[k], self.ctx[old]
        C["sig2"] = O["sig2"]
        start = self.run_start if self.run_start is not None else self.events
        moved = [(e, z, t) for e, z, t in self.window if e >= start]
        for e, z, t in moved:                          # exact retraction from the old context
            O["A"] -= z.T @ z
            O["B"] -= z.T @ t
            O["rows"] -= len(z)
            C["A"] += z.T @ z
            C["B"] += z.T @ t
            C["rows"] += len(z)
        O["dirty"] = C["dirty"] = True
        moved_ev = {e for e, _, _ in moved}
        if moved_ev:
            m = np.isin(self.aev[:self.size], list(moved_ev)) & (self.atag[:self.size] == old)
            for j in np.flatnonzero(m):
                self._retag(j, k)
        self.log["spawns"] += 1
        self.log["switch_events"].append(("spawn", self.events, k))
        self._switch(k)
        self.window = moved
        return k

    def _retag(self, j, k):
        s_old = int(self.astr[j])
        self.held[s_old] -= 1
        self.n_seen[s_old] -= 1
        self.atag[j] = k
        s_new = self._stratum(self.ay[j], k)
        self.astr[j] = s_new
        self.held[s_new] = self.held.get(s_new, 0) + 1
        self.n_seen[s_new] = self.n_seen.get(s_new, 0) + 1

    # ------------------------------------------------------------------------------------------------------------
    def _stratum(self, y_row, tag) -> int:
        lab = int(np.asarray(y_row).reshape(-1)[0]) if (self.kind == "classification" and self.balance) else 0
        return lab * 64 + int(tag)

    def _insert(self, x, y, tag):
        for i in range(len(x)):
            s = self._stratum(y[i], tag)
            self.n_seen[s] = self.n_seen.get(s, 0) + 1
            if self.size < self.M:
                j = self.size
                self.size += 1
            else:
                q = self.M // max(1, len(self.n_seen))
                if self.held.get(s, 0) < q:
                    big = max(self.held, key=lambda kk: self.held[kk])
                    cand = np.flatnonzero(self.astr[:self.size] == big)
                    j = int(cand[self.rng.integers(0, len(cand))])
                    self.held[big] -= 1
                else:
                    if self.rng.random() >= self.held[s] / self.n_seen[s]:
                        continue
                    cand = np.flatnonzero(self.astr[:self.size] == s)
                    j = int(cand[self.rng.integers(0, len(cand))])
                    self.held[s] -= 1
            self.ax[j] = x[i]
            self.ay[j] = y[i]
            self.atag[j], self.astr[j], self.aarr[j], self.awA[j], self.aev[j] = tag, s, self.n_rows + i, 1.0, \
                self.events
            self.held[s] = self.held.get(s, 0) + 1

    def _work_loss(self, X, Y, tags):
        out = self.work(X).view(len(X), self.K_max, self.k_out)
        out = out[torch.arange(len(X)), torch.as_tensor(tags, dtype=torch.long)]
        return F.cross_entropy(out, Y) if self.kind == "classification" else F.mse_loss(out, Y)

    # ------------------------------------------------------------------------------------------------------------
    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float32).reshape(len(x), -1)
        T = self._targets(y)
        Z = self._feat(self.dep, x)
        c = self._context_step(Z, T)
        C = self.ctx[c]
        if C["rows"] > 0:
            r2 = float(np.mean((Z @ self._solve(c) - T) ** 2))
            C["sig2"] = r2 if C["sig2"] is None else 0.9 * C["sig2"] + 0.1 * r2
        C["A"] += Z.T @ Z
        C["B"] += Z.T @ T
        C["dirty"] = True
        C["rows"] += len(x)
        C["last"] = self.events
        if self.K_max > 1:
            self.window.append((self.events, Z, T))
            self.window = self.window[-self.w:]
        Xt = torch.as_tensor(x)
        Yt = torch.as_tensor(np.asarray(y, np.int64).reshape(-1)) if self.kind == "classification" else \
            torch.as_tensor(T.astype(np.float32))
        idx = np.arange(self.size)
        tr = idx[(self.aarr[:self.size] % self.val_mod) != 0]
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

    # ------------------------------------------------------------------------------------------------------------
    def _loo(self, Zs, Ts, As, Bs, w, tags):
        out = np.zeros(len(Zs))
        for k in np.unique(tags):
            m = tags == k
            Areg = As[k] + self.Lam
            cf = sla.cho_factor(Areg, lower=True, check_finite=False)
            Wk = sla.cho_solve(cf, Bs[k], check_finite=False)
            G = sla.cho_solve(cf, Zs[m].T, check_finite=False)
            h = np.clip(w[m] * np.einsum("ij,ji->i", Zs[m], G), 0.0, 1.0 - 1e-9)
            loo = (Zs[m] @ Wk - h[:, None] * Ts[m]) / (1.0 - h)[:, None]
            out[m] = np.mean((loo - Ts[m]) ** 2, 1)
        return out

    def _try_commit(self):
        n = self.size
        if n < 20:
            return
        X = self.ax[:n]
        T = self._targets(self.ay[:n]) if self.kind == "classification" else self.ay[:n].astype(np.float64)
        tags, strata = self.atag[:n], self.astr[:n]
        w_new = np.array([self.n_seen[s] / self.held[s] for s in strata])
        cand = self._snapshot(self.work)
        Zc = self._feat(cand, X)
        K = len(self.ctx)
        Ac = [np.zeros((self.D, self.D)) for _ in range(K)]
        Bc = [np.zeros((self.D, self.k_out)) for _ in range(K)]
        for k in range(K):
            m = tags == k
            if m.any():
                Zk = Zc[m] * w_new[m, None]
                Ac[k], Bc[k] = Zk.T @ Zc[m], Zk.T @ T[m]
        val = (self.aarr[:n] % self.val_mod) == 0
        accept, info = True, {"event": self.events, "n_val": int(val.sum())}
        if self.use_gate and val.sum() >= 10:
            Zo = self._feat(self.dep, X[val])
            lo = self._loo(Zo, T[val], [C["A"] for C in self.ctx], [C["B"] for C in self.ctx], self.awA[:n][val],
                           tags[val])
            lc = self._loo(Zc[val], T[val], Ac, Bc, w_new[val], tags[val])
            order = np.argsort(self.aarr[:n][val], kind="stable")
            bins = [b for b in np.array_split(order, min(self.gate_bins, len(order))) if len(b)]
            worst = max((lc[b].mean() - lo[b].mean()) / max(lo[b].mean(), 1e-12) for b in bins)
            info.update(old=float(lo.mean()), cand=float(lc.mean()), worst_bin_rel=float(worst))
            accept = bool(lc.mean() <= lo.mean() and worst <= self.gate_rel)
        info["accept"] = accept
        self.log["gate"].append(info)
        if accept:
            self.dep = cand
            for k in range(K):
                self.ctx[k]["A"], self.ctx[k]["B"], self.ctx[k]["dirty"] = Ac[k], Bc[k], True
            self.awA[:n] = w_new
            self.window = []
            self.S, self.run_start = 0.0, None
            self.version += 1
            self.log["commits"] += 1
            self.rejects_in_row = 0
        else:
            self.log["rejects"] += 1
            self.rejects_in_row += 1
            if self.rejects_in_row >= self.max_rejects:      # roll the working copy back, optimiser state included
                self.work.load_state_dict(self.dep.state_dict(), strict=False)
                for p in self.work.parameters():
                    p.requires_grad_(True)
                self.opt = torch.optim.Adam(self.work.parameters(), lr=self.lr)
                self.rejects_in_row = 0
                self.log["rollbacks"] += 1
        for C in self.ctx:
            if C["W"] is not None:
                pass
        try:
            self.log["max_cond"] = max(self.log["max_cond"],
                                       float(np.linalg.cond(self.ctx[self.cur]["A"] + self.Lam)))
        except Exception:
            pass

    # ------------------------------------------------------------------------------------------------------------
    def predict(self, x, task_id=None):
        return self._feat(self.dep, x) @ self._solve(self.cur)

    def persistent_bytes(self):
        d, k, H, R = self.in_dim, self.k_out, self.H, self.R
        Pw = sum(p.numel() for p in self.work.parameters())
        Ph = (d + 1) * H + (H + 1) * H
        ro = 4 * self.D * (self.D + 1) + 16 * self.D * k + 64
        row = 4 * d + (8 if self.kind == "classification" else 4 * k) + 2 + 8 + 8
        return int(12 * Pw + 4 * Ph + 8 * (d + 1) * R + len(self.ctx) * ro + RNG_BYTES + self.M * row)

    def resources(self):
        return {"n_params_total": int(sum(p.numel() for p in self.work.parameters())),
                "persistent_bytes": self.persistent_bytes(), "stored_samples": int(self.size),
                "train_flops": float(self.train_flops), "version": self.version, "contexts": len(self.ctx),
                "commits": self.log["commits"], "rejects": self.log["rejects"], "rollbacks": self.log["rollbacks"],
                "spawns": self.log["spawns"], "reactivations": self.log["reactivations"],
                "evict_blocked": self.log["evict_blocked"], "max_cond": self.log["max_cond"]}

    def state_dict(self):
        return {"work": {k: v.numpy().copy() for k, v in self.work.state_dict().items()},
                "dep": {k: v.numpy().copy() for k, v in self.dep.state_dict().items()},
                "ctx": [{kk: vv for kk, vv in C.items()} for C in self.ctx]}

    def load_state_dict(self, sd):  # pragma: no cover
        raise NotImplementedError


def from_budget(in_dim, out_dim, kind, budget, mode="rex0", **kw):
    cfg = budget_rule(in_dim, out_dim, budget, mode, kind == "classification")
    if cfg is None:
        return None
    return REX2(in_dim, out_dim, kind, H=cfg["H"], psi=cfg["psi"], skip=cfg["skip"], M=cfg["M"],
                K_max=cfg["K_max"], **kw)
