"""Constrained nonlinear learning with transactional, projected updates (DIRECTIVE Part 5 §18, Component F; RES-F).

Network: an MLP of linear *sites* with absorbed biases, hb_{l-1} = [h_{l-1}; 1], a_l = W_l hb_{l-1}, h_l = relu(a_l)
(last site linear). Parameter groups (declared per site / unit):

  protected   sites that never change (write mask all-false; any committed change is a violation -> rollback);
  shared      sites updated by projected optimiser steps (null space of the protected site inputs);
  renewable   silent-growth ReLU units appended at protection time (THEORY-R2 §7.6): incoming weights random, bias set so
              the unit is EXACTLY zero (relu of a negative number) on every protected input, outgoing weights 0; they
              add exploratory capacity without touching protected outputs; dormant renewable units may be re-drawn
              (still silent on protected inputs);
  sparse      slot (axis-aligned) protection of a site: columns read by protected inputs are frozen (bitwise exact);
  routing     a site whose output feeds an argmax decision; validation additionally requires the protected argmax
              decisions to be unchanged (margin certificate, R2-PROT H3 O2).
  head        the last site; either a shared site updated by the projected optimiser, or a CLOSED-FORM ADMISSIBLE step:
              Delta = R^T (G G^T + lam I)^{-1} G with G = H (I - Q Q^T), R = Y - H W^T, which satisfies Delta Q = 0
              exactly in exact arithmetic (H, Y: the current segment's head inputs and targets).

Transactional step (the §18 pseudocode with correct optimiser semantics):
  snapshot (weights, Adam moments m/v and step t, EMA copy, torch + numpy RNG state)
  -> real optimiser proposal (Adam, decoupled weight decay inside the projection)
  -> projection mode: "none" | "grad" (raw gradient before the moments) | "disp" (committed displacement) | "both"
  -> candidate -> validate (finite; protected-output drift <= tol relative; protected argmax unchanged; protected
     sites bitwise unchanged) -> commit, or FULL rollback of every snapshotted item.
Moment handling at a constraint change (Q-IMPLN-1 / Q-B-2): "carry" (keep m, v), "reset" (zero m, v, t),
"project" (project m onto the new null space, keep v).

Monitors (§18): per-site nullity and protected spectrum, gradient energy removed by the projection, proposed vs
committed displacement norm (feasible update magnitude), batch loss before/after (new-task fit), protected drift
(max relative deviation, bitwise flag), rollbacks, growth. Plasticity is measured by the evaluator.

This is exact FINITE-SAMPLE protection (the protected set only), tolerance-exact in float64 (dense projection) —
never a task-level guarantee (FORGETTING_TAXONOMY §4.3 (iv)).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch

from ..core import BaseLearner

DT = torch.float64


class SiteProtector:
    """Protected input structure of one linear site (inputs include the bias coordinate)."""

    def __init__(self, dim: int, mode: str = "exact", tol: float = 1e-10):
        self.dim, self.mode, self.tol = dim, mode, tol
        self.Q = torch.zeros(dim, 0, dtype=DT)
        self.frozen = torch.zeros(dim, dtype=torch.bool)
        self.gram = torch.zeros(dim, dim, dtype=DT)            # protected input Gram (spectrum monitor)

    def grow(self, extra: int) -> None:
        """Append `extra` input coordinates (silent units of the previous site, inserted before the bias)."""
        if extra <= 0:
            return
        d0 = self.dim
        Q = torch.zeros(d0 + extra, self.Q.shape[1], dtype=DT)
        Q[:d0 - 1] = self.Q[:d0 - 1]
        Q[-1] = self.Q[-1]
        self.Q = Q
        f = torch.zeros(d0 + extra, dtype=torch.bool)
        f[:d0 - 1] = self.frozen[:d0 - 1]
        f[-1] = self.frozen[-1]
        self.frozen = f
        g = torch.zeros(d0 + extra, d0 + extra, dtype=DT)
        idx = list(range(d0 - 1)) + [d0 + extra - 1]
        g[np.ix_(idx, idx)] = self.gram
        self.gram = g
        self.dim = d0 + extra

    def add(self, H: torch.Tensor) -> int:
        H = H.detach().to(DT)
        self.gram += H.T @ H
        if self.mode == "slot":
            before = int(self.frozen.sum())
            self.frozen |= (H != 0).any(0)
            return int(self.frozen.sum()) - before
        Q = self.Q
        R = H - (H @ Q) @ Q.T
        R = R - (R @ Q) @ Q.T
        if R.shape[0] == 0:
            return 0
        _, s, Vt = torch.linalg.svd(R, full_matrices=False)
        ref = max(float(torch.linalg.norm(H, dim=1).max()), 1e-300)
        k = int((s > self.tol * ref).sum())
        if k == 0:
            return 0
        V = Vt[:k].T
        if Q.shape[1]:
            V = V - Q @ (Q.T @ V)
        V, _ = torch.linalg.qr(V)
        self.Q = torch.cat([Q, V], 1)
        return k

    def project(self, M: torch.Tensor) -> torch.Tensor:
        """Right-project (out, dim) onto the protected null space."""
        if self.mode == "slot":
            return M * (~self.frozen).to(M.dtype)
        if self.Q.shape[1] == 0:
            return M
        return M - (M @ self.Q) @ self.Q.T

    def rank(self) -> int:
        return int(self.frozen.sum()) if self.mode == "slot" else int(self.Q.shape[1])

    def nullity(self) -> int:
        return self.dim - self.rank()

    def spectrum(self) -> dict:
        ev = torch.linalg.eigvalsh(self.gram).clamp(min=0).numpy()[::-1]
        nz = ev[ev > 1e-12 * max(ev[0], 1e-300)] if ev.size and ev[0] > 0 else np.zeros(0)
        if not nz.size:
            return {"n": 0}
        p = nz / nz.sum()
        return {"n": int(nz.size), "max": float(nz[0]), "min": float(nz[-1]), "cond": float(nz[0] / nz[-1]),
                "eff_rank": float(np.exp(-(p * np.log(p)).sum()))}

    def state(self) -> dict:
        return {"mode": self.mode, "tol": self.tol, "dim": self.dim, "Q": self.Q.numpy().copy(),
                "frozen": self.frozen.numpy().copy(), "gram": self.gram.numpy().copy()}

    @staticmethod
    def from_state(sd: dict) -> "SiteProtector":
        p = SiteProtector(int(sd["dim"]), sd["mode"], float(sd["tol"]))
        p.Q = torch.as_tensor(np.array(sd["Q"]), dtype=DT)
        p.frozen = torch.as_tensor(np.array(sd["frozen"]), dtype=torch.bool)
        p.gram = torch.as_tensor(np.array(sd["gram"]), dtype=DT)
        return p


class TransactionalLearner(BaseLearner):
    """clr.core.Learner with protected / shared / renewable / sparse / routing parameter groups and transactional,
    projected updates. Boundary-aware only if the run's Setting calls end_task (protection is committed there);
    task_id is never used."""

    def __init__(self, in_dim: int, out_dim: int, kind: str = "regression", hidden: Sequence[int] = (256, 256),
                 proj: str = "both", lr: float = 1e-3, wd: float = 0.0, beta1: float = 0.9, beta2: float = 0.999,
                 eps: float = 1e-8, steps: int = 4, batch: int = 32, protect_n: int = 16,
                 protect_rule: str = "segment_first", head_mode: str = "adam", cf_lam: float = 1e-3,
                 moments: str = "reset", validate: bool = True, tol: float = 1e-9, grow: int = 0,
                 sparse_sites: Sequence[int] = (), protected_sites: Sequence[int] = (), routing_site: int = -1,
                 ema: float = 0.0, seed: int = 0, name: Optional[str] = None, n_classes: int = 0,
                 train_on: str = "segment"):
        super().__init__()
        if proj not in ("none", "grad", "disp", "both"):
            raise ValueError(proj)
        if head_mode not in ("adam", "closed_form", "frozen_trunk_cf"):
            raise ValueError(head_mode)
        if moments not in ("carry", "reset", "project"):
            raise ValueError(moments)
        self.cfg = dict(in_dim=int(in_dim), out_dim=int(out_dim), kind=kind, hidden=[int(h) for h in hidden],
                        proj=proj, lr=lr, wd=wd, beta1=beta1, beta2=beta2, eps=eps, steps=int(steps),
                        batch=int(batch), protect_n=int(protect_n), protect_rule=protect_rule, head_mode=head_mode,
                        cf_lam=cf_lam, moments=moments, validate=bool(validate), tol=tol, grow=int(grow),
                        sparse_sites=list(sparse_sites), protected_sites=list(protected_sites),
                        routing_site=int(routing_site), ema=ema, seed=int(seed), n_classes=int(n_classes),
                        train_on=train_on)
        self.name = name or f"txn[{proj},{head_mode}]"
        self.classification = kind == "classification"
        self.gen = torch.Generator().manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed) + 7)
        dims = [int(in_dim)] + [int(h) for h in hidden] + [int(out_dim)]
        self.W = []
        for di, do in zip(dims[:-1], dims[1:]):
            w = torch.randn(do, di + 1, generator=self.gen, dtype=DT) * math.sqrt(2.0 / di)
            w[:, -1] = 0.0
            self.W.append(w)
        if head_mode in ("closed_form", "frozen_trunk_cf"):
            self.W[-1].zero_()
        self.prot = [SiteProtector(w.shape[1], "slot" if l in self.cfg["sparse_sites"] else "exact")
                     for l, w in enumerate(self.W)]
        self.m = [torch.zeros_like(w) for w in self.W]
        self.v = [torch.zeros_like(w) for w in self.W]
        self.t = 0
        self.W_ema = [w.clone() for w in self.W] if ema else None
        self.prot_ema = [SiteProtector(w.shape[1]) for w in self.W] if ema else None
        self.renew = [np.zeros(w.shape[0], bool) for w in self.W[:-1]]     # renewable (silent-growth) units per layer
        self.anchors_x = np.zeros((0, int(in_dim)))
        self.anchor_out = np.zeros((0, int(out_dim)))
        self.anchor_banks: list = []          # one immutable bank per protect() call: {"x", "out"} (integrity units)
        self.seg_x: list = []
        self.seg_y: list = []
        self.mon = self._blank_mon()
        self.history: list = []
        self.n_rollbacks = 0
        self.n_commits = 0

    # ------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _blank_mon() -> dict:
        return {"steps": 0, "rollbacks": 0, "g2": {}, "g2_kept": {}, "d2_prop": {}, "d2_comm": {},
                "loss_before": 0.0, "loss_after": 0.0, "drift_max": 0.0, "n_loss": 0}

    def _trainable_sites(self) -> list:
        L = len(self.W)
        sites = [l for l in range(L) if l not in self.cfg["protected_sites"]]
        if self.cfg["head_mode"] in ("closed_form", "frozen_trunk_cf"):
            sites = [l for l in sites if l != L - 1]
        if self.cfg["head_mode"] == "frozen_trunk_cf":
            sites = []
        return sites

    def forward(self, x, W=None, return_inputs: bool = False):
        W = self.W if W is None else W
        h = torch.as_tensor(np.asarray(x, np.float64), dtype=DT) if not torch.is_tensor(x) else x
        ins = []
        for l, w in enumerate(W):
            hb = torch.cat([h, torch.ones(h.shape[0], 1, dtype=DT)], 1)
            ins.append(hb)
            a = hb @ w.T
            h = torch.relu(a) if l < len(W) - 1 else a
        return (h, ins) if return_inputs else h

    def _loss(self, out, y):
        if self.classification:
            return torch.nn.functional.cross_entropy(out, torch.as_tensor(np.asarray(y)).long())
        yt = torch.as_tensor(np.asarray(y, np.float64), dtype=DT).reshape(out.shape)
        return ((out - yt) ** 2).mean()

    # ------------------------------------------------------------------------------------------------------------
    def _snapshot(self) -> dict:
        return {"W": [w.clone() for w in self.W], "m": [a.clone() for a in self.m], "v": [a.clone() for a in self.v],
                "t": self.t, "ema": None if self.W_ema is None else [w.clone() for w in self.W_ema],
                "gen": self.gen.get_state().clone(), "rng": self.rng.bit_generator.state}

    def _restore(self, s: dict) -> None:
        self.W = [w.clone() for w in s["W"]]
        self.m = [a.clone() for a in s["m"]]
        self.v = [a.clone() for a in s["v"]]
        self.t = s["t"]
        self.W_ema = None if s["ema"] is None else [w.clone() for w in s["ema"]]
        self.gen.set_state(s["gen"])
        self.rng.bit_generator.state = s["rng"]

    def _anchor_check(self, W) -> tuple:
        """(ok, max relative drift, argmax unchanged) of the protected outputs under weights W."""
        if not len(self.anchors_x):
            return True, 0.0, True
        with torch.no_grad():
            out = self.forward(self.anchors_x, W).numpy()
        ref = self.anchor_out
        scale = max(float(np.abs(ref).max()), 1e-12)
        dev = float(np.abs(out - ref).max()) / scale
        arg_ok = True
        if self.classification or self.cfg["routing_site"] >= 0:
            arg_ok = bool((out.argmax(1) == ref.argmax(1)).all())
        finite = bool(np.isfinite(out).all())
        return (finite and dev <= self.cfg["tol"] and arg_ok), dev, arg_ok

    def _txn_step(self, xb, yb) -> bool:
        c = self.cfg
        sites = self._trainable_sites()
        if not sites:
            return True
        snap = self._snapshot()
        Wt = [w.clone().requires_grad_(l in sites) for l, w in enumerate(self.W)]
        out = self.forward(xb, Wt)
        loss = self._loss(out, yb)
        loss.backward()
        self.t += 1
        mon = self.mon
        cand = [w.detach().clone() for w in Wt]
        with torch.no_grad():
            for l in sites:
                g_raw = Wt[l].grad.detach()
                P = self.prot[l]
                g = P.project(g_raw) if c["proj"] in ("grad", "both") else g_raw
                gk = P.project(g_raw)
                mon["g2"][l] = mon["g2"].get(l, 0.0) + float((g_raw * g_raw).sum())
                mon["g2_kept"][l] = mon["g2_kept"].get(l, 0.0) + float((gk * gk).sum())
                self.m[l].mul_(c["beta1"]).add_((1 - c["beta1"]) * g)
                self.v[l].mul_(c["beta2"]).add_((1 - c["beta2"]) * g * g)
                mh = self.m[l] / (1 - c["beta1"] ** self.t)
                vh = self.v[l] / (1 - c["beta2"] ** self.t)
                d = -c["lr"] * mh / (vh.sqrt() + c["eps"])
                if c["wd"]:
                    d = d - c["lr"] * c["wd"] * self.W[l]           # decoupled decay is a write path: projected below
                mon["d2_prop"][l] = mon["d2_prop"].get(l, 0.0) + float((d * d).sum())
                if c["proj"] in ("disp", "both"):
                    d = P.project(d)
                mon["d2_comm"][l] = mon["d2_comm"].get(l, 0.0) + float((d * d).sum())
                cand[l] = self.W[l] + d
        ok, dev, _ = self._anchor_check(cand) if c["validate"] else (True, None, True)
        if c["validate"]:
            for l in c["protected_sites"]:
                if not torch.equal(cand[l], snap["W"][l]):
                    ok = False
        mon["steps"] += 1
        if not ok:
            self._restore(snap)
            mon["rollbacks"] += 1
            self.n_rollbacks += 1
            return False
        with torch.no_grad():
            mon["loss_before"] += float(loss)
            mon["loss_after"] += float(self._loss(self.forward(xb, cand), yb))
            mon["n_loss"] += 1
        if dev is not None:
            mon["drift_max"] = max(mon["drift_max"], dev)
        self.W = cand
        if self.W_ema is not None:                                     # a second write path, projected separately
            b = c["ema"]
            for l in range(len(self.W)):
                inc = (1 - b) * (self.W[l] - self.W_ema[l])
                self.W_ema[l] = self.W_ema[l] + self.prot_ema[l].project(inc)
        self.n_commits += 1
        return True

    def _closed_form_head(self) -> bool:
        """Closed-form admissible head step on the current segment (Delta Q = 0)."""
        if not self.seg_x:
            return True
        X = np.concatenate(self.seg_x)
        Y = np.concatenate(self.seg_y)
        with torch.no_grad():
            _, ins = self.forward(X, return_inputs=True)
            H = ins[-1]
            W = self.W[-1]
            if self.classification:
                T = torch.zeros(len(Y), W.shape[0], dtype=DT)
                T[torch.arange(len(Y)), torch.as_tensor(np.asarray(Y)).long()] = 1.0
            else:
                T = torch.as_tensor(np.asarray(Y, np.float64), dtype=DT).reshape(len(Y), -1)
            R = T - H @ W.T
            G = self.prot[-1].project(H)
            K = G @ G.T + self.cfg["cf_lam"] * torch.eye(len(G), dtype=DT)
            D = torch.linalg.solve(K, R).T @ G                      # (out, dim)
            D = self.prot[-1].project(D)                            # removes rounding residue along Q
            cand = [w for w in self.W[:-1]] + [W + D]
        ok, dev, _ = self._anchor_check(cand) if self.cfg["validate"] else (True, 0.0, True)
        if not ok:
            self.mon["rollbacks"] += 1
            self.n_rollbacks += 1
            return False
        self.mon["drift_max"] = max(self.mon["drift_max"], dev or 0.0)
        self.W = cand
        return True

    # ------------------------------------------------------------------------------------------------------------
    def observe(self, x, y, task_id=None) -> None:
        x = np.asarray(x, np.float64)
        y = np.asarray(y)
        self.seg_x.append(x)
        self.seg_y.append(y)
        X = np.concatenate(self.seg_x)
        Y = np.concatenate(self.seg_y)
        for _ in range(self.cfg["steps"]):
            if self.cfg["train_on"] == "event":                      # H3 / clr.core semantics: step on the batch
                xb, yb = x, y
            elif len(X) > self.cfg["batch"]:
                idx = self.rng.choice(len(X), self.cfg["batch"], replace=False)
                xb, yb = X[idx], Y[idx]
            else:
                xb, yb = X, Y
            self._txn_step(xb, yb)
        if self.cfg["head_mode"] in ("closed_form", "frozen_trunk_cf"):
            self._closed_form_head()
        self.n_observed += len(x)
        self.train_flops += 6.0 * self.cfg["steps"] * min(len(X), self.cfg["batch"]) * self.n_params()

    def end_task(self, task_id=None) -> None:
        """Commit protection of this segment's anchors (boundary-aware condition) and grow silent units."""
        c = self.cfg
        if self.seg_x and c["protect_rule"] != "none":
            X = np.concatenate(self.seg_x)
            P = X[:c["protect_n"]] if c["protect_rule"] == "segment_first" else X
            self.protect(P)
        rec = {"segment": len(self.history), "mon": self._mon_summary(), "nullity": [p.nullity() for p in self.prot],
               "rank": [p.rank() for p in self.prot], "n_anchors": int(len(self.anchors_x)),
               "width": [w.shape[0] for w in self.W[:-1]], "rollbacks_total": self.n_rollbacks}
        self.history.append(rec)
        self.mon = self._blank_mon()
        self.seg_x, self.seg_y = [], []

    def protect(self, P: np.ndarray) -> None:
        c = self.cfg
        with torch.no_grad():
            _, ins = self.forward(P, return_inputs=True)
            added = [self.prot[l].add(h) for l, h in enumerate(ins)]
            if self.W_ema is not None:
                _, ins_e = self.forward(P, self.W_ema, return_inputs=True)
                for l, h in enumerate(ins_e):
                    self.prot_ema[l].add(h)
        with torch.no_grad():
            outP = self.forward(P).numpy()
        self.anchor_banks.append({"x": np.array(P, copy=True), "out": outP.copy()})
        self.anchors_x = np.concatenate([self.anchors_x, P])
        self.anchor_out = np.concatenate([self.anchor_out, outP])
        if c["moments"] == "reset":
            self.m = [torch.zeros_like(w) for w in self.W]
            self.v = [torch.zeros_like(w) for w in self.W]
            self.t = 0
        elif c["moments"] == "project":
            self.m = [self.prot[l].project(m) for l, m in enumerate(self.m)]
        if c["grow"]:
            self._grow_silent(c["grow"])
        self._last_added = added

    def _grow_silent(self, k: int) -> None:
        """Append k silent ReLU units to every hidden layer (THEORY-R2 §7.6): incoming weights random, bias so that
        the pre-activation is <= -margin on every protected input, outgoing weights zero."""
        with torch.no_grad():
            for l in range(len(self.W) - 1):
                _, ins = self.forward(self.anchors_x, return_inputs=True)
                Hin = ins[l]                                              # (n_anchor, d_l + 1)
                d = self.W[l].shape[1]
                Vn = torch.randn(k, d, generator=self.gen, dtype=DT) * math.sqrt(2.0 / (d - 1))
                pre = Hin[:, :-1] @ Vn[:, :-1].T                          # (n, k)
                margin = 0.1
                Vn[:, -1] = -(pre.max(0).values + margin) if len(Hin) else -margin
                self.W[l] = torch.cat([self.W[l], Vn], 0)
                self.m[l] = torch.cat([self.m[l], torch.zeros_like(Vn)], 0)
                self.v[l] = torch.cat([self.v[l], torch.zeros_like(Vn)], 0)
                nxt = self.W[l + 1]
                z = torch.zeros(nxt.shape[0], k, dtype=DT)
                self.W[l + 1] = torch.cat([nxt[:, :-1], z, nxt[:, -1:]], 1)
                self.m[l + 1] = torch.cat([self.m[l + 1][:, :-1], z.clone(), self.m[l + 1][:, -1:]], 1)
                self.v[l + 1] = torch.cat([self.v[l + 1][:, :-1], z.clone(), self.v[l + 1][:, -1:]], 1)
                self.prot[l + 1].grow(k)
                self.renew[l] = np.concatenate([self.renew[l], np.ones(k, bool)])
                if self.W_ema is not None:
                    self.W_ema[l] = torch.cat([self.W_ema[l], Vn.clone()], 0)
                    ne = self.W_ema[l + 1]
                    self.W_ema[l + 1] = torch.cat([ne[:, :-1], z.clone(), ne[:, -1:]], 1)
                    self.prot_ema[l + 1].grow(k)

    def _mon_summary(self) -> dict:
        m = self.mon
        sites = sorted(m["g2"])
        return {"steps": m["steps"], "rollbacks": m["rollbacks"],
                "grad_energy_removed": {l: (1 - m["g2_kept"][l] / m["g2"][l]) if m["g2"][l] > 0 else None
                                        for l in sites},
                "committed_over_proposed": {l: math.sqrt(m["d2_comm"][l] / m["d2_prop"][l])
                                            if m["d2_prop"].get(l, 0) > 0 else None for l in sites},
                "loss_before": m["loss_before"] / max(m["n_loss"], 1),
                "loss_after": m["loss_after"] / max(m["n_loss"], 1), "drift_max": m["drift_max"]}

    def monitors(self) -> dict:
        return {"nullity": [p.nullity() for p in self.prot], "rank": [p.rank() for p in self.prot],
                "spectrum": [p.spectrum() for p in self.prot], "n_anchors": int(len(self.anchors_x)),
                "rollbacks": self.n_rollbacks, "commits": self.n_commits, "anchor_drift": self.anchor_drift(),
                "width": [w.shape[0] for w in self.W[:-1]]}

    def anchor_drift(self) -> dict:
        if not len(self.anchors_x):
            return {"n": 0}
        with torch.no_grad():
            out = self.forward(self.anchors_x).numpy()
        d = np.abs(out - self.anchor_out)
        return {"n": int(len(out)), "max_abs": float(d.max()),
                "max_rel": float(d.max() / max(np.abs(self.anchor_out).max(), 1e-12)),
                "bitwise_frac": float((out == self.anchor_out).all(1).mean())}

    def predict(self, x, task_id=None):
        with torch.no_grad():
            return self.forward(np.asarray(x, np.float64)).numpy()

    def n_params(self) -> int:
        return int(sum(w.numel() for w in self.W))

    # ------------------------------------------------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {"cfg_json": __import__("json").dumps(self.cfg, sort_keys=True),
                "W": [w.numpy().copy() for w in self.W], "m": [a.numpy().copy() for a in self.m],
                "v": [a.numpy().copy() for a in self.v], "t": int(self.t),
                "ema": None if self.W_ema is None else [w.numpy().copy() for w in self.W_ema],
                "prot": [p.state() for p in self.prot],
                "prot_ema": None if self.prot_ema is None else [p.state() for p in self.prot_ema],
                "renew": [r.copy() for r in self.renew],
                "anchor_banks": [{"x": b["x"].copy(), "out": b["out"].copy()} for b in self.anchor_banks],
                "seg_x": [a.copy() for a in self.seg_x], "seg_y": [np.asarray(a).copy() for a in self.seg_y],
                "gen": self.gen.get_state().numpy().copy(),
                "rng_json": __import__("json").dumps(self.rng.bit_generator.state, default=int),
                "n_rollbacks": int(self.n_rollbacks), "n_commits": int(self.n_commits),
                "n_observed": int(self.n_observed), "train_flops": float(self.train_flops)}

    def load_state_dict(self, sd: dict) -> None:
        import json
        cfg = json.loads(sd["cfg_json"])
        if cfg != json.loads(json.dumps(self.cfg, sort_keys=True)):    # learning-operator closure (R2-PROT H3 O4)
            diff = sorted(k for k in set(cfg) | set(self.cfg) if cfg.get(k) != json.loads(json.dumps(self.cfg)).get(k))
            raise ValueError(f"refusing to load: learner configuration differs in {diff}")
        self.W = [torch.as_tensor(np.array(a), dtype=DT) for a in sd["W"]]
        self.m = [torch.as_tensor(np.array(a), dtype=DT) for a in sd["m"]]
        self.v = [torch.as_tensor(np.array(a), dtype=DT) for a in sd["v"]]
        self.t = int(sd["t"])
        self.W_ema = None if sd["ema"] is None else [torch.as_tensor(np.array(a), dtype=DT) for a in sd["ema"]]
        self.prot = [SiteProtector.from_state(p) for p in sd["prot"]]
        self.prot_ema = None if sd["prot_ema"] is None else [SiteProtector.from_state(p) for p in sd["prot_ema"]]
        self.renew = [np.array(r, bool) for r in sd["renew"]]
        self.anchor_banks = [{"x": np.array(b["x"]), "out": np.array(b["out"])} for b in sd["anchor_banks"]]
        if self.anchor_banks:
            self.anchors_x = np.concatenate([b["x"] for b in self.anchor_banks])
            self.anchor_out = np.concatenate([b["out"] for b in self.anchor_banks])
        self.seg_x = [np.array(a) for a in sd["seg_x"]]
        self.seg_y = [np.array(a) for a in sd["seg_y"]]
        self.gen.set_state(torch.as_tensor(np.array(sd["gen"])))
        st = json.loads(sd["rng_json"])
        self.rng.bit_generator.state = st
        self.n_rollbacks, self.n_commits = int(sd["n_rollbacks"]), int(sd["n_commits"])
        self.n_observed, self.train_flops = int(sd["n_observed"]), float(sd["train_flops"])

    def resources(self) -> dict:
        n = self.n_params()
        prot_b = sum(p.Q.numel() * 8 + p.gram.numel() * 8 for p in self.prot)
        return {"n_params_total": n, "n_params_active": n,
                "persistent_bytes": int(8 * n * 3 + prot_b + self.anchors_x.nbytes + self.anchor_out.nbytes),
                "stored_samples": int(len(self.anchors_x)), "train_flops": self.train_flops,
                "notes": "anchors are protected inputs (stored), Adam moments persisted"}

    def integrity_manifest(self) -> dict:
        """evalx §11 A units: every anchor bank (protected inputs + reference outputs, immutable once committed), the
        protected sites, and the learner configuration (the learning operator's closure, R2-PROT H3 O4)."""
        from ..verify import _digest_lines, _leaf_digest, _select, flatten_tree
        units = [{"name": "cfg", "keys": ["cfg_json"]}]
        units += [{"name": f"anchor_bank_{i}", "keys": [f"anchor_banks[{i}]"]} for i in range(len(self.anchor_banks))]
        units += [{"name": f"protected_site_{l}", "keys": [f"W[{l}]"]} for l in self.cfg["protected_sites"]]
        flat = flatten_tree(self.state_dict())
        for u in units:                     # self-report computed exactly as the evaluator recomputes it
            sel = _select(flat, u["keys"])
            u["digest"] = _digest_lines({k: _leaf_digest(v) for k, v in sel.items()}) if sel else "EMPTY"
        return {"protected": units, "deterministic": True}
