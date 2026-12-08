"""CRISP-0 — minimal Certified-Region, Interference-driven Split-or-Pool evidence learner (SYN-WILD feasibility check).

Not a library learner: a <= 30 CPU-min feasibility prototype for reviews/R3/SYN-WILD/DESIGN.md. Every hyper-parameter
is fixed a priori in reviews/R3/SYN-WILD/PREDICTIONS.md (no tuning on any seed).

State (everything persistent is counted in resources()):
  blocks      list of feature blocks. Global blocks ("affine", "concat", "tensor") are active everywhere. Local blocks are
              centred ReLU random features multiplied by a GATE = 1[x in gate box] * prod_k 1[x not in box_k] over every
              region box that existed when the block was created  =>  the block is exactly 0 on all past data
              (Case 1 of DIRECTIVE §13), so zero-filled historical cross-statistics are exact (no archive).
  stats       exact float64 joint sufficient statistics A = sum phi phi^T, B = sum phi y^T, yy, n over all blocks.
  W           deployed weights (may differ from the pooled solution when certificates bind; the evidence is never
              discarded, so the pooled solution stays recoverable).
  regions     ledger of boxes c +- tau*h (leader clustering, task-agnostic). Each region holds a reference: its deployed
              outputs on 32 seeded audit points of its box (and the affine block's weights for the closed-form sup
              bound), a band eps_k = max(eps0, kappa * rms posterior sd on the audit points), and the list of blocks
              active on its box.

Operator for one batch (DESIGN.md §1.3):
  1. assign points: inside a region and consistent with it (|y - f| <= kappa*sqrt(s2 + sd^2)) -> joins (re-certify);
     inside but inconsistent -> conflict point (region stays protected); in the slack box and consistent -> joins and
     extends tau; otherwise -> outside (forms one new region).
  2. accumulate exact statistics; pooled candidate W+ = (A + lam I)^-1 B (lam by exact log evidence).
  3. certificate check on every region that did not receive data: sup |f+ - f_ref| <= eps_k (closed form when every
     active block is affine, sampled audit otherwise). Violations -> anchoring with doubling weight; still violated ->
     pin the blocks active on the violated regions ("banded" mode) or seal the global blocks for good ("sealed" mode).
  4. growth: if the batch still misfits (MSE > 4 s2) and >= 4 of its points are outside every historical region and
     every local gate -> new local block gated on those points (Case 1), re-solve, re-check.
  5. re-certify the regions that received data.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

AUDIT = 32
LAM_GRID = (1e-4, 1e-2, 1.0, 100.0)


def _rng(*parts) -> np.random.Generator:
    h = hashlib.sha256(("|".join(map(str, parts))).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


# ------------------------------------------------------------------------------------------------------------------
# Blocks
# ------------------------------------------------------------------------------------------------------------------
class Block:
    kind = "?"
    is_global = True

    def __init__(self, dim):
        self.dim = dim

    def feats(self, X):
        raise NotImplementedError

    def active_on_box(self, lo, hi) -> bool:
        return True

    def spec_bytes(self) -> int:
        return 64


class Affine(Block):
    kind = "affine"

    def __init__(self, cols):
        self.cols = np.asarray(cols)
        super().__init__(len(cols) + 1)

    def feats(self, X):
        return np.concatenate([X[:, self.cols], np.ones((len(X), 1))], 1)

    def sup_abs(self, lo, hi, dW):
        """exact sup over the box of |dW^T [x, 1]| per output (dW: (dim, k))."""
        c, hw = (lo + hi) / 2, (hi - lo) / 2
        lin = dW[:-1]                                  # (d, k)
        return np.abs(c[self.cols] @ lin + dW[-1]) + hw[self.cols] @ np.abs(lin)


class ReluRF(Block):
    """ReLU random features drawn like clr.analytic.FeatureMap('relu', scale=1): W ~ N(0, 1/d), b ~ N(0, 0.25),
    plus a constant column; optionally centred at `centre`."""
    kind = "relu"

    def __init__(self, cols, D, seed, centre=None):
        self.cols = np.asarray(cols)
        d = len(cols)
        r = _rng("relu", seed)
        self.W = r.standard_normal((d, D)) / np.sqrt(d)
        self.b = r.standard_normal(D) * 0.5
        self.centre = None if centre is None else np.asarray(centre, float)
        super().__init__(D + 1)

    def raw(self, X):
        Z = X[:, self.cols]
        if self.centre is not None:
            Z = Z - self.centre
        return np.concatenate([np.maximum(0.0, Z @ self.W + self.b), np.ones((len(X), 1))], 1)

    def feats(self, X):
        return self.raw(X)


class Tensor(Block):
    """e (x) relu-RF(x): the bilinear family f = e^T W phi(x) (a linear hypernetwork over the descriptor)."""
    kind = "tensor"

    def __init__(self, xcols, ecols, D, seed):
        self.rf = ReluRF(xcols, D, seed)
        self.ecols = np.asarray(ecols)
        super().__init__(len(ecols) * (D + 1))

    def feats(self, X):
        P = self.rf.raw(X)
        E = X[:, self.ecols]
        return (E[:, :, None] * P[:, None, :]).reshape(len(X), -1)


class Local(Block):
    is_global = False
    kind = "local"

    def __init__(self, cols, D, seed, lo, hi, excluded):
        self.rf = ReluRF(cols, D, seed, centre=(lo + hi)[cols] / 2)
        self.lo, self.hi = lo.copy(), hi.copy()
        self.ex_lo = np.array([e[0] for e in excluded]) if excluded else np.zeros((0, len(lo)))
        self.ex_hi = np.array([e[1] for e in excluded]) if excluded else np.zeros((0, len(lo)))
        super().__init__(D + 1)

    def gate(self, X):
        g = np.all((X >= self.lo) & (X <= self.hi), axis=1)
        if len(self.ex_lo) and g.any():
            idx = np.flatnonzero(g)
            Xi = X[idx]
            inside_any = np.zeros(len(idx), bool)
            for a, b in zip(self.ex_lo, self.ex_hi):
                inside_any |= np.all((Xi >= a) & (Xi <= b), axis=1)
            g[idx[inside_any]] = False
        return g

    def feats(self, X):
        F = np.zeros((len(X), self.dim))
        g = self.gate(X)
        if g.any():
            F[g] = self.rf.raw(X[g])
        return F

    def active_on_box(self, lo, hi) -> bool:
        if np.any(hi < self.lo) or np.any(lo > self.hi):
            return False
        for a, b in zip(self.ex_lo, self.ex_hi):        # box entirely inside an excluded box -> inactive
            if np.all(lo >= a) and np.all(hi <= b):
                return False
        return True

    def spec_bytes(self) -> int:
        return 8 * (4 * len(self.lo) + 2 * self.ex_lo.size) + 64


# ------------------------------------------------------------------------------------------------------------------
# Regions
# ------------------------------------------------------------------------------------------------------------------
class Region:
    def __init__(self, rid, c, h, tau):
        self.rid, self.c, self.h, self.tau = rid, c, h, tau
        self.n = 0
        self.cert = None          # dict: lo, hi, audit f_ref, W_affine_ref, eps, active, exact_ok

    def box(self):
        return self.c - self.tau * self.h, self.c + self.tau * self.h


class Crisp0:
    def __init__(self, in_dim, out_dim, shared="affine", mode="banded", grow=True, certify=True, seed=0,
                 x_cols=None, e_cols=None, D_shared=128, D_local=128, kappa=4.0, h_min=0.05, slack=1.5,
                 eps0_rel=0.01, lam_every=8):
        self.in_dim, self.k = in_dim, out_dim
        self.mode, self.grow, self.certify, self.seed = mode, grow, certify, seed
        self.kappa, self.h_min, self.slack, self.eps0_rel, self.D_local = kappa, h_min, slack, eps0_rel, D_local
        self.lam_every = lam_every
        x_cols = list(range(in_dim)) if x_cols is None else list(x_cols)
        self.region_cols = np.arange(in_dim)
        if shared == "affine":
            blocks = [Affine(x_cols)]
        elif shared == "concat":
            blocks = [ReluRF(list(range(in_dim)), 512, f"concat{seed}")]
        elif shared == "tensor":
            blocks = [Tensor(x_cols, e_cols, D_shared, f"tensor{seed}")]
        else:
            raise ValueError(shared)
        self.blocks = blocks
        D = sum(b.dim for b in blocks)
        self.A = np.zeros((D, D))
        self.B = np.zeros((D, out_dim))
        self.yy = np.zeros(out_dim)
        self.n = 0
        self.W = np.zeros((D, out_dim))
        self.lam = 1.0
        self.deff = 0.0
        self.sealed = False
        self.regions: list[Region] = []
        self.n_batches = 0
        self.log = {"violation_batches": 0, "pinned_batches": 0, "anchor_solves": 0, "conflict_points": 0,
                    "growth_events": [], "seal_batch": None, "joins": 0, "new_regions": 0}
        self._chol = None

    # ---------------------------------------------------------------- features / solves
    def slices(self):
        out, s = [], 0
        for b in self.blocks:
            out.append(slice(s, s + b.dim))
            s += b.dim
        return out

    def phi(self, X):
        return np.concatenate([b.feats(X) for b in self.blocks], 1)

    def _solve(self, A, B, lam):
        L = np.linalg.cholesky(A + lam * np.eye(len(A)))
        return np.linalg.solve(L.T, np.linalg.solve(L, B)), L

    def _choose_lam(self):
        best, bl, bL = -np.inf, self.lam, None
        D = len(self.A)
        for lam in LAM_GRID:
            try:
                W, L = self._solve(self.A, self.B, lam)
            except np.linalg.LinAlgError:
                continue
            logdet = 2 * np.log(np.diag(L)).sum()
            s2 = np.maximum(self.yy - np.einsum("dk,dk->k", self.B, W), 1e-12 * np.maximum(self.yy, 1e-300)) / self.n
            lml = float(np.sum(-0.5 * self.n * np.log(2 * np.pi * s2) - 0.5 * self.n + 0.5 * D * np.log(lam)
                               - 0.5 * logdet))
            if lml > best:
                best, bl, bL = lml, lam, L
        self.lam = bl
        if bL is not None:                       # effective dof D_eff = D - lam * tr((A + lam I)^-1)
            Li = np.linalg.solve(bL, np.eye(D))
            self.deff = float(D - bl * (Li * Li).sum())
        return best

    def log_evidence(self):
        return self._choose_lam()

    def sigma2(self, W):
        """noise-variance estimate with a weak conjugate prior centred on the target second moment (nu0 = 2):
        (RSS + nu0 s0) / (n - D_eff + nu0); wide (signal-sized) while n <= D_eff, RSS / (n - D_eff) later."""
        rss = self.yy - 2 * np.einsum("dk,dk->k", self.B, W) + np.einsum("dk,dk->k", W, self.A @ W)
        s0 = self.yy.sum() / (self.n * self.k)
        nu0 = 2.0
        return float((max(rss.sum(), 0.0) / self.k + nu0 * s0) / (max(self.n - self.deff, 0.0) + nu0))

    def post_sd(self, Phi, L, s2):
        V = np.linalg.solve(L, Phi.T)
        return np.sqrt(s2 * (V * V).sum(0))

    # ---------------------------------------------------------------- regions
    def _scores(self, X):
        if not self.regions:
            return np.zeros((len(X), 0)), np.zeros(0)
        C = np.array([r.c for r in self.regions])
        H = np.array([r.h for r in self.regions])
        T = np.array([r.tau for r in self.regions])
        S = np.max(np.abs(X[:, None, :] - C[None]) / H[None], axis=2)
        return S, T

    def _audit(self, r):
        lo, hi = r.cert["lo"], r.cert["hi"]
        g = _rng("audit", self.seed, r.rid, r.cert["version"])
        return lo + (hi - lo) * g.uniform(0, 1, (AUDIT, len(lo)))

    def _certify(self, r, L, s2, eps0):
        lo, hi = r.box()
        ver = 0 if r.cert is None else r.cert["version"] + 1
        r.cert = {"lo": lo.copy(), "hi": hi.copy(), "version": ver}
        Xa = self._audit(r)
        Pa = self.phi(Xa)
        active = [i for i, b in enumerate(self.blocks) if b.active_on_box(lo, hi)]
        sd = self.post_sd(Pa, L, s2) if L is not None else np.full(len(Xa), np.inf)
        sl = self.slices()
        r.cert.update({"f_ref": Pa @ self.W, "eps": max(eps0, self.kappa * float(np.sqrt(np.mean(sd ** 2)))),
                       "active": active,
                       "exact_ok": all(self.blocks[i].kind == "affine" for i in active),
                       "W_ref": {i: self.W[sl[i]].copy() for i in active if self.blocks[i].kind == "affine"},
                       "Wsig": {i: hashlib.sha256(self.W[sl[i]].tobytes()).hexdigest() for i in active}})

    def _violation(self, r, Wc):
        """sup |f_c - f_ref| on region r's certified box (closed form for affine-only regions; sampled otherwise)."""
        cert = r.cert
        sl = self.slices()
        if cert["exact_ok"] and all(self.blocks[i].active_on_box(cert["lo"], cert["hi"]) == (i in cert["active"])
                                    for i in range(len(self.blocks))):
            sup = 0.0
            for i in cert["active"]:
                sup = sup + self.blocks[i].sup_abs(cert["lo"], cert["hi"], Wc[sl[i]] - cert["W_ref"][i])
            return float(np.max(sup))
        Xa = self._audit(r)
        return float(np.max(np.abs(self.phi(Xa) @ Wc - cert["f_ref"])))

    # ---------------------------------------------------------------- learner contract
    def observe(self, x, y, task_id=None):
        X = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        Y = np.asarray(y, np.float64).reshape(len(X), self.k)
        self.n_batches += 1
        Phi = self.phi(X)
        f_old = Phi @ self.W
        # ---- 1. assignment
        joined = {}
        conflict = 0
        outside = np.zeros(len(X), bool)
        if self.regions and self.certify and self.n > 0:
            Wp_old = self.W
            s2_old = self.sigma2(self.W)
            try:
                _, Lc = self._solve(self.A, self.B, self.lam)
                sd = self.post_sd(Phi, Lc, s2_old)
            except np.linalg.LinAlgError:
                sd = np.full(len(X), np.inf)
            S, T = self._scores(X)
            resid = np.max(np.abs(Y - f_old), axis=1)
            consistent = resid <= self.kappa * np.sqrt(s2_old + sd ** 2)
            for i in range(len(X)):
                inside = np.flatnonzero(S[i] <= T)
                if len(inside):
                    j = inside[np.argmin(S[i, inside] / T[inside])]
                    if consistent[i]:
                        joined.setdefault(j, []).append(i)
                    else:
                        conflict += 1
                    continue
                sl_ = np.flatnonzero(S[i] <= self.slack * T)
                if len(sl_) and consistent[i]:
                    j = sl_[np.argmin(S[i, sl_] / T[sl_])]
                    joined.setdefault(j, []).append(i)
                    self.regions[j].tau = max(self.regions[j].tau, float(S[i, j]))
                    continue
                outside[i] = True
        else:
            outside[:] = True
        self.log["conflict_points"] += conflict
        self.log["joins"] += sum(len(v) for v in joined.values())
        hist_boxes = [r.box() for r in self.regions]           # boxes of every region holding past data
        n_hist_regions = len(self.regions)
        # ---- 2. accumulate exact statistics (all points)
        self.A += Phi.T @ Phi
        self.B += Phi.T @ Y
        self.yy += (Y * Y).sum(0)
        self.n += len(X)
        for j, idx in joined.items():
            self.regions[j].n += len(idx)
        new_region = None
        if outside.any() and self.certify:
            Xo = X[outside]
            c = Xo.mean(0)
            h = np.maximum(Xo.std(0), self.h_min)
            tau = max(1.0, float(np.max(np.abs(Xo - c) / h)))
            new_region = Region(len(self.regions), c, h, tau)
            new_region.n = int(outside.sum())
            self.regions.append(new_region)
            self.log["new_regions"] += 1
        if self.n_batches == 1 or (self.n_batches % self.lam_every == 0):
            self._choose_lam()
        eps0 = self.eps0_rel * math.sqrt(self.yy.sum() / (self.n * self.k))
        recipients = set(joined) | ({new_region.rid} if new_region is not None else set())
        # ---- 3. pooled candidate + certificates
        self._update_weights(recipients, eps0)
        # ---- 4. growth (Case 1: the gate excludes every historical region box)
        if self.grow and outside.sum() >= 4:
            Wd = self.W
            mse_b = float(np.mean((Y - self.phi(X) @ Wd) ** 2))
            Wp, _ = self._solve(self.A, self.B, self.lam)
            s2 = self.sigma2(Wp)
            Xo = X[outside]
            in_gate = np.zeros(len(Xo), bool)
            for b in self.blocks:
                if not b.is_global:
                    in_gate |= b.gate(Xo)
            if mse_b > 4 * s2 and (~in_gate).sum() >= 4:
                Xg = Xo[~in_gate]
                lo, hi = Xg.min(0), Xg.max(0)
                hw = np.maximum((hi - lo) / 2, 3 * self.h_min)
                lo, hi = (lo + hi) / 2 - 1.5 * hw, (lo + hi) / 2 + 1.5 * hw
                blk = Local(np.arange(self.in_dim), self.D_local, f"local{self.seed}-{len(self.blocks)}", lo, hi,
                            hist_boxes)
                Fn = blk.feats(X)                       # past data: exactly 0 (gate excludes all their boxes)
                D0 = len(self.A)
                A = np.zeros((D0 + blk.dim, D0 + blk.dim))
                A[:D0, :D0] = self.A
                A[:D0, D0:] = Phi.T @ Fn
                A[D0:, :D0] = A[:D0, D0:].T
                A[D0:, D0:] = Fn.T @ Fn
                self.A = A
                self.B = np.concatenate([self.B, Fn.T @ Y], 0)
                self.W = np.concatenate([self.W, np.zeros((blk.dim, self.k))], 0)
                self.blocks.append(blk)
                self._choose_lam()
                self.log["growth_events"].append({"batch": self.n_batches, "n_points": int(len(Xg)),
                                                  "n_excluded": n_hist_regions, "mse_batch": mse_b, "s2": s2})
                self._update_weights(recipients, eps0)
        # ---- 5. re-certify recipients
        if self.certify:
            try:
                _, L = self._solve(self.A, self.B, self.lam)
            except np.linalg.LinAlgError:
                L = None
            Wp, _ = self._solve(self.A, self.B, self.lam)
            s2 = self.sigma2(Wp)
            for rid in recipients:
                self._certify(self.regions[rid], L, s2, eps0)

    def _update_weights(self, recipients, eps0):
        Wp, _ = self._solve(self.A, self.B, self.lam)
        if not self.certify:
            self.W = Wp
            return
        sl = self.slices()
        glob = [i for i, b in enumerate(self.blocks) if b.is_global]
        if self.sealed:
            self.W = self._pinned_solve(set(glob))
            return
        checked = [r for r in self.regions if r.cert is not None and r.rid not in recipients]
        viol = {r.rid for r in checked if self._violation(r, Wp) > r.cert["eps"]}
        if not viol:
            self.W = Wp
            return
        self.log["violation_batches"] += 1
        if self.mode == "sealed":
            self.sealed = True
            self.log["seal_batch"] = self.n_batches
            self.W = self._pinned_solve(set(glob))
            return
        # anchoring: pseudo-observations of the reference function on the violated regions' audit points
        mu0 = self.n / (AUDIT * max(1, len(viol)))
        Wc = Wp
        for t in range(13):
            Aa, Ba = self.A.copy(), self.B.copy()
            for rid in viol:
                r = self.regions[rid]
                Pa = self.phi(self._audit(r))
                Aa += mu0 * (2 ** t) * Pa.T @ Pa
                Ba += mu0 * (2 ** t) * Pa.T @ r.cert["f_ref"]
            Wc, _ = self._solve(Aa, Ba, self.lam)
            self.log["anchor_solves"] += 1
            nv = {r.rid for r in checked if self._violation(r, Wc) > r.cert["eps"]}
            if not nv:
                self.W = Wc
                return
            viol |= nv
        # pin every block active on a violated region
        pin = set()
        for rid in viol:
            pin |= set(self.regions[rid].cert["active"])
        self.log["pinned_batches"] += 1
        self.W = self._pinned_solve(pin)

    def _pinned_solve(self, pin):
        sl = self.slices()
        free = [i for i in range(len(self.blocks)) if i not in pin]
        if not free:
            return self.W.copy()
        fi = np.concatenate([np.arange(sl[i].start, sl[i].stop) for i in free])
        pi = np.setdiff1d(np.arange(len(self.A)), fi)
        W = self.W.copy()
        rhs = self.B[fi] - self.A[np.ix_(fi, pi)] @ self.W[pi] if len(pi) else self.B[fi]
        W[fi], _ = self._solve(self.A[np.ix_(fi, fi)], rhs, self.lam)
        return W

    def predict(self, x, task_id=None):
        """block-wise evaluation in a FIXED order; a local block contributes only on rows where its gate is 1, so rows
        outside every gate get exactly the global blocks' sum (the deterministic-evaluation assumption of G1)."""
        X = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        out = np.zeros((len(X), self.k))
        for b, sl in zip(self.blocks, self.slices()):
            if b.is_global:
                out = out + b.feats(X) @ self.W[sl]
            else:
                g = b.gate(X)
                if g.any():
                    out[g] = out[g] + b.rf.raw(X[g]) @ self.W[sl]
        return out

    # ---------------------------------------------------------------- bookkeeping
    def coverage(self, X):
        if not self.regions:
            return np.zeros(len(X), bool)
        S, T = self._scores(np.asarray(X, float))
        return np.any(S <= T, axis=1)

    def resources(self):
        D = len(self.A)
        stats = 8 * (D * (D + 1) // 2 + D * self.k + self.k + 1)
        weights = 8 * D * self.k
        reg = 0
        for r in self.regions:
            reg += 8 * (3 * self.in_dim + 2)
            if r.cert is not None:
                reg += 8 * (2 * self.in_dim + AUDIT * self.k + 1 + sum(v.size for v in r.cert["W_ref"].values()))
                reg += 32 * len(r.cert["active"])
        blocks = sum(b.spec_bytes() for b in self.blocks)
        return {"persistent_bytes": int(stats + weights + reg + blocks), "stats_bytes": int(stats), "dim": int(D),
                "n_blocks": len(self.blocks), "n_local_blocks": sum(not b.is_global for b in self.blocks),
                "n_regions": len(self.regions), "raw_rows_stored": 0, "lam": self.lam}
