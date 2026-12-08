"""CRISP-0b — POST-HOC revision of CRISP-0 (written AFTER the pre-registered cells of run_checks.py had run on dev seeds
0-2 and failed in the ways recorded in reviews/R3/SYN-WILD/DESIGN.md §8.2). Exploratory: its numbers are not
confirmations of PREDICTIONS.md; seeds 3-5 are used as fresh dev seeds for the E-B7 confirmation of the fixes.

Four changes, each motivated by a diagnosed failure of CRISP-0 (nothing else differs):
  F1  regions do not balloon: the box scale h is fixed at creation and tau is capped at TAU_MAX (CRISP-0's slack joins
      extended tau without bound: 6-13 regions for 200 batches, phase-2 points joined phase-1 regions, growth starved);
  F2  region-local noise: each region keeps the mean squared prequential residual of the consistent points it absorbed;
      consistency tests and credible bands use it instead of the global pooled sigma^2 (which phase-2 misfit inflated,
      loosening every phase-1 band and threshold);
  F3  metric-aware bands: eps_k = max(eps_min, kappa * rms sd_k, RHO * std_k(y)) with RHO = sqrt(0.005): a band is never
      tighter than the change that costs a 0.005 normalised degradation of the region (the Part 5 §29 L3 tolerance).
      CRISP-0's purely Bayesian bands (kappa * sd) were absolute and, under misspecification (random features
      approximating tanh mechanisms), over-confident: on the compatible E-B3 stream they raised false interference
      alarms in 43 batches and fragmented the learner (3 local blocks, worse than the pooled W0 ablation);
  F4  growth: misfit is judged against the median region-local noise, and the only eligibility condition is ">= 4 points
      outside every historical region" (CRISP-0 also required "outside every local gate", which blocked capacity growth
      when a first block was too small); sealed mode freezes the global blocks at the first GROWTH event (CRISP-0 sealed
      at the first interference, which in E-B7 overlap happened inside phase 1 and froze learning) and still
      certifies local blocks (banded).
"""
from __future__ import annotations

import math

import numpy as np

from crisp0 import AUDIT, Crisp0, Local, Region

TAU_MAX = 3.0
RHO = math.sqrt(0.005)


class Crisp0b(Crisp0):
    """seal_revert=True ("CRISP-0c", second post-hoc step, written after CRISP-0b sealed cells on seeds 3-5 showed that the
    first phase-2 batch moved the global block inside its band BEFORE growth sealed it, max change 0.003-0.008 on fresh
    phase-1 inputs): when growth seals the global blocks, their weights are restored to the values they had at the start
    of the triggering batch, so every region older than that batch keeps its function bitwise (G1)."""

    def __init__(self, *a, seal_revert=False, **kw):
        super().__init__(*a, **kw)
        self.eps_min_rel = 1e-3
        self.seal_revert = seal_revert

    # ---------------------------------------------------------------- helpers
    def _noise_ref(self):
        v = [r.sig2 for r in self.regions if getattr(r, "sig2", None) is not None and r.cert is not None]
        return float(np.median(v)) if v else None

    def _sd_local(self, Phi, L, sig2):
        V = np.linalg.solve(L, Phi.T)
        return np.sqrt(sig2 * (V * V).sum(0))

    def _certify(self, r, L, s2, eps0):
        lo, hi = r.box()
        ver = 0 if r.cert is None else r.cert["version"] + 1
        r.cert = {"lo": lo.copy(), "hi": hi.copy(), "version": ver}
        Xa = self._audit(r)
        Pa = self.phi(Xa)
        active = [i for i, b in enumerate(self.blocks) if b.active_on_box(lo, hi)]
        sig2 = r.sig2 if r.sig2 is not None else s2
        sd = self._sd_local(Pa, L, sig2) if L is not None else np.full(len(Xa), np.inf)
        ystd = math.sqrt(max(r.syy / r.ny - (r.sy / r.ny) ** 2, 0.0)) if r.ny > 1 else math.inf
        band = max(self.eps_min_rel * math.sqrt(self.yy.sum() / (self.n * self.k)),
                   self.kappa * float(np.sqrt(np.mean(sd ** 2))), RHO * ystd if math.isfinite(ystd) else 0.0)
        sl = self.slices()
        r.cert.update({"f_ref": Pa @ self.W, "eps": band, "active": active,
                       "exact_ok": all(self.blocks[i].kind == "affine" for i in active),
                       "W_ref": {i: self.W[sl[i]].copy() for i in active if self.blocks[i].kind == "affine"}})

    def _solve_pinned(self, A, B, pin, Wcur):
        sl = self.slices()
        free = [i for i in range(len(self.blocks)) if i not in pin]
        if not pin:
            return self._solve(A, B, self.lam)[0]
        if not free:
            return Wcur.copy()
        fi = np.concatenate([np.arange(sl[i].start, sl[i].stop) for i in free])
        pi = np.setdiff1d(np.arange(len(A)), fi)
        W = Wcur.copy()
        W[fi], _ = self._solve(A[np.ix_(fi, fi)], B[fi] - A[np.ix_(fi, pi)] @ Wcur[pi], self.lam)
        return W

    def _update_weights(self, recipients, eps0):
        base_pin = {i for i, b in enumerate(self.blocks) if b.is_global} if self.sealed else set()
        Wp = self._solve_pinned(self.A, self.B, base_pin, self.W)
        checked = [r for r in self.regions if r.cert is not None and r.rid not in recipients]
        viol = {r.rid for r in checked if self._violation(r, Wp) > r.cert["eps"]}
        if not viol:
            self.W = Wp
            return
        self.log["violation_batches"] += 1
        mu0 = self.n / (AUDIT * max(1, len(viol)))
        for t in range(13):
            Aa, Ba = self.A.copy(), self.B.copy()
            for rid in viol:
                r = self.regions[rid]
                Pa = self.phi(self._audit(r))
                Aa += mu0 * (2 ** t) * Pa.T @ Pa
                Ba += mu0 * (2 ** t) * Pa.T @ r.cert["f_ref"]
            Wc = self._solve_pinned(Aa, Ba, base_pin, self.W)
            self.log["anchor_solves"] += 1
            nv = {r.rid for r in checked if self._violation(r, Wc) > r.cert["eps"]}
            if not nv:
                self.W = Wc
                return
            viol |= nv
        pin = set(base_pin)
        for rid in viol:
            pin |= set(self.regions[rid].cert["active"])
        self.log["pinned_batches"] += 1
        self.W = self._solve_pinned(self.A, self.B, pin, self.W)

    # ---------------------------------------------------------------- operator
    def observe(self, x, y, task_id=None):
        X = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        Y = np.asarray(y, np.float64).reshape(len(X), self.k)
        self.n_batches += 1
        Phi = self.phi(X)
        W_batch_start = self.W.copy()
        f_old = Phi @ self.W
        r2_pre = np.mean((Y - f_old) ** 2, axis=1)              # prequential squared residual per point
        joined, conflict = {}, 0
        outside = np.zeros(len(X), bool)
        if self.regions and self.n > 0:
            try:
                _, Lc = self._solve(self.A, self.B, self.lam)
            except np.linalg.LinAlgError:
                Lc = None
            S, T = self._scores(X)
            V = np.linalg.solve(Lc, Phi.T) if Lc is not None else None
            q = (V * V).sum(0) if V is not None else np.full(len(X), np.inf)
            resid = np.max(np.abs(Y - f_old), axis=1)
            nref = self._noise_ref() or self.sigma2(self.W)
            for i in range(len(X)):
                inside = np.flatnonzero(S[i] <= T)
                cand = inside if len(inside) else np.flatnonzero((S[i] <= self.slack * T) & (S[i] <= TAU_MAX))
                if not len(cand):
                    outside[i] = True
                    continue
                j = cand[np.argmin(S[i, cand] / T[cand])]
                r = self.regions[j]
                s2j = r.sig2 if r.sig2 is not None else nref
                ok = resid[i] <= self.kappa * math.sqrt(s2j * (1.0 + q[i]))
                if ok:
                    joined.setdefault(j, []).append(i)
                    if not len(inside):
                        r.tau = min(TAU_MAX, max(r.tau, float(S[i, j])))
                elif len(inside):
                    conflict += 1
                else:
                    outside[i] = True
        else:
            outside[:] = True
        self.log["conflict_points"] += conflict
        self.log["joins"] += sum(len(v) for v in joined.values())
        hist_boxes = [r.box() for r in self.regions]
        n_hist = len(self.regions)
        self.A += Phi.T @ Phi
        self.B += Phi.T @ Y
        self.yy += (Y * Y).sum(0)
        self.n += len(X)
        for j, idx in joined.items():
            r = self.regions[j]
            r.n += len(idx)
            r.ny += len(idx)
            r.sy += float(Y[idx].sum())
            r.syy += float((Y[idx] ** 2).sum())
            r.sr2 += float(r2_pre[idx].sum())
            r.nr += len(idx)
            r.sig2 = max(r.sr2 / r.nr, 1e-12)
        new_region = None
        if outside.any():
            Xo = X[outside]
            c = Xo.mean(0)
            h = np.maximum(Xo.std(0), self.h_min)
            tau = min(TAU_MAX, max(1.0, float(np.max(np.abs(Xo - c) / h))))
            new_region = Region(len(self.regions), c, h, tau)
            new_region.n = int(outside.sum())
            Yo = Y[outside]
            new_region.ny, new_region.sy, new_region.syy = len(Yo), float(Yo.sum()), float((Yo ** 2).sum())
            new_region.sr2, new_region.nr, new_region.sig2 = 0.0, 0, None
            self.regions.append(new_region)
            self.log["new_regions"] += 1
        if self.n_batches == 1 or (self.n_batches % self.lam_every == 0):
            self._choose_lam()
        eps0 = 0.0
        recipients = set(joined) | ({new_region.rid} if new_region is not None else set())
        self._update_weights(recipients, eps0)
        # growth (Case 1)
        if self.grow and outside.sum() >= 4:
            Xo, Yo = X[outside], Y[outside]
            nref = self._noise_ref() or self.sigma2(self._solve(self.A, self.B, self.lam)[0])
            mse_pre = float(np.mean(r2_pre[outside]))
            mse_post = float(np.mean((Yo - self.phi(Xo) @ self.W) ** 2))
            if mse_pre > 4 * nref and mse_post > 4 * nref:
                lo, hi = Xo.min(0), Xo.max(0)
                hw = np.maximum((hi - lo) / 2, 3 * self.h_min)
                lo, hi = (lo + hi) / 2 - 1.5 * hw, (lo + hi) / 2 + 1.5 * hw
                blk = Local(np.arange(self.in_dim), self.D_local, f"local{self.seed}-{len(self.blocks)}", lo, hi,
                            hist_boxes)
                Fn = blk.feats(X)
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
                self.log["growth_events"].append({"batch": self.n_batches, "n_points": int(len(Xo)),
                                                  "n_excluded": n_hist, "mse_pre": mse_pre, "mse_post": mse_post,
                                                  "noise_ref": nref})
                if self.mode == "sealed" and not self.sealed:
                    self.sealed = True
                    self.log["seal_batch"] = self.n_batches
                    if self.seal_revert:
                        D0 = len(W_batch_start)
                        for b_, sl_ in zip(self.blocks, self.slices()):
                            if b_.is_global and sl_.stop <= D0:
                                self.W[sl_] = W_batch_start[sl_]
                self._update_weights(recipients, eps0)
        # re-certify recipients; the new region's local noise starts from its in-sample residual
        try:
            Wp, L = self._solve(self.A, self.B, self.lam)
        except np.linalg.LinAlgError:
            Wp, L = self.W, None
        s2 = self.sigma2(Wp)
        if new_region is not None:
            Xo, Yo = X[outside], Y[outside]
            nref = self._noise_ref()
            ins = float(np.mean((Yo - self.phi(Xo) @ self.W) ** 2))
            new_region.sig2 = max(ins, nref if nref is not None else s2, 1e-12)
        for rid in recipients:
            self._certify(self.regions[rid], L, s2, eps0)
