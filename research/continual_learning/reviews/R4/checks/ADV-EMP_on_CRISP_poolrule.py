"""ADV-EMP (Round 4) check of CRISP's pool-vs-isolate decision (reviews/R3/SYN-WILD/DESIGN.md §1.3 steps 3-5, §6 "Step 0",
§8.3-8.4; D-SYNWILD-1), using the design's own prototypes and harness (reviews/R3/SYN-WILD/checks/{crisp0,crisp0b,
run_checks}.py, imported read-only; nothing in them is edited — `run_checks.build` is wrapped in memory only).

Part 1 (confirm): the designers' rules on FRESH dev seeds 6, 7, 8 (they used 0-5):
  E-B3 calib: W2-tensor (CRISP-0, pre-registered), 0b-tensor (CRISP-0b post-hoc), W0-tensor (pooled ablation)
  E-B7 calib: W2-sealed (CRISP-0), 0c-sealed (CRISP-0c post-hoc)
Part 2 (does a simple rule exist?): EV-pool, a two-line rule written by this reviewer:
  (i)  no certificate constraint on the global family before the first growth event (pure pooling = W0);
  (ii) grow iff >= 4 batch points lie outside every historical region AND the exact log marginal likelihood of the
       model expanded by the candidate local block exceeds the current model's (Bayes factor > 1, same lambda), computed
       from the sufficient statistics only — no noise reference at all (the quantity whose collapse broke CRISP-0b);
  (iii) at the first growth the global blocks are sealed with CRISP-0c's revert (sealed mode), local blocks banded as
       in CRISP-0b. Everything else is CRISP-0b/0c unchanged.
  Compute guards added after the first run (recorded in ADV-EMP_out/ADV-EMP_notes.log): the uncapped EV-pool cell on
  E-B3 s6 was killed after ~15.5 CPU-min (resident memory up to 0.98 GB: the evidence matrix kept growing). Variants
  actually scored: E-B7 "EV-pool" with at most 24 local blocks (A7.3's registered upper bound; never reached);
  E-B3 "EV-pool-cap8" (growth stops at 8 blocks, further positive Bayes factors counted as would_grow_capped) and,
  seed 6 only, "EV-pool-burn" (cap 8 and no growth before n >= the number of global features).
  POST HOC (declared in ADV-EMP_out/ADV-EMP_notes.log before any seed-7/8 E-B3 EV log was read): "EV-pool-t100" =
  growth only if the log Bayes factor exceeds 100 nats (threshold read off the seed-6 logs).
  Step-0 acceptance criterion copied from DESIGN.md §6: E-B7 calib phase-1 forgetting_max <= 0.005 with phase-2 >= 0.70
  AND E-B3 calib forgetting_max <= the pooled W0's with <= 1 local block.

    PYTHONPATH=src taskset -c <cpu> env OMP_NUM_THREADS=1 ... python reviews/R4/checks/ADV-EMP_on_CRISP_poolrule.py <cell-filter...>
Outputs reviews/R4/checks/ADV-EMP_out/pool_<family>_<preset>_<variant>_s<seed>.json (atomic, resumable).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
WILD = os.path.join(ROOT, "reviews", "R3", "SYN-WILD", "checks")
sys.path.insert(0, WILD)
import torch  # noqa: E402

torch.set_num_threads(1)
import run_checks as rc  # noqa: E402
from crisp0 import Local  # noqa: E402
from crisp0b import Crisp0b, TAU_MAX  # noqa: E402
from crisp0 import Region  # noqa: E402
import clr.bench.calibrate as cal  # noqa: E402

OUT = os.path.join(HERE, "ADV-EMP_out")
os.makedirs(OUT, exist_ok=True)
SEEDS = (6, 7, 8)


def lml(A, B, yy, n, lam):
    D, k = len(A), B.shape[1]
    L = np.linalg.cholesky(A + lam * np.eye(D))
    W = np.linalg.solve(L.T, np.linalg.solve(L, B))
    s2 = np.maximum(yy - np.einsum("dk,dk->k", B, W), 1e-12 * np.maximum(yy, 1e-300)) / n
    logdet = 2 * np.log(np.diag(L)).sum()
    return float(np.sum(-0.5 * n * np.log(2 * np.pi * s2) - 0.5 * n + 0.5 * D * np.log(lam) - 0.5 * logdet))


class CrispEV(Crisp0b):
    """CRISP-0c (sealed, seal_revert) with rule EV-pool: (i) pure pooling before the first growth, (ii) growth by exact
    Bayes factor of the expanded model (no noise reference). The observe() body is CRISP-0b's (crisp0b.py) with only
    the growth condition replaced; every line that differs is marked  # EV."""

    def __init__(self, *a, max_local=None, burn=False, bf_threshold=0.0, **kw):
        kw.setdefault("seal_revert", True)
        super().__init__(*a, **kw)
        self.log["ev_growth_tests"] = []
        self.log["ev_would_grow_capped"] = 0
        self.max_local = max_local          # compute cap for the diagnostic variant EV-pool-cap8 (growth stops at 8)
        self.burn = burn                    # EV-pool-burn: no growth before n >= number of global features
        self.bf_threshold = bf_threshold    # EV-pool-t100 (post hoc): grow only if log Bayes factor > 100 nats

    def _update_weights(self, recipients, eps0):
        if not self.sealed:                                                      # EV (i)
            self.W = self._solve(self.A, self.B, self.lam)[0]
            return
        return super()._update_weights(recipients, eps0)

    def observe(self, x, y, task_id=None):
        X = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        Y = np.asarray(y, np.float64).reshape(len(X), self.k)
        self.n_batches += 1
        Phi = self.phi(X)
        W_batch_start = self.W.copy()
        f_old = Phi @ self.W
        r2_pre = np.mean((Y - f_old) ** 2, axis=1)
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
        burn_ok = (not self.burn) or self.n >= sum(b.dim for b in self.blocks if b.is_global)
        if self.grow and outside.sum() >= 4 and burn_ok:
            Xo, Yo = X[outside], Y[outside]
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
            Bx = np.concatenate([self.B, Fn.T @ Y], 0)
            try:                                                                  # EV (ii)
                gain = lml(A, Bx, self.yy, self.n, self.lam) - lml(self.A, self.B, self.yy, self.n, self.lam)
            except np.linalg.LinAlgError:
                gain = -np.inf
            self.log["ev_growth_tests"].append([self.n_batches, float(gain)])
            n_local = sum(not b.is_global for b in self.blocks)
            thr = self.bf_threshold
            if gain > thr and self.max_local is not None and n_local >= self.max_local:
                self.log["ev_would_grow_capped"] += 1
            if gain > thr and (self.max_local is None or n_local < self.max_local):   # EV (ii)
                self.A, self.B = A, Bx
                self.W = np.concatenate([self.W, np.zeros((blk.dim, self.k))], 0)
                self.blocks.append(blk)
                self._choose_lam()
                self.log["growth_events"].append({"batch": self.n_batches, "n_points": int(len(Xo)),
                                                  "n_excluded": n_hist, "log_bf": float(gain)})
                if self.mode == "sealed" and not self.sealed:
                    self.sealed = True
                    self.log["seal_batch"] = self.n_batches
                    if self.seal_revert:
                        D0 = len(W_batch_start)
                        for b_, sl_ in zip(self.blocks, self.slices()):
                            if b_.is_global and sl_.stop <= D0:
                                self.W[sl_] = W_batch_start[sl_]
                self._update_weights(recipients, eps0)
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


_orig_build = rc.build


def build(fam, ep, var, seed):
    if var.startswith("EV-pool"):
        cap = 8 if var in ("EV-pool-cap8", "EV-pool-burn") else 24     # 24 = A7.3's registered upper bound (compute guard)
        burn = var == "EV-pool-burn"
        thr = 100.0 if var == "EV-pool-t100" else 0.0
        if fam == "E-B7":
            return CrispEV(ep.in_dim, ep.out_dim, shared="affine", mode="sealed", grow=True, certify=True, seed=seed,
                           max_local=cap, bf_threshold=thr)
        import re
        d = int(re.match(r"\[x\((\d+)\)", ep.public_info["x_layout"]).group(1))
        xc, ec = list(range(d)), list(range(d, ep.in_dim))
        return CrispEV(ep.in_dim, ep.out_dim, shared="tensor", mode="sealed", grow=True, certify=True, seed=seed,
                       x_cols=xc, e_cols=ec, max_local=cap, burn=burn, bf_threshold=thr)
    return _orig_build(fam, ep, var, seed)


rc.build = build
_orig_run = rc.run


def cells():
    out = []
    for s in SEEDS:
        for v in ("W0-tensor", "W2-tensor", "0b-tensor", "EV-pool-cap8") + (("EV-pool-burn",) if s == 6 else ()):
            out.append(("E-B3", "calib", v, s))
        for v in ("W2-sealed", "0c-sealed", "EV-pool", "EV-pool-t100"):
            out.append(("E-B7", "calib", v, s))
        out.append(("E-B3", "calib", "EV-pool-t100", s))
    return out


def main(filters):
    for fam, pre, var, seed in cells():
        name = f"pool_{fam}_{pre}_{var}_s{seed}"
        if filters and not any(f in name for f in filters):
            continue
        path = os.path.join(OUT, name + ".json")
        if os.path.exists(path):
            continue
        t = time.time()
        try:
            res = rc.run(fam, pre, var, seed)
        except Exception:
            with open(os.path.join(OUT, name + ".FAILED.txt"), "w") as fh:
                fh.write(traceback.format_exc())
            print("FAILED", name, flush=True)
            continue
        with open(path + ".tmp", "w") as fh:
            json.dump(cal._jsonable(res), fh, indent=1)
        os.replace(path + ".tmp", path)
        s, ex = res["summary"], res["extras"]
        print(f"{name}: {time.time() - t:.0f}s final={s.get('final_mean')} forg_max={s.get('forgetting_max')} "
              f"p1forg={res.get('phase1_forgetting_max')} p2={ex.get('phase2_final_mean')} "
              f"bit={res.get('phase1_bitwise_identical_frac')} blocks={res['resources'].get('n_local_blocks')} "
              f"bytes={res['resources'].get('persistent_bytes')} novel={s.get('novel_mean')} "
              f"seal={res.get('log', {}).get('seal_batch')} "
              f"would_grow_capped={res.get('log', {}).get('ev_would_grow_capped')}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
