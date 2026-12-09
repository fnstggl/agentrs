"""REX — replay-trained encoder + frozen deployed snapshot + exact versioned readout + commit gate (SYN-SIMPLE DESIGN
§0-§4, §6), with the Round-4 changes of ADV-FAIR on REX and ADV-EMP on REX. Implemented by IMPL-A (non-designer).

Factories (evalx: ``factory(public_spec, **kwargs)``). MAIN arms use the Round-4 REPAIRED components; the *_design
arms keep the frozen design's components faithfully so that EVAL-P5 can report both:
  clr.candidates.rex:build_rex0          REX-0, repaired gate (symmetric, one aggregate held-out test, no bin veto)
  clr.candidates.rex:build_rexc          REX-C (readout library + change detector, separately named arm), repaired
                                         gate + repaired detector (calibrated sigma^2, >= 2 consecutive events,
                                         same-input conflict test) + K_max policy "refuse" (an over-capacity regime
                                         never overwrites another regime's readout)
  clr.candidates.rex:build_rex0_design   REX-0 with the DESIGN gate (asymmetric: exact stream statistics vs HT archive
                                         rebuild; 8 equal-count arrival bins with a 10% per-bin veto)
  clr.candidates.rex:build_rexc_design   REX-C with the DESIGN gate, DESIGN detector (prequential-EMA sigma^2, spawn
                                         when the CUSUM first exceeds h, no conflict test) and DESIGN K_max policy
                                         (LRU merge-eviction, logged as an irreversible loss)
All take ``budget_bytes`` (default B* = 1 MiB) and size H, psi, skip, K_max, M by the §3 rule with ADV-EMP O3's
changes (the skip block is kept at every budget; K_max is non-decreasing in B). Explicit H / M / K_max kwargs override
the rule (tests, E-B12 sweeps); ``gate``, ``detector``, ``kmax_policy`` select components individually.

What the learner receives: public (x, y) events only. task ids, boundaries and ``end_task`` are ignored.
Everything that persists is in ``state_dict`` (working encoder + Adam moments and step, deployed snapshot, psi arrays,
Lambda, every readout's packed A / B / W / counters, the archive with its stratum counters (+ w^A for the design gate),
the numpy RNG state, the REX-C detector state incl. its raw-row window and overflow flag, the bounded commit manifest +
chain digest, counters). The evaluator measures the serialized bytes; ``resources()`` reports the §3 formula next to
the measured state. The budget rule reserves F_BYTES for the serialisation overhead (measured ~24 KB: zip headers,
per-array digests, JSON tree), so the SAVED FILE fits the budget (tested).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from ...core import BaseLearner, nbytes_of
from ...neural_base import MLP, set_threads
from .archive import Archive
from .readout import Readout, weighted_loo

F_BYTES = 5400 + 32768         # design F (RNG, counters, manifest) + measured serialisation overhead (~24 KB) + margin
H_CHOICES = (256, 128, 64, 32, 16, 8)


# =====================================================================================================================
# §3 budget rule (with ADV-EMP O3 changes)
# =====================================================================================================================
def row_bytes(d: int, k: int, cls: bool, wA: bool = False) -> int:
    return 4 * d + (8 if cls else 4 * k) + 2 + 8 + (8 if wA else 0)


def model_bytes(d: int, k: int, H: int, K: int, psi: bool = True, skip: bool = True) -> tuple:
    R = H if psi else 0
    D = (d if skip else 0) + R + H + 1
    Pw = (d + 1) * H + (H + 1) * H + K * (H + 1) * k
    Ph = (d + 1) * H + (H + 1) * H
    ro = 4 * D * (D + 1) + 16 * D * k + 64
    return 12 * Pw + 4 * Ph + 8 * (d + 1) * R + 8 * D + K * ro + F_BYTES, ro


def _design_choice(d, k, B):
    for H in H_CHOICES:
        mb, ro = model_bytes(d, k, H, 1)
        if mb <= 0.4 * B:
            return dict(H=H, psi=True, skip=True), mb, ro
    mb, ro = model_bytes(d, k, 8, 1, psi=False, skip=True)          # fallback keeps the skip (ADV-EMP O3)
    return dict(H=8, psi=False, skip=True), mb, ro


def _design_K(d, k, B):
    ch, mb, ro = _design_choice(d, k, B)
    return int(min(8, 1 + max(0, (0.5 * B - mb) // ro)))


def budget_rule(d: int, k: int, B: int, mode: str = "rex0", classification: bool = False,
                design_gate: bool = False) -> Optional[dict]:
    """DESIGN §3 configuration rule with ADV-EMP O3's two changes:
    (a) the fallback H = 8 keeps the linear skip (drops psi only);
    (b) REX-C's K_max is non-decreasing in B: K_run(B) = max of the design formula over B and an absolute budget grid
        2^(j/16) between 8 KiB and B (nested sets, hence monotone). If K_run readouts do not fit next to the design's
        H at B (this happens just after H jumps up), REX-C uses the largest SMALLER width that fits (K is kept, H
        yields), so K_max never falls when the budget grows. REX-0 is exactly the design rule (+ (a)).
    None = excluded at this budget (archive < 32 rows)."""
    ch, mb, ro = _design_choice(d, k, B)
    row = row_bytes(d, k, classification, design_gate)
    K = 1
    if mode == "rexc":
        grid = [2.0 ** (j / 16.0) for j in range(16 * 13, int(16 * math.log2(max(B, 2))) + 1)]
        K = max([_design_K(d, k, B)] + [_design_K(d, k, g) for g in grid if g <= B])
        for h in [x for x in H_CHOICES if x <= ch["H"]]:
            psi = ch["psi"] if h == ch["H"] else True
            if model_bytes(d, k, h, K, psi, True)[0] + 32 * row <= B and model_bytes(d, k, h, 1, psi, True)[0] <= 0.4 * B:
                ch = dict(H=h, psi=psi, skip=True)
                break
        else:
            ch = dict(H=8, psi=False, skip=True)
            while K > 1 and model_bytes(d, k, 8, K, False, True)[0] + 32 * row > B:
                K -= 1
    tot = model_bytes(d, k, ch["H"], K, ch["psi"], ch["skip"])[0]
    M = int((B - tot) // row)
    if M < 32:
        return None
    return {**ch, "K_max": int(K), "M": M, "model_bytes": int(tot), "row_bytes": int(row)}


# =====================================================================================================================
# Learner
# =====================================================================================================================
class REXLearner(BaseLearner):
    def __init__(self, in_dim: int, out_dim: int, kind: str = "regression", mode: str = "rex0",
                 budget_bytes: int = 1 << 20, H: Optional[int] = None, psi: Optional[bool] = None,
                 skip: bool = True, M: Optional[int] = None, K_max: Optional[int] = None, lr: float = 3e-3,
                 steps: int = 4, lam_x: float = 1e-8, lam_phi: float = 0.1, commit_every: int = 50,
                 val_mod: int = 5, gate: str = "repaired", gate_rel: float = 0.10, gate_bins: int = 8,
                 gate_min_val: int = 10, detector: str = "repaired", kmax_policy: str = "refuse", w: int = 4,
                 kappa: float = 0.5, h: float = 5.0, consec: int = 2, min_ctx_events: int = 4,
                 overlap_frac: float = 0.5, conflict_ratio: float = 2.0, max_rejects: int = 10, seed: int = 0,
                 name: Optional[str] = None):
        super().__init__()
        set_threads(1)
        if mode not in ("rex0", "rexc"):
            raise ValueError(mode)
        if gate not in ("repaired", "design", "off"):
            raise ValueError(gate)
        if detector not in ("repaired", "design"):
            raise ValueError(detector)
        if kmax_policy not in ("refuse", "evict"):
            raise ValueError(kmax_policy)
        self.in_dim, self.k_out, self.kind = int(in_dim), int(out_dim), kind
        cls = kind == "classification"
        rule = budget_rule(self.in_dim, self.k_out, int(budget_bytes), mode, cls, gate == "design")
        if rule is None and (H is None or M is None):
            raise ValueError(f"REX is excluded at budget {budget_bytes} B for d={in_dim}, k={out_dim} (DESIGN §3)")
        rule = rule or {}
        H = int(H if H is not None else rule["H"])
        psi = bool(psi if psi is not None else rule.get("psi", True))
        M = int(M if M is not None else rule["M"])
        K_max = int(K_max if K_max is not None else (rule.get("K_max", 1) if mode == "rexc" else 1))
        if mode == "rex0":
            K_max = 1
        self.cfg = dict(mode=mode, budget_bytes=int(budget_bytes), H=H, psi=psi, skip=bool(skip), M=M, K_max=K_max,
                        lr=float(lr), steps=int(steps), lam_x=float(lam_x), lam_phi=float(lam_phi),
                        commit_every=int(commit_every), val_mod=int(val_mod), gate=gate, gate_rel=float(gate_rel),
                        gate_bins=int(gate_bins), gate_min_val=int(gate_min_val), detector=detector,
                        kmax_policy=kmax_policy, w=int(w), kappa=float(kappa), h=float(h), consec=int(consec),
                        min_ctx_events=int(min_ctx_events), overlap_frac=float(overlap_frac),
                        conflict_ratio=float(conflict_ratio), max_rejects=int(max_rejects), seed=int(seed),
                        kind=kind, in_dim=self.in_dim, out_dim=self.k_out, rule=rule)
        variant = "repaired" if (gate == "repaired" and (mode == "rex0" or (detector == "repaired"
                                                                              and kmax_policy == "refuse"))) else \
            ("design" if gate == "design" and (mode == "rex0" or (detector == "design" and kmax_policy == "evict"))
             else f"gate={gate},det={detector},kmax={kmax_policy}")
        self.name = name or (f"rex[{'REX-0' if mode == 'rex0' else 'REX-C'},{variant},B={int(budget_bytes)},"
                             f"H={H},M={M}]")
        self.H, self.R, self.skip, self.M, self.K_max = H, (H if psi else 0), bool(skip), M, K_max
        self.D = (self.in_dim if self.skip else 0) + self.R + self.H + 1
        self.rng = np.random.default_rng(seed + 7919)
        prng = np.random.default_rng(seed + 104729)
        self.psiW = prng.standard_normal((self.in_dim, self.R)) / math.sqrt(self.in_dim)
        self.psib = prng.standard_normal(self.R) * 0.5
        gen = torch.Generator().manual_seed(int(seed))
        self.work = MLP(self.in_dim, (H, H), self.k_out * K_max, "relu", gen=gen)
        self.opt = torch.optim.Adam(self.work.parameters(), lr=float(lr))
        self.dep = self._snapshot_arrays()
        self.version = 0
        self.lam = np.concatenate([np.full(self.in_dim if self.skip else 0, lam_x),
                                   np.full(self.R + self.H, lam_phi), [lam_x]])
        self.ctx: list[Readout] = [Readout(self.D, self.k_out, self.lam)]
        self.cur = 0
        self.S, self.run_start, self.n_consec = 0.0, -1, 0
        self.react: dict = {}
        self.window: list = []                    # REX-C: [(event idx, arrival0, X, T)] of the current context
        self.archive = Archive(M, self.in_dim, self.k_out, cls, val_mod, store_wA=(gate == "design"))
        self.events, self.n_rows, self.rejects_in_row = 0, 0, 0
        self.overflow = False                     # REX-C, kmax_policy "refuse": library full, regime unabsorbed
        self.log = {"commits": 0, "rejects": 0, "rollbacks": 0, "attempts": 0, "spawns": 0, "reactivations": 0,
                    "merge_evictions": 0, "irreversible_losses": 0, "novelty_not_conflict": 0, "solve_failures": 0,
                    "over_capacity_refusals": 0, "unabsorbed_events": 0}
        self.manifest: list = [{"v": 0, "sha256": self._dep_sha(), "event": 0}]
        self.chain = ""
        self.gate_tail: list = []
        self.switch_log: list = []

    # ------------------------------------------------------------------------------------------------- encoders
    def _snapshot_arrays(self) -> dict:
        sd = self.work.state_dict()
        return {k: v.detach().cpu().numpy().copy() for k, v in sd.items() if k.startswith(("layers.0.", "layers.1."))}

    def _dep_sha(self) -> str:
        h = hashlib.sha256()
        for k in sorted(self.dep):
            h.update(k.encode())
            h.update(np.ascontiguousarray(self.dep[k]).tobytes())
        return h.hexdigest()

    @staticmethod
    def _phi(arrs: dict, x32: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            h = torch.as_tensor(x32)
            h = torch.relu(h @ torch.as_tensor(arrs["layers.0.weight"]).T + torch.as_tensor(arrs["layers.0.bias"]))
            h = torch.relu(h @ torch.as_tensor(arrs["layers.1.weight"]).T + torch.as_tensor(arrs["layers.1.bias"]))
        return h.double().numpy()

    def _feat(self, arrs: dict, x) -> np.ndarray:
        x32 = np.asarray(x, np.float32).reshape(-1, self.in_dim)
        x64 = x32.astype(np.float64)
        parts = [x64] if self.skip else []
        if self.R:
            parts.append(np.maximum(0.0, x64 @ self.psiW + self.psib))
        parts += [self._phi(arrs, x32), np.ones((len(x32), 1))]
        return np.concatenate(parts, 1)

    def _targets(self, y) -> np.ndarray:
        if self.kind == "classification":
            lab = np.asarray(y, np.int64).reshape(-1)
            t = np.zeros((len(lab), self.k_out))
            t[np.arange(len(lab)), lab] = 1.0
            return t
        return np.asarray(y, np.float64).reshape(len(y), self.k_out)

    # ------------------------------------------------------------------------------------------- REX-C detector
    def _var(self, c: int) -> float:
        R = self.ctx[c]
        if self.cfg["detector"] == "design":                  # prototype reading: prequential EMA of the context
            return max(R.sig2_ema if R.sig2_ema > 0 else 1.0, 1e-8)
        return R.detector_var()                               # repaired: EMA floored by the long-run residual

    def _ll(self, c: int, Z, T) -> float:
        R = self.ctx[c]
        s2 = self._var(c)
        r = float(((Z @ R.W - T) ** 2).sum())
        return -0.5 * r / s2 - 0.5 * T.size * math.log(s2)

    def _context_step(self, Z, T) -> Optional[int]:
        """DESIGN §1.3 step 2. Returns the context that absorbs this event, or None (kmax_policy "refuse": the event
        belongs to an over-capacity regime and is absorbed by NO readout). Units: kappa and h are per row.
        detector "design": sigma^2 = prequential EMA; spawn as soon as the CUSUM exceeds h (one event); no conflict
        test. detector "repaired" (ADV-EMP O2 / coordinator item 2): calibrated sigma^2 (EMA floored by the long-run
        residual), CUSUM above h on >= consec consecutive events AND the same-input conflict test (window inputs inside
        the archived support of the current context, and the local readout contradicts the archived targets there)."""
        if self.K_max <= 1:
            return 0
        c = self.cur
        b = len(Z)
        kap, hh = self.cfg["kappa"] * b, self.cfg["h"] * b
        ll = {k: self._ll(k, Z, T) for k in range(len(self.ctx))}
        if self.overflow:                                     # library full: serve the best readout, absorb nothing
            best = max(ll, key=lambda k: (ll[k], -k))
            R = self.ctx[best]
            mse = float(((Z @ R.W - T) ** 2).mean())
            self.cur = int(best)
            ref = R.sig2_ema if R.sig2_ema > 0 else self._var(best)   # stable noise level (EMA frozen under suspicion)
            if mse <= 2.0 * ref:                              # an existing regime explains the data again
                self.overflow_ok = getattr(self, "overflow_ok", 0) + 1
                if self.overflow_ok >= 2:
                    self.overflow, self.overflow_ok = False, 0
                    self._switch(best)
                    self.switch_log = (self.switch_log + [["overflow_end", self.events, int(best)]])[-32:]
                    return best
            else:
                self.overflow_ok = 0
            self.log["unabsorbed_events"] += 1
            return None
        if self.ctx[c].events < self.cfg["min_ctx_events"]:
            return c
        others = [k for k in ll if k != c]
        best = max(others, key=lambda k: (ll[k], -k)) if others else None
        if best is not None and ll[best] - ll[c] > kap:
            self.react = {best: self.react.get(best, 0) + 1}
            if self.react[best] >= 2:
                self.log["reactivations"] += 1
                self.switch_log = (self.switch_log + [["react", self.events, int(best)]])[-32:]
                self._switch(best)
                return best
        else:
            self.react = {}
        if len(self.window) >= 2:
            Xw = np.concatenate([e[2] for e in self.window])
            Zw = self._feat(self.dep, Xw)
            Tw = np.concatenate([e[3] for e in self.window])
            Rc = self.ctx[c]
            Lam = np.diag(self.lam)
            W_loc = _chol_solve(Lam + Zw.T @ Zw, Lam @ Rc.W + Zw.T @ Tw)
            self.train_flops += self.D ** 3 / 3.0 + 2.0 * len(Zw) * self.D ** 2
            s2 = self._var(c)
            llr = (float(((Z @ Rc.W - T) ** 2).sum()) - float(((Z @ W_loc - T) ** 2).sum())) / (2.0 * s2)
            prev = self.S
            self.S = max(0.0, self.S + llr - kap)
            if prev == 0.0 and self.S > 0.0:
                self.run_start = self.events
            self.n_consec = self.n_consec + 1 if self.S > hh else 0
            need = 1 if self.cfg["detector"] == "design" else self.cfg["consec"]
            if self.n_consec >= need:
                self.n_consec = 0
                if self.cfg["detector"] == "design" or self._conflict(c):
                    return self._spawn(c)
                self.log["novelty_not_conflict"] += 1
                self.S, self.run_start = 0.0, -1
        return c

    def _conflict(self, c: int) -> bool:
        """Same-input conflict test (SYN-SIMPLE candidate revision R1, ADV-EMP O2 (iii)): the window's inputs lie
        inside the archived support of context c (its PAST rows: the window's own rows are excluded) AND the local
        readout disagrees with the archived targets there. New but compatible data (new input region) is not a
        conflict."""
        a = self.archive
        first = min(e[1] for e in self.window) if self.window else self.n_rows
        idx = np.flatnonzero((a.tag[:a.size] == c) & (a.arr[:a.size] < first))
        if len(idx) < 8:
            return False                                  # no archived support: no same-input evidence, no spawn
        # local readout on the events since the CUSUM run start (the suspected change), anchored at W_c
        sub = [e for e in self.window if e[0] >= self.run_start] if self.run_start >= 0 else list(self.window)
        sub = sub or list(self.window)
        Zw = self._feat(self.dep, np.concatenate([e[2] for e in sub]))
        Tw = np.concatenate([e[3] for e in sub])
        Lam = np.diag(self.lam)
        W_loc = _chol_solve(Lam + Zw.T @ Zw, Lam @ self.ctx[c].W + Zw.T @ Tw)
        Za = self._feat(self.dep, a.x[idx])
        Ta = self._targets(a.y[idx]) if self.kind == "classification" else a.y[idx].astype(np.float64)
        sd = Za.std(0) + 1e-9
        Zs, Ws = Za / sd, Zw / sd
        sub = Zs[:: max(1, len(Zs) // 256)]
        d_aa = np.sqrt(np.maximum(((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1), 0.0))
        np.fill_diagonal(d_aa, np.inf)
        scale = float(np.median(d_aa.min(1)))
        d_wa = np.sqrt(np.maximum(((Ws[:, None, :] - Zs[None, :, :]) ** 2).sum(-1), 0.0))
        nn = d_wa.argmin(1)
        inside = d_wa[np.arange(len(Ws)), nn] <= 2.0 * scale
        self.train_flops += 3.0 * len(Ws) * len(Zs) * self.D
        if float(inside.mean()) < self.cfg["overlap_frac"]:
            return False
        nb = np.unique(nn[inside])
        Wc = self.ctx[c].W
        mse_loc = float(((Za[nb] @ W_loc - Ta[nb]) ** 2).mean())
        mse_cum = float(((Za[nb] @ Wc - Ta[nb]) ** 2).mean())
        return mse_loc > self.cfg["conflict_ratio"] * mse_cum and mse_loc - mse_cum > self._var(c)

    def _switch(self, k: int) -> None:
        self.cur = int(k)
        self.S, self.run_start, self.n_consec, self.window, self.react = 0.0, -1, 0, [], {}

    def _spawn(self, old: int) -> Optional[int]:
        if len(self.ctx) >= self.K_max:
            if self.cfg["kmax_policy"] == "refuse":           # never overwrite another regime's readout
                self.log["over_capacity_refusals"] += 1
                self.switch_log = (self.switch_log + [["refuse", self.events, int(old)]])[-32:]
                # the events absorbed during the detection delay are retracted from the current readout and their
                # archived rows leave every readout's rebuild (overflow tag = K_max)
                start = self.run_start if self.run_start >= 0 else self.events
                O = self.ctx[old]
                for ev, a0, X, T in [e for e in self.window if e[0] >= start]:
                    O.add(self._feat(self.dep, X), T, sign=-1.0)
                    O.events -= 1
                    arr = self.archive.arr[:self.archive.size]
                    for j in np.flatnonzero((arr >= a0) & (arr < a0 + len(X))
                                            & (self.archive.tag[:self.archive.size] == old)):
                        self.archive.retag(int(j), self.K_max)
                O.solve()
                self._switch(old)
                self.overflow, self.overflow_ok = True, 0
                self.log["unabsorbed_events"] += 1
                return None
            k = self._merge_evict(old)
        else:
            self.ctx.append(Readout(self.D, self.k_out, self.lam, self.events))
            k = len(self.ctx) - 1
        Wc = self.ctx[old].W.copy()
        new = self.ctx[k]
        new.B = np.diag(self.lam) @ Wc                    # Lambda W_cur anchor (DESIGN §1.3 step 2)
        start = self.run_start if self.run_start >= 0 else self.events
        moved = [e for e in self.window if e[0] >= start]
        O = self.ctx[old]
        for ev, a0, X, T in moved:                        # exact retraction (float64 tolerance)
            Z = self._feat(self.dep, X)
            O.add(Z, T, sign=-1.0)
            O.events -= 1
            new.add(Z, T)
            new.events += 1
            arr = self.archive.arr[:self.archive.size]
            for j in np.flatnonzero((arr >= a0) & (arr < a0 + len(X)) & (self.archive.tag[:self.archive.size] == old)):
                self.archive.retag(int(j), k)
        O.solve()
        new.solve()
        self.log["spawns"] += 1
        self.switch_log = (self.switch_log + [["spawn", self.events, int(k)]])[-32:]
        self._switch(k)
        self.window = moved
        return k

    def _merge_evict(self, old: int) -> int:
        """DESIGN K_max policy ("evict"): merge-evict the least-recently-used context (not the current one) into the
        context with the lowest prequential loss on its archived rows; its rows are re-tagged. IRREVERSIBLE loss."""
        cand = [k for k in range(len(self.ctx)) if k != old]
        ev = min(cand, key=lambda k: (self.ctx[k].last_used, k))
        a = self.archive
        idx = np.flatnonzero(a.tag[:a.size] == ev)
        rest = [k for k in range(len(self.ctx)) if k != ev]
        if len(idx):
            Za = self._feat(self.dep, a.x[idx])
            Ta = self._targets(a.y[idx]) if self.kind == "classification" else a.y[idx].astype(np.float64)
            near = min(rest, key=lambda k: (float(((Za @ self.ctx[k].W - Ta) ** 2).mean()), k))
        else:
            near = old
        N, E = self.ctx[near], self.ctx[ev]
        N.A, N.B, N.syy, N.n, N.events = N.A + E.A, N.B + E.B, N.syy + E.syy, N.n + E.n, N.events + E.events
        N.solve()
        for j in idx:
            a.retag(int(j), near)
        self.ctx[ev] = Readout(self.D, self.k_out, self.lam, self.events)
        self.log["merge_evictions"] += 1
        self.log["irreversible_losses"] += 1
        self.switch_log = (self.switch_log + [["merge_evict", self.events, int(ev), int(near)]])[-32:]
        return ev

    # ------------------------------------------------------------------------------------------------- learning
    def observe(self, x, y, task_id=None) -> None:
        """One public event. task_id is ignored."""
        X32 = np.asarray(x, np.float32).reshape(-1, self.in_dim)
        T = self._targets(y)
        b = len(X32)
        Z = self._feat(self.dep, X32)
        c = self._context_step(Z, T)
        if c is None:                                         # over-capacity regime (kmax_policy "refuse")
            self.n_rows += b
            self.n_observed += b
            self.events += 1
            if self.cfg["commit_every"] and self.events % self.cfg["commit_every"] == 0:
                self._try_commit()
            return
        C = self.ctx[c]
        if self.cfg["detector"] == "design" or self.S == 0.0:  # repaired: the noise EMA is frozen under suspicion
            C.update_ema(Z, T)
        C.add(Z, T)
        C.events += 1
        C.last_used = self.events
        try:
            C.solve()
        except np.linalg.LinAlgError:
            self.log["solve_failures"] += 1
        self.log["solve_failures"] = max(self.log["solve_failures"], sum(r.fail for r in self.ctx))
        self.train_flops += b * self.D ** 2 + self.D ** 3 / 3.0
        if self.K_max > 1:
            self.window = (self.window + [(self.events, self.n_rows, X32.copy(), T.copy())])[-self.cfg["w"]:]
        # encoder: s Adam steps on incoming NON-validation rows + as many archive rows (V excluded) (ADV-FAIR O4)
        arrival = self.n_rows + np.arange(b)
        keep = ~self.archive.is_val(arrival)
        Xin, yin = X32[keep], np.asarray(y)[keep]
        tr = self.archive.train_idx(self.K_max)
        n_par = sum(p.numel() for p in self.work.parameters())
        for _ in range(self.cfg["steps"]):
            Xb = [torch.as_tensor(Xin)]
            Yb = [self._torch_targets(yin)]
            tg = [np.full(len(Xin), c)]
            if len(tr):
                j = tr[self.rng.integers(0, len(tr), b)]
                Xb.append(torch.as_tensor(self.archive.x[j]))
                Yb.append(self._torch_targets(self.archive.y[j]))
                tg.append(self.archive.tag[j].astype(np.int64))
            Xt, Yt, tgt = torch.cat(Xb), torch.cat(Yb), np.concatenate(tg)
            if len(Xt) == 0:
                break
            self.opt.zero_grad(set_to_none=True)
            out = self.work(Xt).view(len(Xt), self.K_max, self.k_out)[torch.arange(len(Xt)),
                                                                        torch.as_tensor(tgt, dtype=torch.long)]
            loss = F.cross_entropy(out, Yt) if self.kind == "classification" else F.mse_loss(out, Yt)
            loss.backward()
            self.opt.step()
            self.train_flops += 6.0 * n_par * len(Xt)
        yy = np.asarray(y, np.int64).reshape(-1) if self.kind == "classification" else T.astype(np.float32)
        self.archive.insert(X32, yy, c, self.n_rows, self.rng)
        self.n_rows += b
        self.n_observed += b
        self.events += 1
        if self.cfg["commit_every"] and self.events % self.cfg["commit_every"] == 0:
            self._try_commit()

    def _torch_targets(self, y):
        if self.kind == "classification":
            return torch.as_tensor(np.asarray(y, np.int64).reshape(-1))
        return torch.as_tensor(np.asarray(y, np.float32).reshape(-1, self.k_out))

    def end_task(self, task_id=None) -> None:
        return None

    # ---------------------------------------------------------------------------------------------- commit gate
    def _rebuild(self, Z: np.ndarray, T: np.ndarray, w: np.ndarray, tags: np.ndarray) -> tuple:
        K = len(self.ctx)
        A = [np.zeros((self.D, self.D)) for _ in range(K)]
        B = [np.zeros((self.D, self.k_out)) for _ in range(K)]
        syy, n = [0.0] * K, [0.0] * K
        for k in range(K):
            m = tags == k
            if m.any():
                Zk = Z[m] * w[m, None]
                A[k], B[k] = Zk.T @ Z[m], Zk.T @ T[m]
                syy[k] = float((w[m, None] * T[m] * T[m]).sum())
                n[k] = float(w[m].sum())
        return A, B, syy, n

    def _try_commit(self) -> None:
        """DESIGN §1.3 step 6; three gate variants (all score the candidate by exact weighted-ridge LOO on the
        validation slice V, which no encoder gradient step ever saw):
          "design"   (faithful): old = the CURRENT deployed statistics (exact stream sums, LOO weight w^A), candidate =
                     HT rebuild from the archive; accept iff mean LOO does not increase AND each of 8 equal-count
                     arrival bins has candidate <= 1.10 x old.
          "repaired" (main arm; ADV-EMP O1, coordinator item 1): SYMMETRIC — old and candidate both rebuilt from the
                     archive with the same HT weights — and ONE aggregate held-out test (mean LOO does not
                     increase), no per-bin veto.
          "off"      every candidate is accepted (ablation arm (b) of ADV-EMP §5)."""
        a = self.archive
        n = a.size
        if n < 20:
            return
        self.log["attempts"] += 1
        X = a.x[:n]
        T = self._targets(a.y[:n]) if self.kind == "classification" else a.y[:n].astype(np.float64)
        tags = a.tag[:n].astype(np.int64)
        w = a.ht_weights()
        cand = self._snapshot_arrays()
        Zc = self._feat(cand, X)
        Ac, Bc, syc, nc = self._rebuild(Zc, T, w, tags)
        val = a.is_val(a.arr[:n])
        n_par = sum(p.numel() for p in self.work.parameters())
        self.train_flops += 2.0 * 2 * n * n_par / max(self.K_max, 1) + len(self.ctx) * (n * self.D ** 2
                                                                                         + self.D ** 3 / 3.0)
        g = self.cfg["gate"]
        accept, info = True, {"event": self.events, "n_val": int(val.sum()), "gate": g}
        if g != "off" and val.sum() >= self.cfg["gate_min_val"]:
            vi = np.flatnonzero(val)
            Zo = self._feat(self.dep, X[vi])
            if g == "repaired":
                Zo_all = self._feat(self.dep, X)
                Ao, Bo, _, _ = self._rebuild(Zo_all, T, w, tags)
                wo = w
            else:
                Ao = [r.A for r in self.ctx]
                Bo = [r.B for r in self.ctx]
                wo = a.wA[:n]
            lo, lc = np.zeros(len(vi)), np.zeros(len(vi))
            for k in np.unique(tags[vi]):
                m = tags[vi] == k
                rows = vi[m]
                lo[m] = weighted_loo(Zo[m], T[rows], wo[rows], Ao[k], Bo[k], self.lam)
                lc[m] = weighted_loo(Zc[rows], T[rows], w[rows], Ac[k], Bc[k], self.lam)
            self.train_flops += 4.0 * len(vi) * self.D ** 2
            info.update(old=float(lo.mean()), cand=float(lc.mean()))
            accept = bool(lc.mean() <= lo.mean())
            if g == "design":
                order = np.argsort(a.arr[:n][vi], kind="stable")
                bins = [bb for bb in np.array_split(order, min(self.cfg["gate_bins"], len(order))) if len(bb)]
                worst = max((lc[bb].mean() - lo[bb].mean()) / max(lo[bb].mean(), 1e-12) for bb in bins)
                info.update(worst_bin_rel=float(worst), bins=len(bins))
                accept = accept and worst <= self.cfg["gate_rel"]
        info["accept"] = accept
        self.gate_tail = (self.gate_tail + [info])[-16:]
        if accept:
            self.dep = cand
            for k in range(len(self.ctx)):
                R = self.ctx[k]
                R.A, R.B, R.syy, R.n = Ac[k], Bc[k], syc[k], nc[k]
                try:
                    R.solve()
                except np.linalg.LinAlgError:
                    self.log["solve_failures"] += 1
            if a.wA is not None:
                a.wA[:n] = w
            self.window, self.S, self.run_start, self.n_consec = [], 0.0, -1, 0
            self.version += 1
            self.log["commits"] += 1
            self.rejects_in_row = 0
            entry = {"v": self.version, "sha256": self._dep_sha(), "event": self.events}
            self.manifest.append(entry)
            if len(self.manifest) > 16:                    # older entries hashed into the chain digest
                old = self.manifest.pop(0)
                self.chain = hashlib.sha256((self.chain + json.dumps(old, sort_keys=True)).encode()).hexdigest()
        else:
            self.log["rejects"] += 1
            self.rejects_in_row += 1
            if self.rejects_in_row >= self.cfg["max_rejects"]:    # roll E_w back to E_v with fresh Adam moments
                sd = self.work.state_dict()
                for k2, v in self.dep.items():
                    sd[k2] = torch.as_tensor(v.copy())
                self.work.load_state_dict(sd)
                self.opt = torch.optim.Adam(self.work.parameters(), lr=self.cfg["lr"])
                self.rejects_in_row = 0
                self.log["rollbacks"] += 1

    # ------------------------------------------------------------------------------------------------- inference
    def predict(self, x, task_id=None) -> np.ndarray:
        Z = self._feat(self.dep, x)
        return Z @ self.ctx[self.cur].W

    def predict_uncertainty(self, x) -> dict:
        Z = self._feat(self.dep, x)
        R = self.ctx[self.cur]
        return {"mean": Z @ R.W, "var": R.resid_var() * (1.0 + R.leverage(Z))}

    # ----------------------------------------------------------------------------------------------- persistence
    def state_dict(self) -> dict:
        osd = self.opt.state_dict()
        opt_state = {}
        for pid, st in sorted(osd["state"].items()):
            opt_state[str(pid)] = {kk: (v.detach().cpu().numpy().copy() if torch.is_tensor(v) else v)
                                   for kk, v in st.items()}
        return {"format": "clr.candidates.rex/1", "config_json": json.dumps(self.cfg, sort_keys=True, default=str),
                "psiW": self.psiW.copy(), "psib": self.psib.copy(), "lam": self.lam.copy(),
                "work": {k: v.detach().cpu().numpy().copy() for k, v in self.work.state_dict().items()},
                "opt": opt_state, "dep": {k: v.copy() for k, v in self.dep.items()}, "version": int(self.version),
                "ctx": [r.state() for r in self.ctx], "cur": int(self.cur), "S": float(self.S),
                "run_start": int(self.run_start), "n_consec": int(self.n_consec),
                "react": {str(k): int(v) for k, v in self.react.items()},
                "window": [{"e": int(e), "a0": int(a0), "X": X, "T": T} for e, a0, X, T in self.window],
                "archive": self.archive.state(),
                "rng": json.dumps(self.rng.bit_generator.state, default=str),
                "events": int(self.events), "n_rows": int(self.n_rows), "n_observed": int(self.n_observed),
                "rejects_in_row": int(self.rejects_in_row), "train_flops": float(self.train_flops),
                "overflow": bool(self.overflow), "overflow_ok": int(getattr(self, "overflow_ok", 0)),
                "log": json.dumps(self.log, sort_keys=True), "manifest": json.dumps(self.manifest),
                "chain": self.chain, "gate_tail": json.dumps(self.gate_tail, default=float),
                "switch_log": json.dumps(self.switch_log)}

    def load_state_dict(self, sd: dict) -> None:
        if sd.get("format") != "clr.candidates.rex/1":
            raise ValueError("not a REX state")
        if json.loads(sd["config_json"]) != json.loads(json.dumps(self.cfg, sort_keys=True, default=str)):
            raise ValueError("refusing to load: REX configuration differs")
        self.psiW, self.psib = np.array(sd["psiW"], np.float64), np.array(sd["psib"], np.float64)
        self.lam = np.array(sd["lam"], np.float64)
        self.work.load_state_dict({k: torch.as_tensor(np.array(v)) for k, v in sd["work"].items()})
        self.opt = torch.optim.Adam(self.work.parameters(), lr=self.cfg["lr"])
        if sd["opt"]:
            osd = self.opt.state_dict()
            osd["state"] = {int(pid): {kk: (torch.as_tensor(np.array(v)) if isinstance(v, np.ndarray) else v)
                                       for kk, v in st.items()} for pid, st in sd["opt"].items()}
            self.opt.load_state_dict(osd)
        self.dep = {k: np.array(v, np.float32) for k, v in sd["dep"].items()}
        self.version = int(sd["version"])
        self.ctx = [Readout.from_state(r) for r in sd["ctx"]]
        self.cur, self.S = int(sd["cur"]), float(sd["S"])
        self.run_start, self.n_consec = int(sd["run_start"]), int(sd["n_consec"])
        self.react = {int(k): int(v) for k, v in sd["react"].items()}
        self.window = [(int(e["e"]), int(e["a0"]), np.array(e["X"], np.float32), np.array(e["T"], np.float64))
                       for e in sd["window"]]
        self.archive = Archive.from_state(sd["archive"])
        st = json.loads(sd["rng"])
        st["state"] = {k: int(v) for k, v in st["state"].items()}
        st["has_uint32"], st["uinteger"] = int(st["has_uint32"]), int(st["uinteger"])
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = st
        self.events, self.n_rows, self.n_observed = int(sd["events"]), int(sd["n_rows"]), int(sd["n_observed"])
        self.rejects_in_row, self.train_flops = int(sd["rejects_in_row"]), float(sd["train_flops"])
        self.overflow, self.overflow_ok = bool(sd["overflow"]), int(sd["overflow_ok"])
        self.log, self.manifest = json.loads(sd["log"]), json.loads(sd["manifest"])
        self.chain, self.gate_tail = str(sd["chain"]), json.loads(sd["gate_tail"])
        self.switch_log = json.loads(sd["switch_log"])

    # ------------------------------------------------------------------------------------------------ accounting
    def formula_bytes(self) -> int:
        return int(model_bytes(self.in_dim, self.k_out, self.H, len(self.ctx), self.R > 0, self.skip)[0]
                   + self.M * row_bytes(self.in_dim, self.k_out, self.kind == "classification",
                                        self.cfg["gate"] == "design"))

    def resources(self) -> dict:
        sd = self.state_dict()
        arr = nbytes_of(sd)
        txt = sum(len(v) for v in sd.values() if isinstance(v, str))
        n_par = sum(p.numel() for p in self.work.parameters())
        return {"n_params_total": int(n_par + sum(r.W.size for r in self.ctx)),
                "n_params_active": int(self.H * (self.in_dim + 1) + self.H * (self.H + 1) + self.D * self.k_out),
                "persistent_bytes": int(arr + txt), "formula_bytes": self.formula_bytes(),
                "budget_bytes": int(self.cfg["budget_bytes"]), "stored_samples": int(self.archive.size),
                "train_flops": float(self.train_flops), "version": int(self.version), "contexts": len(self.ctx),
                **{k: int(v) for k, v in self.log.items()},
                "notes": "train_flops counts encoder steps + readout accumulation + solves + commits + LOO (ADV-FAIR O2)"}

    def integrity_manifest(self) -> dict:
        """Immutable units only: psi, Lambda and every committed version's digest record (the deployed encoder of
        version v has digest manifest[v]; current E_v bytes are checked against it in diagnostics)."""
        from ...verify import _digest_lines, _leaf_digest, _select, flatten_tree
        flat = flatten_tree({"psiW": self.psiW, "psib": self.psib, "lam": self.lam})
        units = [{"name": "psi_and_lambda", "keys": ["psiW", "psib", "lam"]}]
        for u in units:
            sel = _select(flat, u["keys"])
            u["digest"] = _digest_lines({k: _leaf_digest(v) for k, v in sel.items()})
        return {"protected": units, "deterministic": True,
                "deployed_version": int(self.version), "deployed_sha256": self._dep_sha(),
                "deployed_matches_manifest": self._dep_sha() == self.manifest[-1]["sha256"]}

    def diagnostics(self, x=None) -> dict:
        return {"name": self.name, "version": self.version, "contexts": len(self.ctx), "cur": self.cur,
                "log": dict(self.log), "gate_tail": self.gate_tail[-8:], "switch_log": self.switch_log[-16:],
                "archive_size": int(self.archive.size), "rule": self.cfg["rule"],
                "deployed_matches_manifest": self._dep_sha() == self.manifest[-1]["sha256"]}


def _chol_solve(A, B):
    from scipy import linalg as sla
    lam = 0.0
    for _ in range(12):
        try:
            cf = sla.cho_factor(A + lam * np.eye(len(A)), lower=True, check_finite=True)
            return sla.cho_solve(cf, B, check_finite=False)
        except (np.linalg.LinAlgError, ValueError):
            lam = max(lam * 10.0, 1e-10 * float(np.trace(A)) / len(A))
    raise np.linalg.LinAlgError("local readout solve failed")


# =====================================================================================================================
# evalx factories
# =====================================================================================================================
def _mk(public_spec: dict, mode: str, seed: int, kw: dict) -> REXLearner:
    set_threads(1)
    return REXLearner(int(public_spec["in_dim"]), int(public_spec["out_dim"]), public_spec["kind"], mode=mode,
                      seed=seed, **kw)


def build_rex0(public_spec: dict, seed: int = 0, **kw) -> REXLearner:
    """REX-0 (static query model, one readout)."""
    return _mk(public_spec, "rex0", seed, kw)


def build_rexc(public_spec: dict, seed: int = 0, **kw) -> REXLearner:
    """REX-C (readout library + change detector; current-context query model). Separately named arm. Repaired
    components by default (gate, detector, kmax_policy "refuse")."""
    return _mk(public_spec, "rexc", seed, kw)


def build_rex0_design(public_spec: dict, seed: int = 0, **kw) -> REXLearner:
    """REX-0 with the frozen design's commit gate (faithful variant, for comparison with the repaired main arm)."""
    kw = {"gate": "design", **kw}
    return _mk(public_spec, "rex0", seed, kw)


def build_rexc_design(public_spec: dict, seed: int = 0, **kw) -> REXLearner:
    """REX-C with the frozen design's gate, detector and K_max policy (faithful variant)."""
    kw = {"gate": "design", "detector": "design", "kmax_policy": "evict", **kw}
    return _mk(public_spec, "rexc", seed, kw)
