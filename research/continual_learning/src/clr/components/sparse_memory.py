"""Component G probe (DIRECTIVE Part 5 §19): a sparse high-dimensional analytic memory with STRUCTURED co-activation
versus equal-budget plain hash map, nearest neighbours, dense random-feature ridge and MLP + replay.

Every learner is configured from ONE number, ``budget_bytes``, by a documented deterministic rule fixed before the run,
and reports ``persistent_bytes`` = everything needed to resume after a restart (E-B12 accounting, strict: feature /
router weights are PERSISTED and counted, not regenerated from seeds). ``resources()`` also reports capacity
diagnostics (cells, loads, saturated cells, effective rank, collisions, misses).

RoutedAnalyticMemory (the Component G candidate; H1's routed block memory, R2-NUM-hardened)
  x -> cell r(x) = bits of sign(x . p_k), k < bits (LSH router; projections computed with ``canonical_matmul``, an
  exactly rounded fsum dot product, so routing is independent of query batching — R2-NUM on H1 N4a found O(1)
  prediction changes when the router's dot product changes summation order; inputs within a rounding margin of a
  hyperplane are COUNTED as router hazards) ; z = e_r (x) phi_b(x) with phi_b = [relu(x W + c), 1] (b features).
  Exact per-cell ridge statistics (S_r, B_r) and persisted W_r = (S_r + lam I)^{-1} B_r; cells are allocated LAZILY on
  first write (dynamic allocation). Exactness: joint ridge on the D = 2^bits * b dimensional routed feature map
  [THM-src H1 T1/T2a; the statistic is block-diagonal so the per-cell solve IS the joint solve]. Storage: per touched
  cell b(b+1)/2 + 2 b m numbers — linear in D, not quadratic. Interference: a write changes predictions only in its own
  cell (bitwise: other cells' arrays are never touched) [THM-src H1 T4(i), T7].
  Budget rule: b = 16 if budget < 64 KiB else 32; bits = largest integer <= 16 with
  fixed_bytes + 2^bits * cell_bytes <= 0.95 budget  (so the maximum over the run is within budget by construction).

HashMapMemory ("plain hash map"): signature = sig_bits signs of random projections; table signature -> value
  (last write wins; FIFO eviction at capacity); miss -> uniform scores / running mean. Entry = 8-byte signature +
  value (1 byte class label, or 8 m bytes); capacity = (budget - projection bytes) / entry bytes.
KNNMemory: reservoir of raw (key float32, value) rows; capacity = budget / row bytes; k-NN vote / mean.
DenseRFRidge: dense relu random features, exact ridge; persisted packed upper-triangular S, B, W and feature weights;
  D = largest with 8 (D(D+1)/2 + 2 D m + (in+1) D) <= budget.
Replay: clr.neural_replay.Replay (MLP + reservoir replay) sized by BENCH's rule clr.bench.calibrate.budget_specs at
  0.9 x budget (hidden from a fixed ladder, buffer fills the rest); its max bytes are checked post hoc.
"""
from __future__ import annotations

import json
import math
from typing import Optional

import numpy as np
from scipy import linalg as sla

from ..core import BaseLearner
from .exact_sum import canonical_matmul

Array = np.ndarray
EPS = np.finfo(np.float64).eps


def _onehot(y: Array, C: int) -> Array:
    Y = np.zeros((len(y), C))
    Y[np.arange(len(y)), np.asarray(y, int).ravel()] = 1.0
    return Y


class _Mem(BaseLearner):
    def __init__(self, in_dim: int, out_dim: int, kind: str, seed: int, budget_bytes: int):
        super().__init__()
        self.in_dim, self.out_dim, self.kind = int(in_dim), int(out_dim), kind
        self.seed, self.budget = int(seed), int(budget_bytes)
        self.cls = kind == "classification"

    def _targets(self, y) -> Array:
        if self.cls:
            return _onehot(np.asarray(y).ravel(), self.out_dim)
        return np.asarray(y, np.float64).reshape(-1, self.out_dim)


# =====================================================================================================================
class RoutedAnalyticMemory(_Mem):
    def __init__(self, in_dim, out_dim, kind="classification", seed=0, budget_bytes=262144, b: Optional[int] = None,
                 bits: Optional[int] = None, lam: float = 1e-3, feat_scale: float = 1.0):
        super().__init__(in_dim, out_dim, kind, seed, budget_bytes)
        self.lam, self.feat_scale = float(lam), float(feat_scale)
        self.b = int(b) if b else (16 if budget_bytes < 65536 else 32)
        m = self.out_dim
        self.cell_bytes = 8 * (self.b * (self.b + 1) // 2 + 2 * self.b * m) + 16
        rng = np.random.default_rng(self.seed)
        fixed_guess = 8 * (in_dim * (self.b - 1) + (self.b - 1) + in_dim * 16) + 256
        if bits is None:
            avail = 0.95 * budget_bytes - fixed_guess
            bits = int(np.clip(math.floor(math.log2(max(avail / self.cell_bytes, 1.0))), 0, 16))
        self.bits = int(bits)
        self.P = rng.standard_normal((in_dim, max(self.bits, 1)))[:, :self.bits].copy()
        self.Wf = rng.standard_normal((in_dim, self.b - 1)) * (feat_scale / np.sqrt(in_dim))
        self.cf = rng.standard_normal(self.b - 1) * 0.5 * feat_scale
        self.cells: dict[int, dict] = {}
        self.hazards = 0
        self.name = f"routed[b={self.b},bits={self.bits}]"

    # -- routing ------------------------------------------------------------------------------------------------------
    def route(self, x) -> Array:
        """evalx optional extension (PROTOCOL §1): the routing decision (cell id) per input."""
        return self._route(np.asarray(x, np.float64).reshape(-1, self.in_dim))[0]

    def _route(self, x: Array) -> tuple[Array, Array]:
        if self.bits == 0:
            return np.zeros(len(x), int), np.zeros(len(x), bool)
        H = canonical_matmul(x, self.P)                       # batch-invariant, order-invariant dot products
        thr = 64 * EPS * np.linalg.norm(x, axis=1)[:, None] * np.linalg.norm(self.P, axis=0)[None] * np.sqrt(
            self.in_dim)
        hazard = (np.abs(H) <= thr).any(axis=1)
        r = ((H > 0).astype(np.int64) * (1 << np.arange(self.bits))[None]).sum(axis=1)
        return r, hazard

    def phi(self, x: Array) -> Array:
        return np.concatenate([np.maximum(0.0, x @ self.Wf + self.cf), np.ones((len(x), 1))], 1)

    # -- learning -----------------------------------------------------------------------------------------------------
    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        Y = self._targets(y)
        r, hz = self._route(x)
        self.hazards += int(hz.sum())
        Z = self.phi(x)
        for c in np.unique(r):
            idx = r == c
            cell = self.cells.get(int(c))
            if cell is None:
                cell = {"S": np.zeros((self.b, self.b)), "B": np.zeros((self.b, self.out_dim)),
                        "W": np.zeros((self.b, self.out_dim)), "n": 0}
                self.cells[int(c)] = cell
            Zc = Z[idx]
            cell["S"] = cell["S"] + Zc.T @ Zc
            cell["B"] = cell["B"] + Zc.T @ Y[idx]
            cell["n"] += int(idx.sum())
            A = cell["S"] + self.lam * np.eye(self.b)
            # persisted, never re-solved; C-contiguous so the in-memory and the reloaded W take the same BLAS path
            # (cho_solve returns Fortran order: the layout alone changed the last bits of predictions after reload)
            cell["W"] = np.ascontiguousarray(sla.cho_solve(sla.cho_factor(A, lower=True), cell["B"]))
        self.n_observed += len(x)
        self.train_flops += 2.0 * len(x) * self.b * (self.b + self.out_dim) + len(np.unique(r)) * self.b ** 3 / 3

    def predict(self, x, task_id=None):
        x = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        r, _ = self._route(x)
        Z = self.phi(x)
        out = np.zeros((len(x), self.out_dim))
        for c in np.unique(r):
            cell = self.cells.get(int(c))
            if cell is not None:
                idx = r == c
                out[idx] = Z[idx] @ cell["W"]
        return out

    # -- persistence / accounting ---------------------------------------------------------------------------------------
    def state_dict(self) -> dict:
        iu = np.triu_indices(self.b)
        keys = sorted(self.cells)
        return {"config": json.dumps({"b": self.b, "bits": self.bits, "lam": self.lam, "feat_scale": self.feat_scale,
                                      "budget": self.budget}),
                "P": self.P, "Wf": self.Wf, "cf": self.cf, "hazards": int(self.hazards),
                "n_observed": int(self.n_observed), "cell_ids": np.asarray(keys, np.int64),
                "S_packed": (np.asarray([self.cells[k]["S"][iu] for k in keys]) if keys
                             else np.zeros((0, len(iu[0])))),
                "B": (np.asarray([self.cells[k]["B"] for k in keys]) if keys
                      else np.zeros((0, self.b, self.out_dim))),
                "W": (np.asarray([self.cells[k]["W"] for k in keys]) if keys
                      else np.zeros((0, self.b, self.out_dim))),
                "n": np.asarray([self.cells[k]["n"] for k in keys], np.int64)}

    def load_state_dict(self, sd: dict) -> None:
        cfg = json.loads(sd["config"])
        self.b, self.bits, self.lam = int(cfg["b"]), int(cfg["bits"]), float(cfg["lam"])
        self.P, self.Wf, self.cf = np.array(sd["P"]), np.array(sd["Wf"]), np.array(sd["cf"])
        self.hazards, self.n_observed = int(sd["hazards"]), int(sd["n_observed"])
        iu = np.triu_indices(self.b)
        self.cells = {}
        for t, k in enumerate(np.asarray(sd["cell_ids"]).tolist()):
            S = np.zeros((self.b, self.b))
            S[iu] = sd["S_packed"][t]
            S = S + np.triu(S, 1).T
            self.cells[int(k)] = {"S": S, "B": np.array(sd["B"][t]), "W": np.array(sd["W"][t]),
                                  "n": int(sd["n"][t])}

    def resources(self) -> dict:
        fixed = 8 * (self.P.size + self.Wf.size + self.cf.size) + 256
        pb = fixed + len(self.cells) * self.cell_bytes
        ranks = [int(np.linalg.matrix_rank(c["S"], tol=1e-9 * max(np.abs(c["S"]).max(), 1e-300)))
                 for c in self.cells.values()]
        loads = [c["n"] for c in self.cells.values()]
        D = (2 ** self.bits) * self.b
        return {"n_params_total": int(D * self.out_dim), "n_params_active": int(self.b * self.out_dim),
                "persistent_bytes": int(pb), "stored_samples": 0, "train_flops": float(self.train_flops),
                "budget_bytes": self.budget, "within_budget": bool(pb <= self.budget),
                "diag": {"D": D, "cells_total": 2 ** self.bits, "cells_touched": len(self.cells), "b": self.b,
                         "effective_rank_sum": int(sum(ranks)),
                         "saturated_cells": int(sum(r >= self.b for r in ranks)),
                         "load_mean": float(np.mean(loads)) if loads else 0.0,
                         "load_max": int(max(loads)) if loads else 0, "router_hazards": int(self.hazards)},
                "notes": "exact per-cell ridge (block-diagonal statistic); W persisted; canonical routing"}


# =====================================================================================================================
class HashMapMemory(_Mem):
    def __init__(self, in_dim, out_dim, kind="classification", seed=0, budget_bytes=262144, sig_bits: int = 16):
        super().__init__(in_dim, out_dim, kind, seed, budget_bytes)
        self.sig_bits = int(sig_bits)
        self.P = np.random.default_rng(seed).standard_normal((in_dim, self.sig_bits))
        self.entry_bytes = 8 + (1 if self.cls else 8 * out_dim)
        self.capacity = max(0, (budget_bytes - 8 * self.P.size - 256) // self.entry_bytes)
        self.table: dict[int, Array] = {}
        self.order: list[int] = []
        self.overwrite_collisions = 0
        self.evictions = 0
        self.misses = 0
        self.queries = 0
        self.ysum = np.zeros(out_dim)
        self.ycount = 0
        self.name = f"hashmap[bits={self.sig_bits},cap={self.capacity}]"

    def sig(self, x: Array) -> Array:
        H = canonical_matmul(x, self.P)
        return ((H > 0).astype(np.int64) * (1 << np.arange(self.sig_bits))[None]).sum(axis=1)

    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        Y = self._targets(y)
        self.ysum += Y.sum(0)
        self.ycount += len(Y)
        for s, v in zip(self.sig(x).tolist(), Y):
            old = self.table.get(s)
            if old is not None:
                if not np.array_equal(old, v):
                    self.overwrite_collisions += 1
                self.table[s] = v
                continue
            if self.capacity == 0:
                continue
            if len(self.table) >= self.capacity:
                ev = self.order.pop(0)
                del self.table[ev]
                self.evictions += 1
            self.table[s] = v
            self.order.append(s)
        self.n_observed += len(x)

    def predict(self, x, task_id=None):
        x = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        default = (np.full(self.out_dim, 1.0 / self.out_dim) if self.cls
                   else self.ysum / max(self.ycount, 1))
        out = np.empty((len(x), self.out_dim))
        for i, s in enumerate(self.sig(x).tolist()):
            v = self.table.get(s)
            out[i] = default if v is None else v
        return out

    def state_dict(self) -> dict:
        keys = np.asarray(self.order, np.int64)
        vals = (np.asarray([self.table[k] for k in self.order]) if self.order
                else np.zeros((0, self.out_dim)))
        return {"P": self.P, "keys": keys, "vals": vals, "counters": np.array(
            [self.overwrite_collisions, self.evictions, self.n_observed, self.ycount], np.int64),
            "ysum": self.ysum, "config": json.dumps({"sig_bits": self.sig_bits, "budget": self.budget})}

    def load_state_dict(self, sd: dict) -> None:
        self.P = np.array(sd["P"])
        self.order = np.asarray(sd["keys"]).tolist()
        self.table = {k: np.array(v) for k, v in zip(self.order, np.asarray(sd["vals"]))}
        c = np.asarray(sd["counters"])
        self.overwrite_collisions, self.evictions, self.n_observed, self.ycount = (int(v) for v in c)
        self.ysum = np.array(sd["ysum"])

    def resources(self) -> dict:
        pb = 8 * self.P.size + 256 + len(self.table) * self.entry_bytes + 8 * self.out_dim
        return {"n_params_total": 0, "n_params_active": 0, "persistent_bytes": int(pb),
                "stored_samples": len(self.table), "train_flops": 0.0, "budget_bytes": self.budget,
                "within_budget": bool(pb <= self.budget),
                "diag": {"entries": len(self.table), "capacity": int(self.capacity),
                         "overwrite_collisions": int(self.overwrite_collisions), "evictions": int(self.evictions),
                         "sig_bits": self.sig_bits},
                "notes": "plain LSH-signature hash map, last write wins, FIFO eviction, miss -> uniform/mean"}


# =====================================================================================================================
class KNNMemory(_Mem):
    def __init__(self, in_dim, out_dim, kind="classification", seed=0, budget_bytes=262144, k: int = 1):
        super().__init__(in_dim, out_dim, kind, seed, budget_bytes)
        self.k = int(k)
        self.row_bytes = 4 * in_dim + (1 if self.cls else 4 * out_dim)
        self.capacity = max(1, (budget_bytes - 256) // self.row_bytes)
        self.X = np.zeros((0, in_dim), np.float32)
        self.Y = np.zeros((0, out_dim), np.float32)
        self.n_seen = 0
        self.rng = np.random.default_rng(seed)
        self.name = f"knn[k={self.k},cap={self.capacity}]"

    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float64).reshape(-1, self.in_dim).astype(np.float32)
        Y = self._targets(y).astype(np.float32)
        for i in range(len(x)):
            self.n_seen += 1
            if len(self.X) < self.capacity:
                self.X = np.vstack([self.X, x[i:i + 1]])
                self.Y = np.vstack([self.Y, Y[i:i + 1]])
            else:
                j = int(self.rng.integers(0, self.n_seen))
                if j < self.capacity:
                    self.X[j], self.Y[j] = x[i], Y[i]
        self.n_observed += len(x)

    def predict(self, x, task_id=None):
        x = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        if len(self.X) == 0:
            return np.zeros((len(x), self.out_dim))
        Xs = self.X.astype(np.float64)
        out = np.empty((len(x), self.out_dim))
        kn = min(self.k, len(Xs))
        for s in range(0, len(x), 256):
            q = x[s:s + 256]
            d2 = (q ** 2).sum(1)[:, None] - 2 * q @ Xs.T + (Xs ** 2).sum(1)[None]
            idx = np.argsort(d2, axis=1, kind="stable")[:, :kn]
            out[s:s + 256] = self.Y[idx].astype(np.float64).mean(axis=1)
        return out

    def state_dict(self) -> dict:
        return {"X": self.X, "Y": self.Y, "n_seen": int(self.n_seen), "n_observed": int(self.n_observed),
                "rng": json.dumps(self.rng.bit_generator.state), "config": json.dumps({"k": self.k})}

    def load_state_dict(self, sd: dict) -> None:
        self.X, self.Y = np.array(sd["X"], np.float32), np.array(sd["Y"], np.float32)
        self.n_seen, self.n_observed = int(sd["n_seen"]), int(sd["n_observed"])
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = json.loads(sd["rng"])

    def resources(self) -> dict:
        pb = 256 + len(self.X) * self.row_bytes
        return {"n_params_total": 0, "n_params_active": 0, "persistent_bytes": int(pb),
                "stored_samples": int(len(self.X)), "train_flops": 0.0, "budget_bytes": self.budget,
                "within_budget": bool(pb <= self.budget),
                "diag": {"stored": int(len(self.X)), "capacity": int(self.capacity),
                         "dropped": int(max(0, self.n_seen - len(self.X)))},
                "notes": "reservoir of raw float32 keys (labels as 1 byte / float32 values)"}


# =====================================================================================================================
class DenseRFRidge(_Mem):
    def __init__(self, in_dim, out_dim, kind="classification", seed=0, budget_bytes=262144, lam: float = 1e-3,
                 feat_scale: float = 1.0, D: Optional[int] = None):
        super().__init__(in_dim, out_dim, kind, seed, budget_bytes)
        m = self.out_dim

        def bytes_for(D_):
            d_ = D_ + 1
            return 8 * (d_ * (d_ + 1) // 2 + 2 * d_ * m + (in_dim + 1) * D_) + 256
        if D is None:
            Ds = [D_ for D_ in range(4, 8192, 4) if bytes_for(D_) <= budget_bytes]
            D = max(Ds) if Ds else 4
        self.D, self.lam = int(D), float(lam)
        rng = np.random.default_rng(seed)
        self.Wf = rng.standard_normal((in_dim, self.D)) * (feat_scale / np.sqrt(in_dim))
        self.cf = rng.standard_normal(self.D) * 0.5 * feat_scale
        d = self.D + 1
        self.S = np.zeros((d, d))
        self.B = np.zeros((d, m))
        self.W = np.zeros((d, m))
        self.bytes = bytes_for(self.D)
        self.name = f"rfridge[D={self.D}]"

    def phi(self, x):
        return np.concatenate([np.maximum(0.0, x @ self.Wf + self.cf), np.ones((len(x), 1))], 1)

    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        Z = self.phi(x)
        self.S += Z.T @ Z
        self.B += Z.T @ self._targets(y)
        A = self.S + self.lam * np.eye(self.D + 1)
        self.W = np.ascontiguousarray(sla.cho_solve(sla.cho_factor(A, lower=True), self.B))
        self.n_observed += len(x)
        d = self.D + 1
        self.train_flops += 2.0 * len(x) * d * (d + self.out_dim) + d ** 3 / 3

    def predict(self, x, task_id=None):
        return self.phi(np.asarray(x, np.float64).reshape(-1, self.in_dim)) @ self.W

    def state_dict(self) -> dict:
        iu = np.triu_indices(self.D + 1)
        return {"Wf": self.Wf, "cf": self.cf, "S_packed": self.S[iu], "B": self.B, "W": self.W,
                "n_observed": int(self.n_observed), "config": json.dumps({"D": self.D, "lam": self.lam})}

    def load_state_dict(self, sd: dict) -> None:
        self.Wf, self.cf = np.array(sd["Wf"]), np.array(sd["cf"])
        d = self.D + 1
        iu = np.triu_indices(d)
        S = np.zeros((d, d))
        S[iu] = sd["S_packed"]
        self.S = S + np.triu(S, 1).T
        self.B, self.W, self.n_observed = np.array(sd["B"]), np.array(sd["W"]), int(sd["n_observed"])

    def resources(self) -> dict:
        ev = np.linalg.eigvalsh(self.S) if self.D <= 2048 else None
        erank = int((ev > 1e-9 * max(ev.max(), 1e-300)).sum()) if ev is not None else None
        return {"n_params_total": int((self.D + 1) * self.out_dim), "n_params_active": int((self.D + 1) * self.out_dim),
                "persistent_bytes": int(self.bytes), "stored_samples": 0, "train_flops": float(self.train_flops),
                "budget_bytes": self.budget, "within_budget": bool(self.bytes <= self.budget),
                "diag": {"D": self.D, "effective_rank": erank},
                "notes": "dense exact RF ridge; packed S + B + W + feature weights persisted"}


# =====================================================================================================================
def build_memory(public_spec: dict, seed: int = 0, memory: str = "routed", budget_bytes: int = 262144, **kw):
    in_dim, out_dim, kind = int(public_spec["in_dim"]), int(public_spec["out_dim"]), public_spec["kind"]
    if memory == "routed":
        return RoutedAnalyticMemory(in_dim, out_dim, kind, seed, budget_bytes, **kw)
    if memory == "hashmap":
        return HashMapMemory(in_dim, out_dim, kind, seed, budget_bytes, **kw)
    if memory == "knn":
        return KNNMemory(in_dim, out_dim, kind, seed, budget_bytes, **kw)
    if memory == "rfridge":
        return DenseRFRidge(in_dim, out_dim, kind, seed, budget_bytes, **kw)
    if memory == "replay":
        from ..bench.calibrate import budget_specs
        from ..neural_base import set_threads
        from ..neural_replay import Replay
        set_threads(1)
        spec = budget_specs(int(0.9 * budget_bytes), in_dim, out_dim)["replay"]
        h = int(spec["hidden"] or 8)
        return Replay(in_dim, out_dim, kind, budget=int(spec["budget"]), hidden=(h, h),
                      lr=float(kw.get("lr", 0.003)), steps_per_batch=int(kw.get("steps", 4)), seed=seed)
    raise ValueError(memory)
