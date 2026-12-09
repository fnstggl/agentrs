"""Memory baselines (EVAL-P5): k-nearest neighbours over a reservoir of raw samples, and a plain hash map ("dict")
keyed by a locality-sensitive signature. Both are retrieval learners (``uses_retrieval_at_inference = True``,
E-B11): they answer from stored raw samples, not from parametric knowledge.

Storage is PREALLOCATED at the first observation (fixed capacity), so the serialised state does not grow after the
first event and the maximum over the run equals the first measurement (the byte budget binds by construction; the
evaluator still measures every row). Labels are stored compactly (int16 class ids; float32 regression targets);
keys are float32 (kNN) or int64 signatures (hash map). The LSH projection of the hash map is regenerated from the
seed and checked by content hash at load (declared as ``regenerable_bytes``, E-B12 "strict" frontier).
"""
from __future__ import annotations

import hashlib
import json
from typing import Optional

import numpy as np

from ..core import BaseLearner

Array = np.ndarray


def _onehot(y: Array, C: int) -> Array:
    Y = np.zeros((len(y), C))
    Y[np.arange(len(y)), np.asarray(y, int).ravel()] = 1.0
    return Y


def _stable_topk(d2: Array, k: int) -> Array:
    """Exactly ``np.argsort(d2, axis=1, kind="stable")[:, :k]`` (same indices, same order, so downstream float sums
    are bitwise identical) in O(n) per row: threshold at the k-th smallest value (np.partition), keep the entries below
    it plus the lowest-index entries equal to it, order them by (value, index)."""
    n = d2.shape[1]
    if k >= n:
        return np.argsort(d2, axis=1, kind="stable")[:, :k]
    thr = np.partition(d2, k - 1, axis=1)[:, k - 1]
    out = np.empty((len(d2), k), np.int64)
    mask = d2 <= thr[:, None]
    cnt = mask.sum(1)
    simple = np.flatnonzero(cnt == k)              # no tie straddles the threshold: the k candidates are fixed
    if len(simple):
        cand = np.nonzero(mask[simple])[1].reshape(len(simple), k)        # ascending index within each row
        vals = np.take_along_axis(d2[simple], cand, axis=1)
        order = np.lexsort((cand, vals), axis=1)
        out[simple] = np.take_along_axis(cand, order, axis=1)
    for r in np.flatnonzero(cnt != k):
        row = d2[r]
        below = np.flatnonzero(row < thr[r])
        eq = np.flatnonzero(row == thr[r])[:k - len(below)]
        cand = np.concatenate([below, eq])
        out[r] = cand[np.lexsort((cand, row[cand]))]
    return out


class KNN(BaseLearner):
    """Reservoir (Vitter R) of `capacity` raw samples; prediction = mean of the k nearest stored targets (one-hot
    vote for classification). Euclidean distance in float64 on float32 keys; ties broken by storage index."""

    uses_retrieval_at_inference = True

    def __init__(self, in_dim: int, out_dim: int, kind: str = "regression", capacity: int = 1000, k: int = 1,
                 seed: int = 0, name: Optional[str] = None):
        super().__init__()
        self.in_dim, self.out_dim, self.kind = int(in_dim), int(out_dim), kind
        self.cls = kind == "classification"
        self.capacity, self.k, self.seed = int(capacity), int(k), int(seed)
        self.X: Optional[Array] = None
        self.Y: Optional[Array] = None
        self.size = 0
        self.n_seen = 0
        self.rng = np.random.default_rng(seed)
        self.name = name or f"knn[k={self.k},cap={self.capacity}]"

    def _alloc(self) -> None:
        self.X = np.zeros((self.capacity, self.in_dim), np.float32)
        self.Y = np.zeros(self.capacity, np.int16) if self.cls else np.zeros((self.capacity, self.out_dim), np.float32)

    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float64).reshape(len(x), -1)
        y = np.asarray(y)
        if self.X is None:
            self._alloc()
        for i in range(len(x)):
            self.n_seen += 1
            if self.size < self.capacity:
                j = self.size
                self.size += 1
            else:
                j = int(self.rng.integers(0, self.n_seen))
                if j >= self.capacity:
                    continue
            self.X[j] = x[i]
            self.Y[j] = int(y[i]) if self.cls else np.asarray(y[i], np.float64).reshape(-1)
        self.n_observed += len(x)

    def predict(self, x, task_id=None):
        x = np.asarray(x, np.float64).reshape(len(x), -1)
        out = np.zeros((len(x), self.out_dim))
        if self.size == 0:
            return out
        Xs = self.X[:self.size].astype(np.float64)
        n2 = (Xs ** 2).sum(1)
        kn = min(self.k, self.size)
        for s in range(0, len(x), 256):
            q = x[s:s + 256]
            d2 = (q ** 2).sum(1)[:, None] - 2.0 * q @ Xs.T + n2[None]
            idx = _stable_topk(d2, kn)
            if self.cls:
                lab = self.Y[:self.size][idx].astype(int)
                for c in range(self.out_dim):
                    out[s:s + 256, c] = (lab == c).mean(axis=1)
            else:
                out[s:s + 256] = self.Y[:self.size][idx].astype(np.float64).mean(axis=1)
        return out

    def state_dict(self) -> dict:
        return {"X": self.X if self.X is not None else np.zeros((0, self.in_dim), np.float32),
                "Y": self.Y if self.Y is not None else np.zeros(0, np.int16),
                "size": int(self.size), "n_seen": int(self.n_seen), "n_observed": int(self.n_observed),
                "rng": json.dumps(self.rng.bit_generator.state),
                "config": json.dumps({"capacity": self.capacity, "k": self.k, "seed": self.seed, "kind": self.kind})}

    def load_state_dict(self, sd: dict) -> None:
        X, Y = np.array(sd["X"], np.float32), np.array(sd["Y"])
        self.X, self.Y = (X, Y) if len(X) else (None, None)
        self.size, self.n_seen, self.n_observed = int(sd["size"]), int(sd["n_seen"]), int(sd["n_observed"])
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = json.loads(sd["rng"])

    def resources(self) -> dict:
        pb = (0 if self.X is None else self.X.nbytes + self.Y.nbytes) + 256
        return {"n_params_total": 0, "n_params_active": 0, "persistent_bytes": int(pb),
                "stored_samples": int(self.size), "train_flops": 0.0,
                "notes": f"kNN over a reservoir of {self.capacity} raw samples (float32 keys)"}


class HashMap(BaseLearner):
    """Plain hash map: key = signature of `sig_bits` signs of random projections of x (an LSH bucket); value = the
    last target written to that bucket; FIFO eviction at `capacity` entries; a miss returns the running mean target
    (regression) or the uniform distribution (classification)."""

    uses_retrieval_at_inference = True

    def __init__(self, in_dim: int, out_dim: int, kind: str = "classification", capacity: int = 1000,
                 sig_bits: int = 16, seed: int = 0, name: Optional[str] = None):
        super().__init__()
        self.in_dim, self.out_dim, self.kind = int(in_dim), int(out_dim), kind
        self.cls = kind == "classification"
        self.capacity, self.sig_bits, self.seed = int(capacity), int(sig_bits), int(seed)
        self.P = np.random.default_rng(seed).standard_normal((self.in_dim, self.sig_bits))
        self.keys: Optional[Array] = None
        self.vals: Optional[Array] = None
        self.size = 0
        self.ptr = 0                       # FIFO position of the next eviction once full
        self.index: dict = {}
        self.ysum = np.zeros(self.out_dim)
        self.ycount = 0
        self.collisions = 0
        self.name = name or f"hashmap[bits={self.sig_bits},cap={self.capacity}]"

    def _p_hash(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(self.P).tobytes()).hexdigest()[:16]

    def sig(self, x: Array) -> Array:
        H = np.asarray(x, np.float64).reshape(len(x), -1) @ self.P
        return ((H > 0).astype(np.int64) * (np.int64(1) << np.arange(self.sig_bits, dtype=np.int64))[None]).sum(1)

    def observe(self, x, y, task_id=None):
        y = np.asarray(y)
        if self.keys is None:
            self.keys = np.zeros(self.capacity, np.int64)
            self.vals = np.zeros(self.capacity, np.int16) if self.cls else np.zeros((self.capacity, self.out_dim),
                                                                                       np.float32)
        Y = _onehot(y, self.out_dim) if self.cls else np.asarray(y, np.float64).reshape(len(y), -1)
        self.ysum += Y.sum(0)
        self.ycount += len(Y)
        for s, v in zip(self.sig(x).tolist(), y):
            j = self.index.get(s)
            if j is None:
                if self.capacity == 0:
                    continue
                if self.size < self.capacity:
                    j = self.size
                    self.size += 1
                else:
                    j = self.ptr
                    del self.index[int(self.keys[j])]
                    self.ptr = (self.ptr + 1) % self.capacity
                self.keys[j] = s
                self.index[s] = j
            else:
                self.collisions += 1
            self.vals[j] = int(v) if self.cls else np.asarray(v, np.float64).reshape(-1)
        self.n_observed += len(y)

    def predict(self, x, task_id=None):
        miss = (np.full(self.out_dim, 1.0 / self.out_dim) if self.cls else self.ysum / max(self.ycount, 1))
        out = np.repeat(miss[None], len(x), 0)
        for i, s in enumerate(self.sig(x).tolist()):
            j = self.index.get(s)
            if j is not None:
                if self.cls:
                    out[i] = 0.0
                    out[i, int(self.vals[j])] = 1.0
                else:
                    out[i] = self.vals[j]
        return out

    def state_dict(self) -> dict:
        return {"keys": self.keys if self.keys is not None else np.zeros(0, np.int64),
                "vals": self.vals if self.vals is not None else np.zeros(0, np.int16),
                "size": int(self.size), "ptr": int(self.ptr), "ysum": self.ysum, "ycount": int(self.ycount),
                "collisions": int(self.collisions), "n_observed": int(self.n_observed), "P_sha": self._p_hash(),
                "config": json.dumps({"capacity": self.capacity, "sig_bits": self.sig_bits, "seed": self.seed,
                                      "kind": self.kind})}

    def load_state_dict(self, sd: dict) -> None:
        if sd["P_sha"] != self._p_hash():
            raise RuntimeError("hash-map projection regenerated with a different content hash: refusing to load")
        keys, vals = np.array(sd["keys"], np.int64), np.array(sd["vals"])
        self.keys, self.vals = (keys, vals) if len(keys) else (None, None)
        self.size, self.ptr = int(sd["size"]), int(sd["ptr"])
        self.index = {int(self.keys[j]): j for j in range(self.size)} if self.keys is not None else {}
        self.ysum, self.ycount = np.array(sd["ysum"], np.float64), int(sd["ycount"])
        self.collisions, self.n_observed = int(sd["collisions"]), int(sd["n_observed"])

    def resources(self) -> dict:
        pb = (0 if self.keys is None else self.keys.nbytes + self.vals.nbytes) + 8 * self.out_dim + 256
        return {"n_params_total": 0, "n_params_active": 0, "persistent_bytes": int(pb),
                "regenerable_bytes": int(self.P.nbytes), "stored_samples": int(self.size), "train_flops": 0.0,
                "diag": {"entries": int(self.size), "capacity": self.capacity, "collisions": int(self.collisions)},
                "notes": "LSH-signature hash map, last write wins, FIFO eviction, miss -> mean / uniform"}
