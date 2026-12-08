"""What crosses from the evaluator to a predictor, and where evaluator artefacts may be written (E11-style; contract v4
4.4 and 7.2: "queries reveal nothing hidden: inputs and outputs are in the learner's observation space").

* `LearnerQueryBatch` is the ONLY object a predictor receives: the learner's own observation histories (grid, vec), the
  episode-start flags, the planned own actions and h. It is built from fresh, contiguous, read-only arrays (no view
  into an evaluator array, so ``.base`` leads nowhere) and validated against the learner observation layout of the
  world configuration (shapes, dtypes, finite values, action ids). Nothing else (gate records, critical values,
  channels, cells, ground truth, alternatives, filter verdicts, world aliases, params) is a field of it.
* `check_probs` validates a predictor's answer (shape, finite, non-negative, normalised).
* `private_dir` / `write_private` create evaluator outputs (mode 0700 / 0600) and refuse any path inside a declared
  learner-readable root (as the E9 tester does, N14).
"""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np

from ... import schema


class IsolationError(RuntimeError):
    pass


def _fresh(a, dtype) -> np.ndarray:
    a = np.asarray(a)
    out = np.empty(a.shape, dtype)
    out[...] = a
    out.setflags(write=False)
    return out


@dataclasses.dataclass(frozen=True)
class LearnerQueryBatch:
    grid: np.ndarray        # float32 [T, B, A, V, V, C]: observations, left-padded with zeros
    vec: np.ndarray         # float32 [T, B, A, D]
    first: np.ndarray       # bool [T, B, A]: True at each history's first observation (a new episode)
    plan: np.ndarray        # int32 [B, A, h]: every slot's own planned actions
    h: int

    FIELDS = ("grid", "vec", "first", "plan", "h")

    @property
    def B(self) -> int:
        return int(self.plan.shape[0])

    def obs_history(self) -> dict:
        return {"grid": self.grid, "vec": self.vec}


def obs_layout(cfg) -> tuple[tuple, tuple, int]:
    from ...env.observe import shapes
    sh = shapes(cfg)
    return tuple(int(x) for x in sh["grid"]), tuple(int(x) for x in sh["vec"]), int(schema.n_actions(cfg))


def make_batch(cfg, histories, plans, h: int, T: int | None = None) -> LearnerQueryBatch:
    """histories: list of (grid [L_b, A, V, V, C], vec [L_b, A, D]) learner observations, oldest first, each starting
    an episode; plans int [B, A, h]. Left-pads to T (default the longest history) with zeros and first = False, sets
    first = True at each history's first observation (the recurrent state is reset there, so the padding has no
    effect on a recurrent learner)."""
    gshape, vshape, n_act = obs_layout(cfg)
    A = cfg.n_agents
    B = len(histories)
    plans = np.asarray(plans)
    if plans.shape != (B, A, int(h)) or plans.dtype.kind not in "iu":
        raise IsolationError(f"plans must be int[{B}, {A}, {h}]")
    if B == 0:
        raise IsolationError("empty batch")
    if plans.min() < 0 or plans.max() >= n_act:
        raise IsolationError("plan action ids outside the learner's action space")
    L = [int(np.shape(g)[0]) for g, _ in histories]
    T = max(L) if T is None else int(T)
    if T < max(L):
        raise IsolationError("T shorter than a history")
    grid = np.zeros((T, B, A) + gshape, np.float32)
    vec = np.zeros((T, B, A) + vshape, np.float32)
    first = np.zeros((T, B, A), bool)
    for b, (g, v) in enumerate(histories):
        g, v = np.asarray(g), np.asarray(v)
        if g.shape[1:] != (A,) + gshape or v.shape[1:] != (A,) + vshape or g.shape[0] != v.shape[0] or not L[b]:
            raise IsolationError("history is not in the learner observation layout of this configuration")
        if not (np.isfinite(g).all() and np.isfinite(v).all()):
            raise IsolationError("non-finite observation")
        grid[T - L[b]:, b] = g
        vec[T - L[b]:, b] = v
        first[T - L[b], b] = True
    for a in (grid, vec, first):                     # allocated here: they own their data (base None)
        a.setflags(write=False)
    return LearnerQueryBatch(grid, vec, first, _fresh(plans, np.int32), int(h))


def check_probs(cfg, batch: LearnerQueryBatch, probs, n_bins: int) -> np.ndarray:
    gshape, _, _ = obs_layout(cfg)
    p = np.asarray(probs, np.float64)
    want = (batch.B, cfg.n_agents) + gshape + (int(n_bins),)
    if p.shape != want:
        raise IsolationError(f"predictor returned {list(p.shape)}, expected {list(want)}")
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(-1), 1.0, atol=1e-3):
        raise IsolationError("predictor did not return finite normalised bin distributions")
    return p


# ------------------------------------------------------------------------------------------------ evaluator outputs
def _resolved_roots(learner_roots) -> list[Path]:
    return [Path(r).resolve() for r in learner_roots]


def refuse_learner_path(path, learner_roots) -> Path:
    p = Path(path).resolve()
    for root in _resolved_roots(learner_roots):
        if p == root or root in p.parents:
            raise IsolationError("evaluator output would be written into a learner-readable directory")
    return p


def private_dir(path, learner_roots=()) -> Path:
    p = refuse_learner_path(path, learner_roots)
    old = os.umask(0o077)
    try:
        p.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(p, 0o700)
    finally:
        os.umask(old)
    return p


def write_private(path, data: bytes, learner_roots=()) -> Path:
    p = refuse_learner_path(path, learner_roots)
    private_dir(p.parent, learner_roots)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
    finally:
        os.close(fd)
    os.chmod(p, 0o600)
    return p
