"""Benchmark generator contract (src/clr/evalx/PROTOCOL.md §3) shared by every E-B family in clr.bench.

A generator is a pure function ``make(config: dict, seed: int) -> Episode``. Everything in an Episode is a
deterministic function of (family version, resolved config, seed): the same inputs give bit-identical arrays
(tests/test_bench.py::test_determinism).

Public vs private
-----------------
* ``Episode.train_events`` is the ONLY thing a learner process receives during training (plus ``public_info``).
  Each event is a dict whose keys are restricted to ``PUBLIC_EVENT_KEYS``; supervised events are
  ``{"x": float64 (b, in_dim), "y": float64 (b, out_dim) | int64 (b,)}``. No event carries mechanism ids,
  regime/context labels, parent sets, task ids, phase ids, seeds or anything from ``private``.
* ``Episode.boundaries``, ``Episode.capabilities`` (all their splits AND targets), ``Episode.private``,
  ``Episode.protocol`` and ``Capability.private`` are evaluator-only. Evaluation *inputs* of a split may be sent to
  the learner; its targets and ``private`` never are.
* ``Episode.public_info`` lists what the learner may legitimately be told up front (dimensions, kind, and — for the
  explicitly privileged diagnostic levels such as E-B10 level 1 — declared structure). Anything a family reveals
  there is a declared part of the benchmark level, never an accident.
* ``Episode.adaptation`` (optional): public few-shot events per capability, used by the evaluator on a COPY of the
  learner to measure sample efficiency on novel capabilities (E-B8, E-B9).

Seeds (PROTOCOL §3: dev/tuning and sealed seeds are disjoint)
-------------------------------------------------------------
* dev / tuning seeds: ``0 <= seed < DEV_SEED_LIMIT`` (2**31, evalx CHANGELOG v1.1 §9). Public; used for tuning,
  calibration and tests. Every
  split of a dev-seed episode (including the one named "sealed") is visible to developers.
* sealed seeds: ``SEALED_SEED_MIN <= seed < SEALED_SEED_MAX`` (2**32 .. 2**62). Drawn by the evaluator only
  (authoritative implementation: ``clr.evalx.sealed``, HMAC of a salt kept outside the repository; ``sealed_seed``
  below is only a reference helper); results record only the seed hash until the run is final. Generators accept
  both ranges; ``seed_role`` labels the episode. Calibration and tests use dev seeds < 2**20 only.
* Inside a generator every random component draws from a named, independent stream (``Rngs``) derived from
  (family tag, seed, stream name) with ``np.random.SeedSequence``; adding or resizing one split therefore never
  changes another split or the training stream.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any, Callable, Optional

import numpy as np

Array = np.ndarray

DEV_SEED_LIMIT = 2 ** 31
SEALED_SEED_MIN = 2 ** 32
SEALED_SEED_MAX = 2 ** 62

PUBLIC_EVENT_KEYS = frozenset({"x", "y", "obs", "action", "next_obs", "reward", "done", "objective"})
# substrings that must never appear in a public event key or in public_info keys (defence in depth)
FORBIDDEN_KEY_PARTS = ("mech", "regime", "phase", "parent", "seed", "task", "variant", "capab", "bound", "label_",
                       "context_id", "private", "oracle", "bayes", "truth")
# splits that are allowed to overlap the training inputs by design (must also be listed in
# Episode.overlap_allowed_splits of the episode that uses them)
OVERLAP_ALLOWED_SPLITS = frozenset({"protected"})


# ---------------------------------------------------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------------------------------------------------
def seed_role(seed: int) -> str:
    seed = int(seed)
    if 0 <= seed < DEV_SEED_LIMIT:
        return "dev"
    if SEALED_SEED_MIN <= seed < SEALED_SEED_MAX:
        return "sealed"
    raise ValueError(f"seed {seed} is neither a dev seed [0, 2^31) nor a sealed seed [2^32, 2^62)")


def sealed_seed(salt: bytes, exp_id: str, i: int) -> int:
    """Evaluator-side derivation of the i-th sealed seed of an experiment (the salt never enters the repository)."""
    h = hashlib.sha256(salt + b"|" + exp_id.encode() + b"|" + str(int(i)).encode()).digest()
    return SEALED_SEED_MIN + int.from_bytes(h[:8], "little") % (SEALED_SEED_MAX - SEALED_SEED_MIN)


def seed_hash(seed: int) -> str:
    return hashlib.sha256(str(int(seed)).encode()).hexdigest()[:16]


def _tag(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "little")


class Rngs:
    """Named independent random streams for one (family, seed). ``rngs("train")`` always returns a FRESH generator
    for that name (same state every call), so call it once per stream and keep the generator."""

    def __init__(self, family: str, seed: int):
        self.family, self.seed = family, int(seed)
        self._base = [_tag(family), self.seed & 0xFFFFFFFF, (self.seed >> 32) & 0xFFFFFFFF]

    def __call__(self, name: str) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence(self._base + [_tag(name)]))

    def int_seed(self, name: str) -> int:
        return int(self(name).integers(0, 2 ** 31 - 1))


# ---------------------------------------------------------------------------------------------------------------------
# Episode / Capability
# ---------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Capability:
    """One evaluable capability (PROTOCOL §3).

    learned_at: index of the last training event of the capability's first training block (the evaluator scores
        R[t, i] for t >= learned_at); ``None`` for capabilities that are never trained (zero-shot: novel
        combinations, sealed novel worlds).
    splits: name -> (x, y). Always "dev_anchor" and "sealed" (disjoint fresh draws from the capability's
        distribution). Optional, family-specific: "protected" (a subset of the TRAINING samples, E-B3), "boundary",
        "unseen_region", "novel_combination", "unit_probe", "switch".
    private: evaluator-only ground truth. Conventions: ``private["oracle"][split]`` = noise-free target under the
        true mechanism (privileged upper bound); ``private["bayes"][split]`` = Bayes-optimal prediction given only
        the PUBLIC observation (differs from oracle when the observation is ambiguous); ``private["valid_intervals"]``
        = [[start, end), ...] event intervals in which this ground truth is the active one (revision families).
    valid_until: event index after which the ground truth legitimately changed (revision). Cells R[t, i] with
        t > valid_until are "revised" cells, excluded from forgetting (§11 C) and reported under §11 F.
    """

    capability_id: str
    learned_at: Optional[int]
    kind: str
    splits: dict
    private: dict = dataclasses.field(default_factory=dict)
    n_classes: int = 0
    valid_until: Optional[int] = None

    def split(self, name: str) -> tuple[Array, Array]:
        return self.splits[name]


@dataclasses.dataclass
class Episode:
    family: str
    version: str
    config: dict
    seed: int
    seed_role: str
    kind: str
    in_dim: int
    out_dim: int
    n_classes: int
    train_events: list
    boundaries: list
    capabilities: list
    eval_points: list                    # suggested evaluation event indices (regular grid, never boundary-aligned)
    protocol: dict = dataclasses.field(default_factory=dict)
    public_info: dict = dataclasses.field(default_factory=dict)
    private: dict = dataclasses.field(default_factory=dict)
    adaptation: dict = dataclasses.field(default_factory=dict)
    public_fields: list = dataclasses.field(default_factory=list)   # extra public event keys (evalx v1.1 §6)
    overlap_allowed_splits: list = dataclasses.field(default_factory=list)  # e.g. ["protected"] (E-B3)

    # -- evalx compatibility (CHANGELOG v1.1: duck typing) -------------------------------------------------------------
    @property
    def name(self) -> str:
        return f"{self.family}[seed_hash={seed_hash(self.seed)}]"

    @property
    def meta(self) -> dict:
        """evalx reads evaluator-only metadata from ``meta``; here it is ``private``."""
        return self.private

    @property
    def allow_train_test_overlap(self) -> bool:
        """True only when a split overlaps training BY DESIGN (E-B3 "protected" = the stored training samples);
        the overlap is confined to ``overlap_allowed_splits`` (checked by ``check_splits``)."""
        return bool(self.overlap_allowed_splits)

    # -- views ---------------------------------------------------------------------------------------------------------
    def public_view(self) -> dict:
        """Exactly what a learner process may receive before training (no targets of evaluation splits)."""
        return {"family": self.family, "version": self.version, "kind": self.kind, "in_dim": self.in_dim,
                "out_dim": self.out_dim, "n_classes": self.n_classes, "public_info": dict(self.public_info),
                "n_train_events": len(self.train_events)}

    def capability(self, cid: str) -> Capability:
        for c in self.capabilities:
            if c.capability_id == cid:
                return c
        raise KeyError(cid)

    def trained_capabilities(self) -> list:
        return [c for c in self.capabilities if c.learned_at is not None]

    def n_train_samples(self) -> int:
        return int(sum(len(e["x"]) for e in self.train_events if "x" in e))

    def fingerprint(self) -> str:
        """sha256 over the resolved config, all public events and all split arrays (bitwise determinism check)."""
        h = hashlib.sha256()
        h.update(json.dumps({"f": self.family, "v": self.version, "c": self.config, "s": self.seed},
                            sort_keys=True, default=str).encode())
        for e in self.train_events:
            for k in sorted(e):
                _hash_value(h, k, e[k])
        for c in self.capabilities:
            h.update(c.capability_id.encode())
            for name in sorted(c.splits):
                x, y = c.splits[name]
                _hash_value(h, name, x)
                _hash_value(h, name, y)
        h.update(json.dumps(self.boundaries).encode())
        return h.hexdigest()


def _hash_value(h, k: str, v: Any) -> None:
    h.update(k.encode())
    if isinstance(v, np.ndarray):
        h.update(str(v.dtype).encode())
        h.update(str(v.shape).encode())
        h.update(np.ascontiguousarray(v).tobytes())
    else:
        h.update(json.dumps(v, sort_keys=True, default=str).encode())


# ---------------------------------------------------------------------------------------------------------------------
# Construction helpers
# ---------------------------------------------------------------------------------------------------------------------
def batch_events(x: Array, y: Array, batch: int) -> list:
    """Split (x, y) into consecutive public events of at most `batch` rows (order preserved)."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    if y.dtype.kind in "iu":
        y = np.ascontiguousarray(y, dtype=np.int64)
    else:
        y = np.ascontiguousarray(y, dtype=np.float64).reshape(len(x), -1)
    return [{"x": x[s:s + batch], "y": y[s:s + batch]} for s in range(0, len(x), batch)]


def regular_eval_points(n_events: int, n_points: int) -> list:
    """Evaluation grid independent of hidden boundaries (evaluation timing must not leak boundaries)."""
    if n_events <= 0:
        return []
    pts = np.unique(np.linspace(0, n_events - 1, max(2, n_points)).round().astype(int))
    return [int(p) for p in pts]


# ---------------------------------------------------------------------------------------------------------------------
# Validation (used by tests and by the evaluator before a run)
# ---------------------------------------------------------------------------------------------------------------------
def _row_hashes(a: Array) -> set:
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    a = a.reshape(len(a), -1)
    return {hashlib.blake2b(r.tobytes(), digest_size=12).digest() for r in a}


def check_public_events(ep: Episode) -> list:
    """Return a list of violations of the public-event contract (empty = OK)."""
    bad = []
    for i, e in enumerate(ep.train_events):
        if not isinstance(e, dict):
            bad.append(f"event {i} is not a dict")
            continue
        extra = set(e) - PUBLIC_EVENT_KEYS
        if extra:
            bad.append(f"event {i} has non-public keys {sorted(extra)}")
        for k, v in e.items():
            if any(p in k.lower() for p in FORBIDDEN_KEY_PARTS):
                bad.append(f"event {i} key {k!r} looks private")
            if isinstance(v, dict):
                bad.append(f"event {i} key {k!r} holds a dict (nested metadata is not allowed)")
            elif isinstance(v, np.ndarray):
                if v.dtype == object:
                    bad.append(f"event {i} key {k!r} is an object array")
            elif not isinstance(v, (int, float, bool, str)):
                bad.append(f"event {i} key {k!r} has type {type(v).__name__}")
        if "x" in e and (e["x"].ndim != 2 or e["x"].shape[1] != ep.in_dim):
            bad.append(f"event {i} x shape {e['x'].shape} != (b, {ep.in_dim})")
    for k in ep.public_info:
        if any(p in k.lower() for p in FORBIDDEN_KEY_PARTS) and not ep.public_info.get("_declared_privileged"):
            bad.append(f"public_info key {k!r} looks private")
    return bad


def check_splits(ep: Episode, check_train_overlap: bool = True) -> list:
    """Split disjointness: within a capability every pair of splits is row-disjoint, and every split except
    OVERLAP_ALLOWED_SPLITS is row-disjoint from all training inputs. Shapes must match the episode."""
    bad = []
    train_rows = set()
    if check_train_overlap:
        for e in ep.train_events:
            if "x" in e:
                train_rows |= _row_hashes(e["x"])
    for c in ep.capabilities:
        if "sealed" not in c.splits:
            bad.append(f"{c.capability_id}: no sealed split (mandatory, evalx v1.1 §5)")
        hashes = {}
        for name, (x, y) in c.splits.items():
            if x.ndim != 2 or x.shape[1] != ep.in_dim:
                bad.append(f"{c.capability_id}/{name}: x shape {x.shape}")
            if len(x) != len(y):
                bad.append(f"{c.capability_id}/{name}: len(x) {len(x)} != len(y) {len(y)}")
            hashes[name] = _row_hashes(x)
            allowed = name in OVERLAP_ALLOWED_SPLITS and name in ep.overlap_allowed_splits
            if not allowed and check_train_overlap and hashes[name] & train_rows:
                bad.append(f"{c.capability_id}/{name}: {len(hashes[name] & train_rows)} rows also in training")
        names = sorted(hashes)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                inter = hashes[names[i]] & hashes[names[j]]
                if inter:
                    bad.append(f"{c.capability_id}: splits {names[i]} and {names[j]} share {len(inter)} rows")
        if c.learned_at is not None and not (0 <= c.learned_at < max(1, len(ep.train_events))):
            bad.append(f"{c.capability_id}: learned_at {c.learned_at} out of range")
    return bad


def check_episode(ep: Episode) -> list:
    bad = check_public_events(ep) + check_splits(ep)
    if list(ep.boundaries) != sorted(ep.boundaries):
        bad.append("boundaries not sorted")
    if ep.boundaries and (ep.boundaries[0] < 0 or ep.boundaries[-1] > len(ep.train_events)):
        bad.append("boundary out of range")
    ids = [c.capability_id for c in ep.capabilities]
    if len(ids) != len(set(ids)):
        bad.append("duplicate capability ids")
    return bad


# ---------------------------------------------------------------------------------------------------------------------
# Scoring helpers (evaluator-side references; the evaluator owns the official scoring)
# ---------------------------------------------------------------------------------------------------------------------
def score(kind: str, pred: Array, y: Array, floor: float = -1.0) -> float:
    from ..core import score as _score
    return _score(kind, np.asarray(pred), np.asarray(y), floor)


def trivial_predict(ep: Episode, x: Array) -> Array:
    """Trivial lower bound: the mean training target (regression) or the majority training class."""
    ys = [e["y"] for e in ep.train_events if "y" in e]
    if ep.kind == "classification":
        counts = np.bincount(np.concatenate(ys).astype(int), minlength=max(1, ep.n_classes))
        out = np.zeros((len(x), max(1, ep.n_classes)))
        out[:, int(counts.argmax())] = 1.0
        return out
    if not ys:
        return np.zeros((len(x), ep.out_dim))
    m = np.concatenate([np.asarray(y).reshape(len(y), -1) for y in ys]).mean(axis=0)
    return np.repeat(m[None], len(x), 0)


def reference_scores(ep: Episode, split: str = "dev_anchor", trained_only: bool = False) -> dict:
    """Per-capability scores of the privileged oracle, the public-information Bayes predictor (when the family
    provides one) and the trivial predictor on `split` (evaluator-side; used by the separability sanity check)."""
    out = {}
    for c in ep.capabilities:
        if split not in c.splits or (trained_only and c.learned_at is None):
            continue
        x, y = c.splits[split]
        row = {"trivial": score(c.kind, trivial_predict(ep, x), y)}
        orc = c.private.get("oracle", {}).get(split)
        if orc is not None:
            row["oracle"] = score(c.kind, orc, y)
        bay = c.private.get("bayes", {}).get(split)
        if bay is not None:
            row["bayes"] = score(c.kind, bay, y)
        out[c.capability_id] = row
    return out


def resolve(defaults: dict, config: Optional[dict]) -> dict:
    cfg = dict(defaults)
    for k, v in (config or {}).items():
        if k not in defaults:
            raise KeyError(f"unknown config key {k!r}; known: {sorted(defaults)}")
        cfg[k] = v
    return cfg


FamilyMake = Callable[[dict, int], Episode]
