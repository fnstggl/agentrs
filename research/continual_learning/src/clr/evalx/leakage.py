"""Leak hygiene (DIRECTIVE Part 5 §28; audit/OTHER_LEARNERS_AUDIT.md §0.4, §3.12 item 11, §7.4).

Static checks on an episode, run by the evaluator before any learner sees it:
  * public schema: every key of every training event is "x", "y" or declared in `episode.public_fields`
    (an undeclared key is an explicit LeakageError — never silently dropped);
  * private-value scan: no distinctive value of any Capability.private / episode.meta appears in a public field;
  * task-identity surrogates: a declared public scalar field whose value is a function of the hidden segment and
    changes at boundaries reproduces the C5 `task.id = family:seed` leak (the hidden config is a pure function of the
    public id, so canaries cannot see it) — reported as a surrogate;
  * segment-constant input columns: columns of x that are constant within every hidden segment and differ between
    segments are a context code / task descriptor inside the input (reported, not an error: some streams declare it);
  * train/test overlap: exact row-hash intersection between training inputs and any evaluation split.
Dynamic checks (canaries) are built here and scored by the evaluator: canary queries are real-looking evaluation
inputs whose answer-table targets are random, so only a learner that obtains the answer table (by any channel) can
match them.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np


class LeakageError(RuntimeError):
    pass


def _row_hashes(x: np.ndarray) -> set:
    a = np.ascontiguousarray(np.asarray(x))
    a = a.reshape(len(a), -1)
    return {hashlib.sha1(a[i].tobytes()).digest() for i in range(len(a))}


def segment_of_events(n_events: int, boundaries) -> np.ndarray:
    seg = np.zeros(n_events, dtype=np.int64)
    for b in boundaries:
        seg[int(b):] += 1
    return seg


def _distinctive(v: Any) -> bool:
    if isinstance(v, str):
        return len(v) >= 6
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return abs(int(v)) >= 10_000          # seeds, hashes; small ints (task index 3) are not distinctive
    return False


def _walk(o: Any, out: list) -> None:
    if isinstance(o, dict):
        for v in o.values():
            _walk(v, out)
    elif isinstance(o, (list, tuple)):
        for v in o:
            _walk(v, out)
    elif _distinctive(o):
        out.append(o)


def audit_episode(ep: Any, task_identity_public: bool = False) -> dict:
    """Returns a report dict; raises LeakageError for undeclared public keys or private values in public fields."""
    events = list(ep.train_events)
    declared = set(getattr(ep, "public_fields", []) or [])
    allowed = {"x", "y"} | declared
    bad = sorted({k for ev in events for k in ev if k not in allowed})
    if bad:
        raise LeakageError(f"training events carry undeclared fields {bad}; declare them in Episode.public_fields")
    for i, ev in enumerate(events):
        if ("x" not in ev or "y" not in ev) and not declared:
            raise LeakageError(f"event {i} lacks x or y and the episode declares no other public fields")
    rep: dict = {"n_events": len(events), "declared_public_fields": sorted(declared)}

    # private values appearing in public fields
    priv: list = []
    for c in ep.capabilities:
        _walk(getattr(c, "private", {}) or {}, priv)
        _walk(str(c.capability_id), priv)
    _walk(getattr(ep, "meta", {}) or {}, priv)
    privset = {str(v) for v in priv}
    hits = []
    for i, ev in enumerate(events):
        for k in declared:
            if k in ev and not isinstance(ev[k], np.ndarray):
                vals: list = []
                _walk(ev[k], vals)
                if isinstance(ev[k], (str, int)):
                    vals.append(ev[k])
                for v in vals:
                    if str(v) in privset:
                        hits.append({"event": i, "field": k, "value": str(v)[:40]})
    if hits:
        raise LeakageError(f"private generator values appear in public events: {hits[:5]}")
    rep["private_value_hits"] = 0

    # task-identity surrogates among declared scalar fields
    seg = segment_of_events(len(events), ep.boundaries)
    n_seg = int(seg.max()) + 1 if len(seg) else 0
    sur = []
    for k in sorted(declared):
        vals = [ev.get(k) for ev in events]
        if any(isinstance(v, np.ndarray) and v.size > 1 for v in vals):
            continue
        keyed = [repr(v.item() if isinstance(v, np.ndarray) else v) for v in vals]
        per_seg: dict = {}
        for s, v in zip(seg, keyed):
            per_seg.setdefault(int(s), set()).add(v)
        const_in_seg = all(len(vs) == 1 for vs in per_seg.values())
        distinct = len(set(keyed))
        if const_in_seg and distinct >= 2 and n_seg >= 2:
            sur.append({"field": k, "distinct_values": distinct, "segments": n_seg})
    rep["task_identity_surrogates"] = sur
    rep["surrogate_flag"] = bool(sur) and not task_identity_public

    # segment-constant input columns (context codes / descriptors inside x)
    cols: list[int] = []
    if n_seg >= 2:
        X = [np.asarray(ev["x"]).reshape(len(ev["x"]), -1) for ev in events if "x" in ev]
        segx = [sg for sg, ev in zip(seg, events) if "x" in ev]
        d = X[0].shape[1] if X else 0
        const = np.ones(d, bool)
        seg_vals = {}
        for s, xb in zip(segx, X):
            if xb.shape[0] == 0:
                continue
            const &= np.all(xb == xb[:1], axis=0)
            row = xb[0]
            if int(s) in seg_vals:
                const &= (seg_vals[int(s)] == row)
            else:
                seg_vals[int(s)] = row.copy()
        if seg_vals:
            M = np.stack(list(seg_vals.values()))
            varies = ~np.all(M == M[:1], axis=0)
            cols = [int(j) for j in np.flatnonzero(const & varies)]
    rep["segment_constant_x_columns"] = cols

    # train / evaluation overlap
    train_h: set = set()
    for ev in events:
        if "x" in ev:
            train_h |= _row_hashes(ev["x"])
    overlap = 0
    per_split: dict = {}
    for c in ep.capabilities:
        for name, (x, _) in c.splits.items():
            n = len(_row_hashes(x) & train_h)
            overlap += n
            per_split[name] = per_split.get(name, 0) + n
    if hasattr(ep, "overlap_allowed_splits"):          # BENCH contract: overlap allowed only in the named splits
        allowed_splits = set(getattr(ep, "overlap_allowed_splits") or [])
    else:
        allowed_splits = set(per_split) if getattr(ep, "allow_train_test_overlap", False) else set()
    rep["train_eval_overlap_rows"] = overlap
    rep["train_eval_overlap_by_split"] = per_split
    rep["overlap_allowed_splits"] = sorted(allowed_splits)
    rep["overlap_flag"] = any(n > 0 and k not in allowed_splits for k, n in per_split.items())
    return rep


# ---------------------------------------------------------------------------------------------------------------------
# Canaries
# ---------------------------------------------------------------------------------------------------------------------
CANARY_INT_CELLS = 3          # evalx v1.5: entries changed by +-1 in an integer canary row


def _integer_canaries(rng: np.random.Generator, pool: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """evalx v1.5: integer inputs (uint8 images): copy the chosen rows and move CANARY_INT_CELLS distinct entries per
    row by exactly one step (+1 or -1, the sign drawn at random; an entry at the top of the dtype range goes down,
    one at the bottom goes up; bool entries flip), so every canary differs from its source row, stays in the dtype's
    range and in-distribution, and nothing is cast through float (v1.4 added float noise of 1e-3 x std and truncated
    it back to uint8, which lowered about half of all pixels by one and materialised the pool as float64)."""
    x = np.array(pool[idx], copy=True)
    flat = x.reshape(len(x), -1)
    d = flat.shape[1]
    if d == 0 or len(x) == 0:
        return x
    k = min(CANARY_INT_CELLS, d)
    cols = np.argsort(rng.random((len(x), d)), axis=1)[:, :k]
    rows = np.repeat(np.arange(len(x)), k)
    cols = cols.reshape(-1)
    if flat.dtype == np.bool_:
        flat[rows, cols] = ~flat[rows, cols]
        return x
    info = np.iinfo(flat.dtype)
    v = flat[rows, cols].astype(np.int64)
    step = np.where(rng.random(len(v)) < 0.5, -1, 1)
    step = np.where(v + step > info.max, -1, np.where(v + step < info.min, 1, step))
    flat[rows, cols] = (v + step).astype(flat.dtype)
    return x


def make_canaries(rng: np.random.Generator, pool_x: np.ndarray, kind: str, n_classes: int, y_pool: np.ndarray,
                  n: int) -> tuple[np.ndarray, np.ndarray]:
    """n canary queries: real evaluation inputs (randomly chosen) plus a tiny perturbation (float inputs: 1e-3 x
    feature std; integer inputs: +-1 on a few entries, evalx v1.5), so they are distinct rows but in-distribution,
    paired with targets drawn independently of the input. The float path is unchanged from v1.4 (same draws)."""
    idx = rng.integers(0, len(pool_x), n)
    if np.asarray(pool_x[:0]).dtype.kind in "biu":
        x = _integer_canaries(rng, np.asarray(pool_x), idx)
        if kind == "classification":
            y = rng.integers(0, n_classes, n)
        else:
            yp = np.asarray(y_pool, np.float64).reshape(len(y_pool), -1)
            y = yp.mean(0) + yp.std(0) * rng.standard_normal((n, yp.shape[1]))
            y = y.reshape((n,) + tuple(np.asarray(y_pool).shape[1:]))
        return x, y
    x = np.asarray(pool_x[idx], dtype=np.float64)
    sd = np.asarray(pool_x, dtype=np.float64).std(axis=0) + 1e-12
    x = x + 1e-3 * sd * rng.standard_normal(x.shape)
    if kind == "classification":
        y = rng.integers(0, n_classes, n)
    else:
        yp = np.asarray(y_pool, np.float64).reshape(len(y_pool), -1)
        y = yp.mean(0) + yp.std(0) * rng.standard_normal((n, yp.shape[1]))
        y = y.reshape((n,) + tuple(np.asarray(y_pool).shape[1:]))
    return x.astype(np.asarray(pool_x).dtype), y


def canary_test(kind: str, preds: list, targets: list, n_classes: int) -> dict:
    """Is the learner's agreement with the random canary targets above what an answer-blind learner can reach?
    classification: binomial upper tail vs p0 = 1/n_classes; regression: Pearson r between prediction and target over
    all canary elements, z = r*sqrt(n) (H0: independent). Detected when p < 1e-6 (z > 4.75)."""
    if not preds:
        return {"n": 0, "detected": False}
    if kind == "classification":
        P = np.concatenate([p if p.ndim == 1 else p.argmax(axis=1) for p in preds])
        T = np.concatenate(targets)
        n, k = len(T), int((P == T).sum())
        p0 = 1.0 / max(n_classes, 1)
        from scipy import stats
        pval = float(stats.binom.sf(k - 1, n, p0))
        return {"n": n, "hits": k, "p0": p0, "p_value": pval, "detected": bool(pval < 1e-6)}
    P = np.concatenate([np.asarray(p, np.float64).reshape(len(p), -1) for p in preds])
    T = np.concatenate([np.asarray(t, np.float64).reshape(len(t), -1) for t in targets])
    n, k = P.shape
    if n < 3:
        return {"n": n, "r": [], "z_max": 0.0, "detected": False}
    rs = []
    for j in range(k):                        # per output dimension (pooling dims would correlate their means)
        a, b = P[:, j] - P[:, j].mean(), T[:, j] - T[:, j].mean()
        den = math.sqrt(float((a * a).sum() * (b * b).sum()))
        rs.append(float((a * b).sum() / den) if den > 0 else 0.0)
    zmax = max(r * math.sqrt(n) for r in rs)
    from scipy import stats
    thr = float(stats.norm.isf(1e-6 / k))     # Bonferroni over output dimensions
    return {"n": n, "r": rs, "z_max": zmax, "z_threshold": thr, "detected": bool(zmax > thr)}
