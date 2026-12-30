"""Conventional public-data inverse for the twelve-station departure pilot."""
import ctypes as ct
from functools import lru_cache
import os

import numpy as np


_KINDS = ('serial', 'block', 'join')
_COUNTERS = ('evaluations', 'jobs', 'lots', 'proposals', 'orders', 'partition_checks',
             'allowed_edges', 'pressure_checks', 'dfs_states', 'branches', 'witness_pruned',
             'outside_bounds', 'local', 'synthetic_lots', 'closed_draws', 'search_units', 'closed',
             'complete', 'serial', 'block', 'join', 'identity', 'retained')


@lru_cache(1)
def _fit():
    fn = ct.CDLL(os.environ['DEPARTURE_LIB']).departure_fit
    fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int,
                   ct.c_void_p, ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def fit(x, y, scale=1):
    """Return one uncalibrated specification and JSON statistics, including a candidate bank.

    Exact support counts are supplied only for completed searches. Calling with the same
    transcript always starts the same deterministic search. See solver.md for limits.
    """
    x, y = np.asarray(x), np.asarray(y)
    if (x.ndim != 3 or not 1 <= len(x) <= 32 or x.shape[1:] != (6, 13) or
            y.shape != x.shape[:2] or x.dtype.kind not in 'iu' or y.dtype.kind not in 'iu'):
        raise ValueError('expected integer [n,6,13] jobs and [n,6] departures for n in 1..32')
    if (np.any(x < 0) or np.any(x[:, :, 0] > 72) or np.any(x[:, :, 1:] > 6)
            or np.any(y > 864) or np.any(y < -864) or (np.any(y > 0) and np.any(y < 0))):
        raise ValueError('out of range or inconsistent departure signs')
    if type(scale) is not int or not 1 <= scale <= 10:
        raise ValueError('expected integer work scale in 1..10')
    active = np.maximum.accumulate(np.any(x > 0, axis=2), axis=1)
    sign = -1 if np.any((y < 0) & active) else 1
    x = np.require(x, dtype=np.int32, requirements=['C', 'A'])
    target = np.abs(np.require(y, dtype=np.int32, requirements=['C', 'A']))
    table = np.empty((32, 15), np.int32)
    counts = np.empty(len(_COUNTERS), np.int64)
    utility = np.empty(32, np.float64)
    size = _fit()(len(x), x.ctypes.data, target.ctypes.data, scale, table.ctypes.data,
                  utility.ctypes.data, counts.ctypes.data)
    if not 1 <= size <= 32:
        raise RuntimeError('invalid inverse result')
    specs, costs, weights = [], [], []
    for tag, *body in table[:size].tolist():
        p, mask, err = body[:12], body[12], body[13]
        specs.append([_KINDS[tag], p, [i for i in range(11) if mask & (1 << i)]])
        costs.append(err)
        weights.append((958003201.0 if p == list(range(12)) else 1.0) if tag == 0
                       else 1.0/330 if tag == 1 else 2.0)
    stats = dict(zip(_COUNTERS, counts.tolist(), strict=True))
    by_kind = {k: stats.pop(k) for k in _KINDS}
    for field in ('complete', 'closed', 'identity'):
        stats[field] = bool(stats[field])
    represented = []
    for (kind, _, _), w in zip(specs, weights):
        if w > 2:
            represented.append(w)
        else:
            total = by_kind[kind]-int(kind == 'serial' and stats['identity'])
            represented.append(w*max(1, total/weights.count(w)))
    stats.update(represented=represented, by_kind=by_kind if stats['complete'] else None,
                 compatible=sum(by_kind.values()) if stats['complete'] else None,
                 counted=by_kind, scale=scale, sign=sign, survivors=specs, costs=costs,
                 weights=weights, agreement=utility[:size].tolist())
    return specs[0], stats
