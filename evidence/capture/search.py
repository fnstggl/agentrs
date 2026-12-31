"""Public-prior inverse, ordered support counts and an approximate predictive decision."""
import ctypes as ct
from functools import lru_cache
import os

import numpy as np


_OPS = ('add', 'sub', 'min', 'max')
_BILL = ('triggers', 'payloads', 'trigger_classes', 'payload_classes', 'formula_ticks',
         'screen_ticks', 'payload_pairs', 'screen_rejects', 'projected_pairs', 'relaxed_rejects',
         'trigger_rejects', 'relaxed_edges', 'prefixes', 'branches', 'empty_masks', 'rectangles',
         'failed_branches', 'visits', 'capped', 'guard_count', 'copy_count', 'raw_count',
         'ordered_expansions', 'sampled_strata', 'draws', 'merged', 'rescored', 'probes', 'distances')


@lru_cache(1)
def _native():
    lib = ct.CDLL(os.environ['CAPTURE_SEARCH_LIB'])
    common = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int]+[ct.c_void_p]*4
    lib.capture_fit.argtypes = common+[ct.c_void_p]
    lib.capture_support.argtypes = common+[ct.c_int]
    lib.capture_fit.restype = lib.capture_support.restype = ct.c_int
    return lib


def _tree(row):
    mode, _, _, *body = row
    if mode == 0:
        return body[0]
    tree = []
    for j in (0, 1):
        a, b, f, c, g, side, p, q, op = body[9*j:9*j+9]
        trigger = ([_OPS[g], a, [_OPS[f], b, c]] if side else
                   [_OPS[g], [_OPS[f], a, b], c])
        tree.append([trigger, 1-j if mode == 1 else -1, [_OPS[op], p, q], j if mode == 1 else 1-j])
    return tree


def _run(x, y, scale, limit):
    x, y = np.asarray(x), np.asarray(y)
    if (x.ndim != 3 or not 4 <= len(x) <= 32 or x.shape[1:] != (8, 6) or
            y.shape != x.shape[:2] or x.dtype.kind not in 'iu' or y.dtype.kind not in 'iu'):
        raise ValueError('expected integers [n,8,6] and [n,8] with n in 4..32')
    if x.min() < -3 or x.max() > 3 or y.min() < -6 or y.max() > 6:
        raise ValueError('out of range')
    if type(scale) is not int or not 1 <= scale <= 10:
        raise ValueError('scale must be integer in 1..10')
    x, y = [np.require(a, dtype=np.int32, requirements=['C', 'A']) for a in (x, y)]
    size = limit or 16
    out = np.zeros((size, 21), dtype=np.int32)
    mass = np.zeros(size, dtype=np.int64)
    counts = np.zeros(8, dtype=np.int64)
    bill = np.zeros(len(_BILL), dtype=np.int64)
    args = (len(x), x.ctypes.data, y.ctypes.data, scale, out.ctypes.data, mass.ctypes.data)
    if limit:
        n = _native().capture_support(*args, counts.ctypes.data, bill.ctypes.data, limit)
    else:
        info = np.zeros((16, 2), dtype=np.float64)
        n = _native().capture_fit(*args, info.ctypes.data, counts.ctypes.data, bill.ctypes.data)
    if not 0 <= n <= size or (n == 0 and not limit):
        raise RuntimeError('inverse consistency failure')
    trees = [_tree(row) for row in out[:n].tolist()]
    stats = dict(zip(_BILL, bill.tolist(), strict=True))
    tally = {name: counts[2*k:2*k+2].tolist() for k, name in enumerate(('raw', 'guard', 'copy'))}
    m = mass[:n].tolist()
    total = int(counts[6])
    complete = not stats['capped']
    canonical = int(counts[7]) if complete else None
    limited = bool(limit and complete and canonical > limit)
    materialized = complete and not limited and not stats['sampled_strata']
    retained = sum(m)
    full = bool(materialized and total and retained == total and n == canonical)
    ties = not np.any(y)
    stats.update(scale=scale, costs=out[:n, 2].tolist(), signs=out[:n, 1].tolist(),
                 masses=m, weights=[v/retained if retained else 1/n for v in m],
                 complete=complete, materialized=materialized, full_support=full,
                 sign_tie=ties, posterior_complete=full and not ties, canonical=canonical,
                 compatible=int(counts[:6].sum()) if complete else None,
                 by_sign=tally if complete else None, counted=tally,
                 total_mass=total if complete else None)
    if limit:
        stats.update(limited=limited, limit=limit)
        if not complete or limited:
            return None, stats
        if n != canonical or retained != total:
            raise RuntimeError('support inconsistency')
        return trees, stats
    stats.update(survivors=trees, represented=info[:n, 1].tolist(), agreement=info[:n, 0].tolist())
    return trees[0], stats


def fit(x, y, scale=1):
    """Return uncalibrated syntax and a JSON-compatible receipt. See search.md for scope."""
    return _run(x, y, scale, 0)


def support(x, y, scale=1, limit=4096):
    """Assess all compatible canonical programs or None on search or expansion cap."""
    if type(limit) is not int or not 1 <= limit <= 65536:
        raise ValueError('limit must be integer in 1..65536')
    return _run(x, y, scale, limit)
