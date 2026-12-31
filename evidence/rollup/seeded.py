"""Counterfactual proposal supply for the otherwise frozen rollup search."""
import ctypes as ct
from functools import lru_cache
import os

import numpy as np

if __package__:
    from .search import _NAMES, _WORK, _tree
else:
    from search import _NAMES, _WORK, _tree


@lru_cache(1)
def _native():
    fn = ct.CDLL(os.environ['ROLLUP_SEED_LIB']).rollup_seeded
    fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int,
                   ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def _encode(tree):
    code = []

    def visit(t):
        if len(code) >= 15:
            raise ValueError('seed exceeds 15 nodes')
        if type(t) is int and 0 <= t < 6:
            code.append(t)
            return
        if (type(t) not in (list, tuple) or not t or type(t[0]) is not str or
                t[0] not in _NAMES):
            raise ValueError('invalid seed node')
        op = 6+_NAMES.index(t[0])
        if len(t) != (3 if op < 10 else 2):
            raise ValueError('wrong seed arity')
        code.append(op)
        for child in t[1:]:
            visit(child)

    visit(tree)
    if sum(i < 6 for i in code) > 7 or sum(i >= 10 for i in code) > 2:
        raise ValueError('seed exceeds leaf or window allowance')
    return tuple(code)


def _trace(codes, trace, out, restarts):
    rows = trace.tolist()
    # Per-input flags are 40-bit masks of restarts. FIRST gives the first slot
    # with identical syntax, also the index used in all membership records.
    unique = [i for i, row in enumerate(rows) if i == row[0]]
    costs = [None if rows[r[0]][1] < 0 else rows[r[0]][1] for r in rows]
    signs = [rows[r[0]][2] or None for r in rows]
    live = {codes[i]: i for i in unique}
    survivors = [live.get(tuple(seq[:length])) for _, _, length, *seq in out]
    attempts = len(codes)*restarts
    evaluations = sum(r[3].bit_count() for r in rows)
    duplicates = sum(r[4].bit_count() for r in rows)
    rejected = attempts-evaluations-duplicates
    if rejected:
        raise RuntimeError('missing seed accounting')
    admitted = [[i for i in unique if ((rows[i][3] & ~rows[i][5] & rows[i][6]) >> j) & 1]
                for j in range(restarts)]
    late = [[i for i in unique if (rows[i][7] >> j) & 1] for j in range(restarts)]
    active = sorted(set(i for batch in admitted for i in batch))
    new_scored = sum((r[3] & ~r[5]).bit_count() for r in rows)
    count = sum(map(len, admitted))
    best = min((i for i in unique if costs[i] is not None), key=costs.__getitem__, default=None)
    return dict(offered=len(codes), unique=len(unique), tokens=sum(map(len, codes)),
                attempts=attempts, evaluations=evaluations, duplicates=duplicates, rejected=rejected,
                costs=costs, signs=signs, best_index=best, best_cost=costs[best] if best is not None else None,
                preexisting=sum(rows[i][5].bit_count() for i in unique),
                new_scored=new_scored, pruned=new_scored-count,
                admitted=count, admitted_unique=len(active),
                admitted_by_restart=admitted, last_by_restart=late,
                exact=[i for i in unique if costs[i] == 0],
                exact_admitted=[i for i in active if costs[i] == 0],
                archive_indices=[i for i in unique if rows[i][8]], survivor_indices=survivors,
                winner_index=survivors[0], final_is_seed=survivors[0] is not None)


def fit(x, y, seeds, scale=1):
    """Replace initial whole-tree proposal slots in each executed restart."""
    if type(seeds) not in (list, tuple) or len(seeds) > 1024:
        raise ValueError('expected up to 1024 seed expressions')
    codes = [_encode(t) for t in seeds]
    data = np.zeros((len(codes), 16), np.int32)
    for i, seq in enumerate(codes):
        data[i, :1+len(seq)] = (len(seq), *seq)
    x, y = np.asarray(x), np.asarray(y)
    if (x.ndim != 3 or not 1 <= len(x) <= 32 or x.shape[1:] != (8, 6) or
            y.shape != x.shape[:2] or x.dtype.kind not in 'iu' or y.dtype.kind not in 'iu'):
        raise ValueError('expected integers [n,8,6] and [n,8] with n in 1..32')
    if x.min() < -3 or x.max() > 3 or y.min() < -189 or y.max() > 189:
        raise ValueError('invalid values')
    if type(scale) is not int or not 1 <= scale <= 10:
        raise ValueError('scale must be an integer in 1..10')
    x, y = [np.require(a, dtype=np.int32, requirements=['C', 'A']) for a in (x, y)]
    records = np.empty((16, 18), np.int32)
    counts = np.empty(len(_WORK), np.int64)
    flags = np.empty((len(codes), 9), np.int64)
    n = _native()(len(x), x.ctypes.data, y.ctypes.data, scale, records.ctypes.data,
                  counts.ctypes.data, len(codes), data.ctypes.data, flags.ctypes.data)
    if not 1 <= n <= 16:
        raise RuntimeError('invalid candidate count or seed')
    out = records[:n].tolist()
    trees = [_tree(seq[:length]) for _, _, length, *seq in out]
    stats = dict(zip(_WORK, counts.tolist(), strict=True))
    provenance = _trace(codes, flags, out, stats['restarts'])
    stats.update(survivors=trees, costs=records[:n, 0].tolist(), signs=records[:n, 1].tolist(),
                 scale=scale, node_rows=stats['nodes']*len(x)*8+stats['profile_nodes']*128,
                 complete=False, injected=provenance['attempts'], provenance=provenance)
    return trees[0], stats
