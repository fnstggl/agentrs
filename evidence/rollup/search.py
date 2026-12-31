"""Conventional temporal expression search on public resets only."""
import ctypes as ct
from functools import lru_cache
import os

import numpy as np


_NAMES = ('add', 'sub', 'min', 'max', 'lag', 'delta', 'sum3', 'min3', 'max3')
_WORK = ('attempts', 'rejected', 'duplicates', 'evaluations', 'merge_skips', 'nodes',
         'windows', 'enumerated', 'merged', 'random', 'mutated', 'crossed', 'local',
         'replaced', 'retained', 'profiles', 'profile_nodes', 'exact_hits', 'restarts',
         'rounds', 'contexts')


@lru_cache(1)
def _native():
    fn = ct.CDLL(os.environ['ROLLUP_SEARCH_LIB']).rollup_fit
    fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def _tree(tokens):
    stream = iter(tokens)

    def read():
        i = next(stream)
        if not 0 <= i < 15:
            raise RuntimeError('invalid token')
        if i < 6:
            return i
        return [_NAMES[i-6], read(), read()] if i < 10 else [_NAMES[i-6], read()]

    t = read()
    if next(stream, None) is not None:
        raise RuntimeError('trailing tokens')
    return t


def fit(x, y, scale=1):
    """Fit a fresh tree and sign, retaining a short bank for experimental design."""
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
    n = _native()(len(x), x.ctypes.data, y.ctypes.data, scale,
                  records.ctypes.data, counts.ctypes.data)
    if not 1 <= n <= 16:
        raise RuntimeError('invalid candidate count')
    trees = [_tree(seq[:length]) for _, _, length, *seq in records[:n].tolist()]
    stats = dict(zip(_WORK, counts.tolist(), strict=True))
    stats.update(survivors=trees, costs=records[:n, 0].tolist(), signs=records[:n, 1].tolist(),
                 scale=scale, node_rows=stats['nodes']*len(x)*8+stats['profile_nodes']*128,
                 complete=False)
    return trees[0], stats
