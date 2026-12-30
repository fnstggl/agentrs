"""Single-threaded annealed particle bank for normalized integrated measurements."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path

_COUNTERS = ('populations size stages particles proposals changed accepted crossed crossed_ok '
             'scored cells exchange resampled unique exact minimum reach limits retained predictions').split()


@lru_cache(1)
def _native():
    path = os.environ.get('STRATA_POOL_LIB') or Path(__file__).with_name('_pool.so').resolve()
    library = ct.CDLL(str(path))
    api = library.pooled_fit
    byte = ct.POINTER(ct.c_uint8)
    api.argtypes = [byte, ct.c_int, ct.c_int, byte, ct.POINTER(ct.c_double), ct.POINTER(ct.c_longlong)]
    api.restype = ct.c_int
    medoid = library.pooled_medoid
    fp = ct.POINTER(ct.c_double)
    medoid.argtypes = [byte, fp, ct.c_int, fp, ct.POINTER(ct.c_longlong)]
    medoid.restype = ct.c_int
    return api, medoid


def bank(rows, fast=False):
    """Return support, empirical masses and counters for dose and recovery jointly."""
    if not 1 <= len(rows) <= 32:
        raise ValueError('expected 1 to 32 observations')
    obs = []
    for word, y in rows:
        if len(word) != 32 or type(y) is not int or not 0 <= y <= 32:
            raise ValueError('invalid measurement')
        if any(type(t) is not int or not 0 <= t <= 192 for t in word):
            raise ValueError('invalid token')
        obs.extend(word)
        obs.append(y)
    data = (ct.c_uint8 * len(obs))(*obs)
    out = (ct.c_uint8 * (256*33))()
    weight = (ct.c_double * 256)()
    costs = (ct.c_longlong * len(_COUNTERS))()
    n = _native()[0](data, len(rows), int(fast), out, weight, costs)
    if n < 1 or n > 256:
        raise RuntimeError('invalid native bank')
    support = [[out[i:i+16], out[i+16:i+32], out[i+32]] for i in range(0, 33*n, 33)]
    masses = list(weight[:n])
    stats = dict(zip(_COUNTERS, costs))
    stats.update(rows=len(rows), fast=bool(fast), unresolved=stats['minimum'] != 0,
                 capped=bool(stats['limits']), compressed=stats['unique'] > n,
                 readings_scored=2*len(rows)*stats['scored'],
                 mode1_mass=sum(w for p, w in zip(support, masses) if p[2]),
                 effective=1./sum(w*w for w in masses))
    return support, masses, stats


def solve(rows, fast=False):
    """Maximize exact 48-site agreement within the returned support."""
    support, masses, stats = bank(rows, fast=fast)
    n = len(support)
    data = (ct.c_uint8*(33*n))(*(v for a, b, m in support for v in [*a, *b, m]))
    weights = (ct.c_double*n)(*masses)
    score = (ct.c_double*n)()
    signatures = ct.c_longlong()
    index = _native()[1](data, weights, n, score, ct.byref(signatures))
    if not 0 <= index < n:
        raise RuntimeError('invalid medoid')
    stats.update(predictions=n*(n-1)//2, signatures=signatures.value,
                 agreement=score[index], selected=index)
    return support[index], stats
