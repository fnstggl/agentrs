"""Post-fit alias counts. No held-out histories, support sampled nowhere."""
import ctypes as ct
from functools import lru_cache
import os
if __package__:
    from .solver import Posterior, TOTAL, _int
else:
    from solver import Posterior, TOTAL, _int


@lru_cache(1)
def _lib():
    lib = ct.CDLL(os.environ['RECEIVER_DIVERSITY_LIB'])
    lib.receiver_diversity.argtypes = [ct.c_int, ct.c_void_p, ct.c_uint64, ct.c_void_p]
    lib.receiver_diversity.restype = ct.c_int
    return lib


def counts(x, y, cap=1000000):
    """Counts concern structural models only. Controls are separate flags."""
    cap = _int(cap, TOTAL+1)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError('unmatched or incomplete histories')
    p = Posterior()
    for question, reply in zip(x, y):
        p.append(question, reply)
    keys = ('count', 'direct', 'probes', 'full', 'split', 'split_mass', 'largest', 'scanned')
    out = (ct.c_uint64 * len(keys))()
    if not p.route:
        rows = (ct.c_int * (2*len(p.data)))(*(v for row in p.data for v in row))
        err = _lib().receiver_diversity(len(p.data), rows, cap, out)
        if err:
            raise RuntimeError('diversity solver failure %d' % err)
    stats = dict(zip(keys, out))
    linear = not p.route and all(b == 0 for _, b in p.data)
    if not (p.route or linear or stats['count']):
        raise ValueError('incompatible history')
    stats.update(linear=linear, route=p.route, complete=stats['count'] <= cap, cap=cap)
    if not stats['complete']:
        for k in keys[2:-1]:
            stats[k] = None
    return stats
