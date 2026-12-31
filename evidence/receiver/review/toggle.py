"""Pre-freeze experiment based on counterfactual retry-mode changes."""
import ctypes as ct
from functools import lru_cache
import math
import os
import time

if __package__:
    from . import solver
else:
    import solver


@lru_cache(1)
def _native():
    lib = ct.CDLL(os.environ['RECEIVER_TOGGLE_LIB'])
    lib.receiver_toggle.argtypes = [ct.c_int]+[ct.c_void_p]*4
    lib.receiver_toggle.restype = ct.c_int
    return lib


def _masses(data):
    b = (ct.c_uint64 * len(solver.FIELDS))()
    v, change = [(ct.c_uint64 * solver.ACTIONS)() for _ in range(2)]
    rows = (ct.c_int * (2*len(data)))(*(j for pair in data for j in pair))
    err = _native().receiver_toggle(len(data), rows, b, v, change)
    if err:
        raise RuntimeError('toggle solver failure %d' % err)
    stats = dict(zip(solver.FIELDS, b))
    stats['by_mode'] = [stats.pop('latch'), stats.pop('recheck')]
    return stats, v, change


def _choose(votes, change, n, seen):
    best = second = None
    eligible = 0
    for k in range(solver.ACTIONS):
        if k in seen:
            continue
        distance = abs(n - 2*votes[k])
        if second is None or (distance,k)<second:
            second = (distance,k)
        if 5*min(votes[k],n-votes[k])>=2*n:
            eligible += 1
            key = (-change[k],distance,k)
            if best is None or key<best:
                best=key
    return (best or second)[-1], eligible


class Posterior(solver.Posterior):
    """Maximize toggle probability subject to a two-fifths minority mass."""
    def propose(self):
        if len(self.head)!=2 or len(self.data)>=14:
            return super().propose()
        if self.route:
            word, stats = super().propose()
            stats.update(eligible_queries=0, toggle_units=0, fallback=True)
            return word, stats
        start=time.process_time_ns()
        stats,votes,changes=_masses(self.data)
        quiet=all(not reply for _,reply in self.data)
        n=stats['count']+solver.TOTAL*quiet
        if not n:
            raise ValueError('observations incompatible with public source')
        seen={code for code,_ in self.data}
        code,eligible=_choose(votes,changes,n,seen)
        hits=n-votes[code] if self.sign else votes[code]
        p=hits/n
        entropy=-p*math.log2(p)-(1-p)*math.log2(1-p) if 0<p<1 else 0.0
        stats.update(action=code, one_units=hits, prior_units=n, entropy_bits=entropy,
                     paid=len(self.data)+2, sign=self.sign, complete=True,
                     route=False, linear=quiet, ranked_queries=solver.ACTIONS-len(seen),
                     eligible_queries=eligible, toggle_units=changes[code],
                     fallback=not eligible, cpu_ns=time.process_time_ns()-start)
        return solver.probe(code),stats
