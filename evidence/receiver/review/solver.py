"""Exact conditioning and a single-program posterior decision for receiver probes."""
import ctypes as ct
from functools import lru_cache
import math
import numbers
import os
import time

N = 26880
TOTAL = 2*N*N
ACTIONS = 256 + 256*32
OPEN = ((453,), (449,))
FIELDS = ('count', 'latch', 'recheck', 'rectangles', 'peak_per_mode', 'splits',
          'pruned', 'unions', 'conditioning_word_positions', 'approvals',
          'eligibilities', 'joint_word_positions', 'action_box_pairs',
          'draws', 'metadata_goals', 'terminal_evaluations', 'deliveries',
          'proposals', 'duplicates', 'paid_check_steps', 'incompatible',
          'ranked', 'refinements', 'selected_id_hits', 'check_draws',
          'check_goals', 'check_id_hits', 'rng_calls')


def _int(v, n):
    if isinstance(v, bool) or not isinstance(v, numbers.Integral) or not 0 <= v < n:
        raise ValueError('out of range or noninteger')
    return int(v)


def context(p, q):
    """Group by proposal flags. Low five bits store comparisons and current flags."""
    return ((q & 7) << 5) | (~(p ^ q) & 24) | (p & 7)


def encode(p, q, s=None):
    p, q = _int(p, 32), _int(q, 32)
    x = context(p, q)
    return x if s is None else 256 + 32*x + (context(_int(s, 32), q) & 31)


def probe(code):
    """One canonical question realizing a direct feature or compatible fork."""
    code = _int(code, ACTIONS)
    x, z = (code, None) if code < 256 else divmod(code-256, 32)
    p, q = (~x & 24) | (x & 7), x >> 5
    word = [448+2*p, 897+2*q]
    if z is not None:
        s = (~z & 24) | (z & 7)
        word += [1408+2*s, word[1]]
    return word


def _decode(t):
    if (len(t) not in (2, 4) or t[0]//64 != 7 or t[0] % 2 or
            t[1]//64 != 14 or not t[1] % 2 or
            (len(t) == 4 and (t[2]//64 != 22 or t[2] % 2 or t[1] != t[3]))):
        raise ValueError('expected direct or fork question')
    p, q = (t[0]//2) % 32, (t[1]//2) % 32
    s = None if len(t) == 2 else (t[2]//2) % 32
    return encode(p, q, s), int(not ((p if s is None else s) & 2))


@lru_cache(1)
def _library():
    lib = ct.CDLL(os.environ['RECEIVER_LIB'])
    i, p = ct.c_int, ct.c_void_p
    lib.receiver_solve.argtypes = [i, p, i, i, p, p, p]
    lib.receiver_solve.restype = i
    return lib


def _run(data, action, scale):
    bill = (ct.c_uint64 * len(FIELDS))()
    model = (ct.c_int * 25)()
    votes = (ct.c_uint64 * ACTIONS)() if action == 1 else None
    rows = (ct.c_int * (2*len(data)))(*(v for row in data for v in row))
    err = _library().receiver_solve(len(data), rows, action, scale, bill, votes, model)
    if err:
        raise RuntimeError('receiver solver failure %d' % err)
    return dict(zip(FIELDS, bill)), votes, model


def _model(raw):
    mode = ('latch', 'recheck')[raw[0]]
    clauses = [list(raw[i:i+4]) for i in range(1, 25, 4)]
    return [mode, clauses[:3], clauses[3:]]


def _agreement(stats, a, b, c):
    return 0.5 + 0.5 * stats[c] / (stats[a]*stats[b])


class Posterior:
    """Chronological API. Rebuild the exact posterior at each decision."""
    def __init__(self):
        self.head = []
        self.data = []
        self.route = False

    def append(self, word, y):
        y = _int(y, 2)
        t = tuple(_int(v, 3136) for v in word)
        if len(self.head) < 2:
            if t != OPEN[len(self.head)]:
                raise ValueError('invalid commissioning')
            self.head.append(y)
            self.route = self.head[0] != y
            return
        if len(self.data) >= 30:
            raise ValueError('at most 32 purchases')
        code, route_bit = _decode(t)
        bit = y ^ self.sign
        if self.route and bit != route_bit:
            raise ValueError('inconsistent route history')
        self.data.append((code, bit))

    @property
    def sign(self):
        return 1 - self.head[0]

    def _solve(self, action, scale):
        if len(self.head) != 2:
            raise ValueError('missing openings')
        if self.route:
            stats, votes, raw = dict.fromkeys(FIELDS, 0), None, None
        else:
            stats, votes, raw = _run(self.data, action, scale)
        stats['by_mode'] = [stats.pop('latch'), stats.pop('recheck')]
        quiet = not self.route and all(b == 0 for _, b in self.data)
        # Units are 1/(10*N²) of the five-case prior. Fixed-sign linear
        # receives twice the compatible mass of one random-sign class.
        total = stats['count'] + (TOTAL if quiet else TOTAL//2 if self.route else 0)
        if not total:
            raise ValueError('observations incompatible with public source')
        stats.update(sign=self.sign, paid=len(self.data)+2, prior_units=total,
                     linear=quiet, route=self.route, complete=True)
        return stats, votes, raw

    def counts(self):
        """Structural count, per-mode count, and work for a complete reconstruction."""
        return self._solve(0, 1)[0]

    def propose(self):
        start = time.process_time_ns()
        if len(self.head) != 2 or len(self.data) >= 30:
            raise ValueError('proposal requires 2..31 purchases')
        stats, votes, _ = self._solve(1, 1)
        seen = {k for k, _ in self.data}
        n = stats['prior_units']
        if self.route:
            code = next(k for k in range(256) if k not in seen)
            hits = n*_decode(probe(code))[1]
            stats['ranked_queries'] = 1
        else:
            # Closest split in integer mass maximizes binary entropy. Sorted
            # action order breaks ties in favor of direct questions.
            code = min((k for k in range(ACTIONS) if k not in seen),
                       key=lambda k: abs(n - 2*votes[k]))
            hits = votes[code]
            stats['ranked_queries'] = ACTIONS-len(seen)
        p = hits/n
        entropy = -p*math.log2(p)-(1-p)*math.log2(1-p) if 0 < p < 1 else 0.0
        stats.update(action=code, one_units=n-hits if self.sign else hits,
                     entropy_bits=entropy, cpu_ns=time.process_time_ns()-start)
        return probe(code), stats

    def fit(self, scale=1):
        start = time.process_time_ns()
        if _int(scale, 5) < 1:
            raise ValueError('scale must be 1..4')
        quiet = all(b == 0 for _, b in self.data)
        stats, _, raw = self._solve(0 if quiet else 2, int(scale))
        if self.route or quiet:
            model = ['route' if self.route else 'linear', [], []]
        else:
            model = _model(raw)
            stats['estimate'] = _agreement(stats, 'draws', 'metadata_goals', 'selected_id_hits')
            stats['check'] = _agreement(stats, 'check_draws', 'check_goals', 'check_id_hits')
        stats.update(scale=int(scale), cpu_ns=time.process_time_ns()-start)
        return model, stats


def fit(x, y, scale=1):
    if len(x) != len(y):
        raise ValueError('unmatched histories')
    p = Posterior()
    for t, b in zip(x, y):
        p.append(t, b)
    return p.fit(scale)


def signature(model, full=False):
    """Unsigned equality on all short probes, or every finite history if full."""
    mode, approval, eligibility = model
    if mode in ('linear', 'route'):
        return (mode,)
    if mode not in ('latch', 'recheck'):
        raise ValueError('unknown policy')

    def mask(g, q):
        value = 0
        for c in range(32):
            state = (c >> 4, c >> 3 & 1, c >> 2 & 1, q >> 2,
                     c >> 1 & 1, q >> 1 & 1, c & 1, q & 1)
            if any(state[i] == b and state[j] == d for i, b, j, d in g):
                value |= 1 << c
        return value

    blocks = []
    for q in range(8):
        a, d = mask(approval, q), mask(eligibility, q)
        entry, succeed = d & ~a, a if mode == 'latch' else a & d
        survive = (~a & 0xffffffff) if mode == 'latch' else entry
        if not entry or not succeed:
            entry = succeed = survive = 0
        blocks.append((a, entry, succeed, survive if full else 0))
    return tuple(blocks)
