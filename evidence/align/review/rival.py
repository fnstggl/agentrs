"""Pooled reverse alignment solver and complete-order noise separation design."""
import ctypes as C
from collections import Counter
import hashlib
import json
import os
import random


FIELDS = """control_ticks calibration_ticks count_trials count_vectors starts nodes spec_tests
count_rejects vector_tests vector_updates bound_kills exact_leaves walk_steps
walk_fits walk_accepted duplicates predictions projections probes forward_ticks
restarts mutations aux_ticks observations accepted walk_ticks comparisons""".split()


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


def _orders(rows, low, high):
    if not all(len(r) == 12 and all(type(v) is int and low <= v <= high for v in r) for r in rows):
        raise ValueError('expected 12 in-range integers per order')
    return (C.c_int * (12 * len(rows)))(*(v for r in rows for v in r))


def _model(raw):
    kind, sign, loss, extra, *pairs = raw
    spec = [pairs[0], []] if kind == 2 else [[kind] * 8, pairs]
    return dict(spec=spec, sign=sign, loss=loss, excess=extra)


def _run(x, y, purpose, limit):
    n = len(x)
    if n != len(y) or not (2 <= n <= 32) or type(limit) is not int or not 0 < limit <= 10 ** 10:
        raise ValueError('invalid length or work')
    ix = _orders(x, 0, 9)
    iy = _orders(y, -9, 9)
    code = C.CDLL(os.getenv('ALIGN_RIVAL_LIB', 'work/.cache/align/rival.so')).alignsearch
    i, u, f = C.c_int, C.c_uint64, C.c_double
    ptr = C.POINTER
    code.argtypes = [i, ptr(i), ptr(i), i, u, ptr(i), ptr(u), ptr(u), ptr(f), ptr(u)]
    code.restype = i
    a, w, b, q, hist = (i * 24)(), (u * len(FIELDS))(), (u * 17)(), (f * 4)(), (u * (6 * 385))()
    okay = code(n, ix, iy, purpose, limit, a, w, b, q, hist)
    signed = {}
    for s, start in [('+', 1), ('-', 7)]:
        counts, pooled, cut_s, cut_e, skip, edit = b[start:start + 6]
        signed[s] = dict(count_cases_seen=counts, relaxed=bool(pooled),
                         skip=skip, edit=edit, cuts=[bool(cut_s), bool(cut_e)])
    info = dict(work=dict(zip(FIELDS, w)), limit=limit, signed=signed, keys=b[0],
                complete=bool(b[13]), representatives=b[14], candidates=b[15],
                hard=bool(b[16]), top_weight=q[0], mass=q[1])
    if purpose == 2:
        names = ['skip+', 'edit+', 'skip-', 'edit-', 'zero', 'other']
        loss = {name: {str(j): count for j, count in enumerate(hist[385*i:385*i+385]) if count}
                for i, name in enumerate(names)}
        masses = [multiplicity * 2.**(-int(v)) / ((2 * 45**8) if name[0] in 'se' else
                   18 if name == 'other' else 1)
                  for name in names for v, multiplicity in loss[name].items()]
        import math
        total = math.fsum(masses)
        top = max((2.**(-int(v)) / ((2 * 45**8) if name[0] in 'se' else
                   18 if name == 'other' else 1)
                   for name in names for v in loss[name]), default=0)
        for field in ('representatives', 'hard'):
            del info[field]
        info.update(by_loss=loss, candidates=b[0]+w[FIELDS.index('exact_leaves')], mass=total,
                    top_weight=top / total if total else None)
        return None, info
    if not okay:
        return None, info
    info['peak'] = _model(a[:12])
    if purpose == 1:
        info.update(separation=q[2], forecast=digest(hist[:204]))
        return a[12:], info
    chosen = _model(a[12:])
    info.update(selected=chosen, estimated=q[2:] if w[FIELDS.index('projections')] else None)
    return chosen['spec'], info


def solve(x, y):
    """Cold fit using no buyer state."""
    if len(x) not in (16, 32):
        raise ValueError('fit requires 16 or 32 orders')
    spec, detail = _run(x, y, 0, 20_000_000)
    return spec if spec is not None else [0, []], detail


def census(x, y, limit=100_000_000):
    """Separate support diagnostic. No rescue on truncated searches."""
    return _run(x, y, 2, limit)[1]


def choose(x, y):
    """Single decision from the paid prefix."""
    n = len(x)
    if len(y) != n or n >= 32:
        raise ValueError('bad prefix')
    if n < 2:
        return [n] * 12, dict(method='opening')
    g = random.Random(482003 + n)
    if n < 10:
        return [n] * 8 + g.sample([j for j in range(10) if j != n], 4), dict(method='count')
    if n < 13:
        return g.sample(range(10), 10) + g.choices(range(10), k=2), dict(method='spread')
    order, info = _run(x, y, 1, 1_500_000 if n < 16 else 4_000_000)
    if order is None:
        return g.choices(range(10), k=12), dict(method='fallback', inference=info)
    return order, dict(method='separation', inference=info)


def active(ask):
    x, y, events = [], [], []
    total = Counter()
    for purchase in range(32):
        order, event = choose(x, y)
        event.update(before=digest([x, y, order]), purchase=purchase + 1)
        total.update(event.get('inference', {}).get('work', {}))
        events.append(event)
        response = list(ask(list(order)))
        _orders([response], -9, 9)
        x.append(order)
        y.append(response)
    return dict(x=x, y=y, events=events,
                work=dict(total, requests=len(x), moves=14 * len(x), responses=12 * len(y)))
