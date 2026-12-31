"""Posterior optimization of local forecast rules and public feedback purchases."""
from collections import Counter
import ctypes as C
import hashlib
import itertools
import json
import os


_FIELDS = """layouts_considered rings obs updates scored_rings hypothesis_terms
signed_margins local_tests knapsack_steps candidate_words bank_states
outcomes path_cells scenarios local_updates targeting_tests
stratified_draws active_steps moves_tried""".split()
_CLASSES = ('Keep', 'Flip', 'Stripe', 'Recent', 'Agreement')
_PAIRS = [list(itertools.combinations([j for j in range(10) if j != i], 2)) for i in range(10)]


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _values(rows, allowed):
    if not all(len(row) == 12 and all(type(v) is int and v in allowed for v in row) for row in rows):
        raise ValueError('invalid twelve-poll data')
    return (C.c_int * (12 * len(rows)))(*(v for r in rows for v in r))


def _estimate(x, y, buying):
    n = len(x)
    if n != len(y) or n > 32 or n < 2:
        raise ValueError('invalid prefix')
    obs, replies = _values(x, range(20)), _values(y, (-1, 1))
    code = C.CDLL(os.environ.get('BEACONS_RIVAL_LIB', 'work/.cache/beacons/rival.so')).beacons
    i, d, u, p = C.c_int, C.c_double, C.c_uint64, C.POINTER
    code.argtypes = [i, p(i), p(i), i, p(i), p(u), p(d), p(d)]
    code.restype = i
    out, bill, scores, trace = (i * 57)(), (u * 32)(), (d * 14)(), (d * (30 * 16))()
    size = code(n, obs, replies, buying, out, bill, scores, trace)
    if size != len(_FIELDS):
        raise ValueError('incompatible native library')
    spec = [out[0], [] if out[0] >= 0 else [out[j:j+3] for j in range(1, 31, 3)]]
    key = out[33]
    peak = [key, []] if key >= 0 else [-1, [[*_PAIRS[i][j], -key] for i, j in enumerate(out[35:45])]]
    info = dict(work=dict(zip(_FIELDS, bill)), mass=dict(zip(_CLASSES, scores[:5])),
                peak=dict(spec=peak, sign=out[34], weight=scores[5]),
                truth_second=scores[6], gain=scores[7], relaxed_local_gain=scores[8],
                q=scores[9], corr=out[31], relaxed_corr=out[32])
    if buying:
        info.update(information=scores[10], movement=scores[11], switch=scores[12],
                    utility=scores[13], candidates=digest(trace[:]), forecast=spec)
        return out[45:], info
    return spec, info


def solve(x, y):
    if len(x) not in (16, 32):
        raise ValueError('fit needs 16 or 32 orders')
    return _estimate(x, y, False)


def choose(x, y):
    if len(x) != len(y) or len(x) >= 32:
        raise ValueError('invalid prefix')
    if len(x) < 2:
        return [1 + 2 * len(x)] * 12, dict(method='opening', work={})
    return _estimate(x, y, True)


def active(ask):
    x, y, events = [], [], []
    totals = Counter()
    for t in range(32):
        word, event = choose(x, y)
        totals.update(event['work'])
        event.update(before=digest([x, y, word]), order=t + 1)
        events.append(event)
        answers = list(ask(list(word)))
        _values([answers], (-1, 1))
        x.append(word)
        y.append(answers)
    return dict(x=x, y=y, events=events, work=dict(totals, requests=32, moves=448,
                fields=768, tokens=384, responses=384, resets=32))
