"""Block posterior enumeration, integer queue projection and one-type buyer."""
import ctypes as C
from collections import Counter
import hashlib
import json
import os


_BILL = """polls control_updates terms factors subproducts assignments retained
cdf_lookups conditional_weights simulated_ticks proposals rewrites
calibration_ticks loss_ticks adjusted_digits neighbors
unary_terms mixture_terms candidate_orders branches future_checks
fresh_trajectories selected_states selection_tests priced_decisions""".split()
_CLASSES = ['Keep', 'Flip', 'Stripe', 'Hold', 'Undo']


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _pack(rows, allowed):
    if not all(len(row) == 12 and all(type(a) is int and a in allowed for a in row) for row in rows):
        raise ValueError('expected twelve legal integers per order')
    return (C.c_int * (12*len(rows)))(*(a for row in rows for a in row))


def _spec(z):
    if z[0] != -1:
        return [z[0], [], [], []]
    return [-1, z[1:15], [z[15:18], z[18:21]], z[21:24]]


def _run(x, y, buyer):
    n = len(x)
    if len(y) != n or n < 2 or n > 32:
        raise ValueError('bad length')
    inputs = _pack(x, range(28))
    replies = _pack(y, [-1, 1])
    path = os.environ.get('BACKLOG_RIVAL_LIB', 'work/.cache/backlog/rival.so')
    f = C.CDLL(path).backlog
    i, u, d, p = C.c_int, C.c_uint64, C.c_double, C.POINTER
    f.argtypes = [i, p(i), p(i), i, p(u), p(i), p(d), p(d)]
    f.restype = i
    logs, out, stats, trace = (u*32)(), (i*50)(), (d*16)(), (d*(17*13*4))()
    if f(n, inputs, replies, buyer, logs, out, stats, trace) != len(_BILL):
        raise ValueError('native counter mismatch')
    work = dict(zip(_BILL, logs))
    if buyer:
        return out[:12], dict(work=work, script=out[12]//13, scores=digest(trace[:]),
                             information=stats[0], median=stats[1], law=stats[2],
                             value=stats[3], mode=stats[4:6], weights=stats[6:16])
    return _spec(out), dict(work=work, mass=dict(zip(_CLASSES, stats[:5])),
                            orientation=stats[5:7], calibrated=out[48],
                            map=dict(spec=_spec(out[24:48]), orientation=out[49],
                                     weight=stats[7], estimate=stats[8]),
                            neutral=stats[9], optimization=stats[10], estimate=stats[11],
                            effective=[trace[i:i+4] for i in range(0, 48, 4)])


def solve(x, y):
    if len(x) not in (16, 32):
        raise ValueError('expected 16 or 32 orders')
    return _run(x, y, False)


def choose(x, y):
    if len(x) != len(y) or len(x) >= 32:
        raise ValueError('bad length')
    if len(x) < 2:
        return [1-len(x)]*12, dict(method='opening', work={})
    if any(len({a//2 for a in row}) != 1 for row in x):
        raise ValueError('buyer requires one type per order')
    return _run(x, y, True)


def active(ask):
    x, y, events = [], [], []
    total = Counter()
    for i in range(32):
        w, event = choose(x, y)
        total.update(event['work'])
        event.update(before=digest([x, y, w]), order=i+1)
        events.append(event)
        answers = list(ask(list(w)))
        _pack([answers], [-1, 1])
        x.append(w)
        y.append(answers)
    return dict(x=x, y=y, events=events,
                work=dict(total, requests=32, moves=448, tokens=384, resets=32,
                          fields=768, responses=384))
