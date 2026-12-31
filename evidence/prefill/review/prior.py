"""Cold inference for explicit writes followed by one diagnostic default."""
from collections import Counter
import ctypes as ct
from functools import lru_cache
import os
import numpy as np

MODES = ('flat', 'last', 'total')
LINE = (6, 0, 0, 6, 0, 0, 0)
FIRST = (1, 5, 6, 0, 4, 3, 2)
FIELDS = ('possible', 'heavy', 'fixed', 'forbidden', 'residual', 'boxes',
          'attempts', 'read_failures', 'empty_domain', 'box_failures', 'unused_slot',
          'accepted', 'box_tests', 'write_assignments')
OPT = ('resamples', 'scored', 'profile_cells', 'kernel_terms', 'starts', 'rounds',
       'proposed', 'invalid', 'paid_checks', 'improvements', 'matchings', 'edge_scans')


@lru_cache(1)
def native():
    lib = ct.CDLL(os.environ['PREFILL_PRIOR_LIB'])
    i, p = ct.c_int, ct.c_void_p
    lib.prefill_prior.restype = i
    lib.prefill_prior.argtypes = [i, p, i, i, i]+[p]*4
    lib.prefill_agreement.restype = ct.c_double
    lib.prefill_agreement.argtypes = [i]*6
    return lib


def op(k, a, b):
    return (min(a, b), max(a, b), min(6, a+b), max(0, a-b), abs(a-b),
            (a+b)//2, 6-abs(a-b))[k]


def score(model, word):
    mode, shift, writers, readers = model
    slots = [0]*7
    a = int(word[0])
    for token in word[1:]:
        u = int(token)
        if u < 7:
            a = u
            continue
        if u < 154:
            key, value = u//7-1, u%7
            if mode != 'flat':
                j = writers[key]
                slots[j] = value if mode == 'last' else min(6, slots[j]+value)
        else:
            key = u-154
            value = 0 if mode == 'flat' else slots[readers[key]]
        a = op((key+shift)%7, a, value)
    return a


def _parse(x, y):
    if len(x) != len(y) or not 2 <= len(x) <= 32:
        raise ValueError('expected 2..32 paid replies')
    for row in x:
        if not 1 <= len(row) <= 6 or any(type(t) is not int and
                                        not isinstance(t, np.integer) for t in row):
            raise ValueError('invalid tokens')
    x = [list(map(int, row)) for row in x]
    y = np.asarray(y)
    if (y.shape != (len(x),) or y.dtype.kind not in 'iu' or y.min() < 0 or y.max() > 6
            or x[:2] != [[1], [1, 12]] or y[0] not in (1, 5)):
        raise ValueError('invalid commissioning history')
    flag = bool(y[0] == 5)
    unsigned = (6-y if flag else y).tolist()
    shift = FIRST.index(unsigned[1])
    raw = np.zeros((len(x)-2, 9), dtype=np.int32)
    for j, q in enumerate(x[2:]):
        reader = q[-1]-154
        if (not 4 <= len(q) <= 6 or not 0 <= q[0] <= 6 or not 0 <= reader < 21
                or q[-2] != LINE[reader%7] or any(not 7 <= k < 154 for k in q[1:-2])):
            raise ValueError('expected 1..3 explicit writes and a diagnostic default')
        value = unsigned[j+2]
        raw[j, :3] = reader, 6-value if reader%7 in (3, 6) else value, len(q)-3
        for t, z in enumerate(q[1:-2]):
            raw[j, 3+2*t:5+2*t] = z//7-1, z%7
    return x, y.astype(np.int16), flag, shift, raw


def decode(row):
    kind, *codes = row
    if not kind:
        return ['flat', 0, [], []]
    w, r = codes[:21], codes[21:]
    if set(w) != set(range(7)) or sorted(r) != sorted(list(range(7))*3) or kind not in (1, 2):
        raise RuntimeError('invalid assignment')
    order = {}
    return [MODES[kind], 0, [order.setdefault(i, len(order)) for i in w], [order[i] for i in r]]


def predict(models, flags, x):
    """Fast signed forecasts on the diagnostic probes only, excluding openings."""
    kinds = np.array([MODES.index(t[0]) for t in models])
    ws = np.array([m[2] or [0]*21 for m in models])
    rs = np.array([m[3] or [0]*21 for m in models])
    questions = [list(map(int, q)) for q in x]
    if any(len(q) not in (4, 5, 6) or not 0 <= q[0] <= 6 or not 154 <= q[-1] <= 174
           or q[-2] != LINE[(q[-1]-154)%7] or any(not 7 <= t < 154 for t in q[1:-2])
           for q in questions):
        raise ValueError('invalid diagnostic probe')
    b = np.array([q[-1]-154 for q in questions], dtype=int)
    memory = np.zeros((len(models), len(questions)), dtype=np.int16)
    for j in (1, 2, 3):
        token = np.array([q[j] if j < len(q)-2 else 7 for q in questions], dtype=int)
        present = np.array([j < len(q)-2 for q in questions])
        mask = present & (ws[:, token//7-1] == rs[:, b]) & (kinds[:, None] != 0)
        v = token%7
        memory = np.where(mask, np.where(kinds[:, None] == 1, v, np.minimum(6, memory+v)), memory)
    z = np.where(b%7 == 5, memory//2, np.where((b%7 == 3) | (b%7 == 6), 6-memory, memory))
    for i, model in enumerate(models):
        if model[1]:
            z[i] = [op((k+model[1])%7, LINE[k%7], 0) for k in b]
    return np.where(np.asarray(flags)[:, None], 6-z, z)


def _run(x, y, scale, optimize):
    if type(scale) is not int or not 1 <= scale <= 10:
        raise ValueError('scale must be integer in 1..10')
    x, y, flag, shift, data = _parse(x, y)
    initial = ['flat', shift, [], []]

    def errors(model):
        a = np.asarray([score(model, q) for q in x])
        return [int(np.abs(a-y).sum()), int(np.abs(6-a-y).sum())]

    flat = min(errors(initial)) == 0
    counters = np.zeros(2*len(FIELDS)+len(OPT), dtype=np.int64)
    metrics = np.zeros(8, dtype=np.float64)
    pool = np.zeros((257, 43), dtype=np.int32)
    best = np.zeros(43, dtype=np.int32)
    size = int(flat)
    if not shift:
        size = native().prefill_prior(len(data), data.ctypes.data, flat, scale, optimize,
                                     pool.ctypes.data, best.ctypes.data, counters.ctypes.data,
                                     metrics.ctypes.data)
        if not 0 <= size <= 257:
            raise RuntimeError('invalid sampler output')
    strata = {}
    mass = {'flat': (1/6 if shift else 2) if flat else 0.}
    for j, kind in enumerate(MODES[1:]):
        receipt = dict(zip(FIELDS, counters[j*len(FIELDS):(j+1)*len(FIELDS)].tolist()))
        likelihood, ess, peak = metrics[j*3:j*3+3].tolist()
        receipt.update(likelihood=likelihood, ess=ess, peak_share=peak)
        strata[kind] = receipt
        mass[kind] = likelihood
    complete = not any(q['possible'] for q in strata.values())
    counts = Counter(map(tuple, pool[:size].tolist()))
    models, weights = [], []
    for row, count in counts.items():
        models.append(initial if shift else decode(row))
        weights.append(mass[MODES[row[0]]]*count/(128 if row[0] else 1))
    fallback = not models
    if fallback:
        models, weights = [initial], [1.]
    total = sum(weights)
    weights = [p/total for p in weights]
    if not fallback and len(x) > 2:
        pred = predict(models, [flag]*len(models), x[2:])
        if not np.all(pred == y[None, 2:]):
            raise RuntimeError('incompatible posterior sample')
    winner = decode(best.tolist()) if optimize and not (shift or fallback) else models[0]
    err = errors(winner)
    if not fallback and err[int(flag)]:
        raise RuntimeError('incompatible winner')
    sign = err[1] < err[0]
    stats = dict(scale=scale, flag=sign, errors=err, cost=min(err), fallback=fallback,
                 complete=complete, flat_dominates=flat, strata=strata, mode_mass=mass, survivors=models,
                 flags=[sign if fallback else flag]*len(models), weights=weights,
                 costs=[min(err) if fallback else 0]*len(models),
                 decision=dict(zip(OPT, counters[-len(OPT):].tolist())),
                 initial_quality=float(metrics[6]) if optimize and not (fallback or flat) else None,
                 estimated_quality=float(metrics[7]) if optimize and not (fallback or flat) else None)
    return winner, stats


def bank(x, y, scale=1):
    """Conditional representatives for buying, without optimizing a single decision."""
    _, s = _run(x, y, scale, False)
    return s['survivors'], s


def fit(x, y, scale=1):
    """Select one graph. The optimized decision can be outside the exposed sample."""
    return _run(x, y, scale, True)
