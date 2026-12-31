"""Reader-wise decisions on the existing conventional posterior sample."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import json
import os
import numpy as np

if __package__:
    from . import prior
else:
    from prefill.review import prior

FULL = (1 << 21)-1
COUNTERS = ('atoms', 'evaluations', 'terms', 'roots', 'visits', 'bound_terms', 'closed',
            'fixed', 'branches', 'leaves', 'unsolved')


@lru_cache(1)
def native():
    lib = ct.CDLL(os.environ['PREFILL_PARTIAL_LIB'])
    i, p = ct.c_int, ct.c_void_p
    lib.partial_decide.argtypes = [i, p, p, p, i, i, p, p, p]
    lib.partial_decide.restype = i
    lib.partial_value.argtypes = [i]*6
    lib.partial_value.restype = ct.c_double
    return lib


def solve(laws, masks, weights, cap, allow=FULL):
    if not 1 <= len(laws) <= 257 or type(cap) is not int or not 1 <= cap <= 1000000:
        raise ValueError('invalid work limit or bank size')
    law, mask = np.asarray(laws), np.asarray(masks)
    w = np.ascontiguousarray(weights, dtype=np.float64)
    n = len(law)
    if (law.shape != (n,) or mask.shape != (n, 21) or w.shape != (n,) or
            law.dtype.kind not in 'iu' or mask.dtype.kind not in 'iu' or
            law.min() < 0 or law.max() > 1 or mask.min() < 0 or mask.max() > FULL
            or type(allow) is not int or not 0 <= allow <= FULL):
        raise ValueError('invalid posterior')
    law = np.ascontiguousarray(law, dtype=np.int32)
    mask = np.ascontiguousarray(mask, dtype=np.int32)
    choices = np.empty((21, 4), dtype=np.int32)
    scores = np.empty((21, 3), dtype=np.float64)
    work = np.empty((21, len(COUNTERS)), dtype=np.int64)
    status = native().partial_decide(n, law.ctypes.data, mask.ctypes.data, w.ctypes.data,
                                     cap, allow, choices.ctypes.data, scores.ctypes.data,
                                     work.ctypes.data)
    if status:
        raise ValueError('invalid posterior masses or membership cardinality')
    return choices, scores, work


def convert(models):
    kinds, masks = [], []
    for mode, shift, writers, readers in models:
        if shift:
            raise ValueError('unexpected route inside memory bank')
        kinds.append(int(mode == 'total'))
        if mode == 'flat':
            masks.append([0]*21)
            continue
        slots = [0]*7
        for i, slot in enumerate(writers):
            slots[slot] |= 1 << i
        masks.append([slots[r] for r in readers])
    return kinds, masks


def score(model, word):
    shift, laws, masks = model
    state = [0]*21
    for v in map(int, word):
        if v < 7:
            a = v
            continue
        if v < 154:
            key, value = divmod(v-7, 7)
            for r in range(21):
                if masks[r] >> key & 1:
                    state[r] = min(6, state[r]+value) if laws[r] else value
        else:
            key = v-154
            value = state[key]
        a = prior.op((key+shift) % 7, a, value)
    return a


def errors(model, x, y):
    unsigned = np.array([score(model, row) for row in x], dtype=np.int32)
    y = np.asarray(y, dtype=np.int32)
    return [int(abs(unsigned-y).sum()), int(abs(6-unsigned-y).sum())]


def _repair(x, y, reverse, choices, values):
    # Each reader contributes independently to the signed-error margin.
    # Compare its open choice with its best compatible posterior alternative.
    benefit = np.zeros((21, 2), dtype=int)
    for i, (q, answer) in enumerate(zip(x[2:], y[2:], strict=True)):
        reader = int(q[-1])-154
        target = 6-int(answer) if reverse else int(answer)
        for col in range(2):
            raw = score([0, choices[:, 2*col], choices[:, 2*col+1]], q)
            benefit[reader, col] += abs(6-raw-target)-abs(raw-target)
    states = {8: (0., 0)}
    transitions = 0
    for i, row in enumerate(benefit):
        next_states = {}
        for existing, (value, bits) in states.items():
            for j in range(2):
                margin = existing+int(row[j])
                pair = value+values[i, j], bits | (j << i)
                transitions += 1
                if margin not in next_states or pair[0] > next_states[margin][0]:
                    next_states[margin] = pair
        states = next_states
    _, selected = max(pair for margin, pair in states.items() if margin >= int(reverse))
    return [i for i in range(21) if selected >> i & 1], transitions


def fit(x, y, scale=1):
    """Return [shift, laws, masks] and a deterministic work receipt."""
    models, info = prior.bank(x, y, scale=scale)
    source = {k: v for k, v in info.items() if k not in ('survivors', 'flags', 'weights', 'costs')}
    raw = json.dumps(info, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()
    stats = dict(scale=scale, source=source, bank_hash=sha256(raw).hexdigest(), retained=len(models),
                 fallback=info['fallback'], orientation=bool(y[0] == 5), replaced=[],
                 repair_transitions=0, work={}, search_complete=False)
    if info['flat_dominates'] or info['fallback']:
        model = [models[0][1], [0]*21, [0]*21]
        stats.update(control=True, search_complete=not info['fallback'])
    else:
        kinds, masks = convert(models)
        cap = 1024*scale
        choices, values, work = solve(kinds, masks, info['weights'], cap)
        model = [0, choices[:, 0].tolist(), choices[:, 1].tolist()]
        paid = errors(model, x, y)
        stats.update(control=False, cap=cap, work=dict(zip(COUNTERS, work.sum(0).tolist())),
                     search_complete=not bool(work[:, -1].any()), sampled_best=values[:, 1].tolist(),
                     open_best=values[:, 0].tolist(), gaps=values[:, 2].tolist(),
                     orientation_errors=paid)
        if (paid[1] < paid[0]) != stats['orientation']:
            repair, steps = _repair(x, y, stats['orientation'], choices, values)
            for j in repair:
                model[1][j], model[2][j] = choices[j, 2:].tolist()
            stats.update(replaced=repair, repair_transitions=steps)
        stats['estimated_quality'] = float(np.mean([
            values[i, int(i in stats['replaced'])] for i in range(21)]))
    costs = errors(model, x, y)
    stats.update(errors=costs, flag=costs[1] < costs[0], cost=min(costs))
    if not info['fallback'] and stats['flag'] != stats['orientation']:
        raise RuntimeError('failed to preserve the calibrated readout')
    return model, stats
