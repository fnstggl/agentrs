"""Cold partial-permutation posterior. See prior.md for counts, caps and decision scope."""
import ctypes as ct
from functools import lru_cache
from math import factorial, fsum
import os

import numpy as np

STYLES = ('immediate', 'priority', 'pending')
TIERS = 6**7
TOTAL = factorial(21)
BILL = ('dp_terms', 'active', 'depth', 'max_states', 'edges', 'forbidden', 'checks',
        'failed', 'completion_edges', 'state_cap', 'edge_cap', 'states', 'drawn', 'rejected',
        'accepted', 'sampled')


@lru_cache(1)
def native():
    lib = ct.CDLL(os.environ['INFIX_PRIOR_LIB'])
    integer, address = ct.c_int, ct.c_void_p
    lib.infix_conditional.argtypes = [integer, integer]+[address]*3+[integer]+[address]*3
    lib.infix_conditional.restype = integer
    lib.infix_predict.argtypes = [integer, address, integer, address, address, address]
    lib.infix_predict.restype = None
    return lib


def pack(x, length):
    if not 1 <= len(x) <= (32 if length == 6 else 100000):
        raise ValueError('invalid number of expressions')
    tokens = np.zeros((len(x), 13), dtype=np.int32)
    sizes = np.empty(len(x), dtype=np.int32)
    for j, word in enumerate(x):
        if (not 1 <= len(word) <= length or any(type(k) is not int and
                                              not isinstance(k, np.integer) for k in word)
                or not 0 <= word[0] <= 6 or any(not 7 <= k <= 153 for k in word[1:])):
            raise ValueError('invalid expression')
        tokens[j, :len(word)] = word
        sizes[j] = len(word)
    return tokens, sizes


def assignments(candidates):
    values = np.asarray([row[1] for row in candidates])
    if (not len(candidates) or values.dtype.kind not in 'iu' or values.shape != (len(candidates), 21)
            or not (np.sort(values, axis=1) == np.arange(21)).all()):
        raise ValueError('invalid dictionary')
    return np.ascontiguousarray(np.column_stack(([STYLES.index(a) for a, _ in candidates], values)),
                                dtype=np.int32)


def evaluate(models, words):
    x, lengths = words
    z = np.empty((len(models), len(x)), dtype=np.int8)
    native().infix_predict(len(models), models.ctypes.data, len(x), x.ctypes.data,
                           lengths.ctypes.data, z.ctypes.data)
    return z


def predict(candidates, flags, x):
    """Signed predictions on one or more expressions with 0..12 operations."""
    flags = np.asarray(flags)
    if flags.shape != (len(candidates),) or not np.isin(flags, (0, 1)).all():
        raise ValueError('invalid reversal flags')
    result = evaluate(assignments(candidates), pack(x, 13))
    return np.where(flags[:, None], 6-result, result)


def conditional(kind, words, target, limit):
    x, sizes = words
    z = np.ascontiguousarray(target, dtype=np.int32)
    models = np.empty((limit, 21), dtype=np.int32)
    bill = np.empty(len(BILL), dtype=np.int64)
    masses = np.empty(4, dtype=np.uint64)
    n = native().infix_conditional(kind, len(z), x.ctypes.data, sizes.ctypes.data, z.ctypes.data,
                                   limit, models.ctypes.data, bill.ctypes.data, masses.ctypes.data)
    if not 0 <= n <= limit:
        raise RuntimeError('invalid prior result')
    info = dict(zip(BILL, bill.tolist(), strict=True))
    a, b, c, d = masses.tolist()
    base = c+(d << 64)
    exact = not (info['state_cap'] or info['edge_cap'])
    estimate = base if exact else base*info['accepted']/info['drawn']
    info.update(style=STYLES[kind], unary=a+(b << 64), base=base, count=base if exact else None,
                complete=exact, estimated=estimate, retained=n)
    if not info['sampled'] and base != n*(1 if kind else TIERS):
        raise RuntimeError('incomplete terminal expansion')
    return models[:n].tolist(), info


@lru_cache(1)
def goals():
    # Independent unsupervised profiles with the public distribution of lengths.
    rng = np.random.default_rng(12351041)
    sizes = np.repeat(np.array([7, 8, 10, 13], dtype=np.int32), 256)
    words = rng.integers(7, 154, (len(sizes), 13), dtype=np.int32)
    words[:, 0] = rng.integers(0, 7, len(sizes))
    return words, sizes


def agreement(profiles, weights):
    q = np.arange(profiles.shape[1])
    masses = np.zeros((7, len(q)))
    for z, w in zip(profiles, weights, strict=True):
        masses[z, q] += w
    return [float(masses[z, q].mean()) for z in profiles]


def fit(x, y, limit=512):
    """Return a ranked bank and receipt. Limit applies independently to each signed style."""
    words = pack(x, 6)
    y = np.asarray(y)
    if (y.shape != (len(x),) or y.dtype.kind not in 'iu' or y.min() < 0 or y.max() > 6
            or type(limit) is not int or not 1 <= limit <= 8192):
        raise ValueError('invalid replies or sample limit')
    y = y.astype(np.int32)
    ties = bool((y == 3).all())
    installed = tuple(range(21))
    basic = np.asarray([[0, *installed]], dtype=np.int32)
    initial = evaluate(basic, words)[0]
    strata = []
    pool = {}
    active_controls = []
    for reverse in ((False,) if ties else (False, True)):
        target = 6-y if reverse else y
        if np.array_equal(initial, target):
            active_controls.append(reverse)
            pool[(0, installed, reverse)] = 2*TOTAL
        for k in range(3):
            rows, info = conditional(k, words, target, limit)
            info['reverse'] = reverse
            strata.append(info)
            if rows:
                fraction = info['estimated']/len(rows)
                for row in rows:
                    key = k, tuple(row), reverse
                    pool[key] = pool.get(key, 0)+fraction
    exact = all(v['complete'] for v in strata)
    full = exact and all(not v['sampled'] for v in strata)
    canonical = sum(v['count']//(TIERS if v['style']=='immediate' else 1)
                    for v in strata) if exact else None
    total = 2*TOTAL*len(active_controls)+sum(v['estimated'] for v in strata)
    fallback = not pool
    if fallback:
        chose_reverse = bool(abs(initial-y).sum() > abs(6-initial-y).sum())
        pool[(0, installed, chose_reverse)] = 1
    keys = list(pool)
    models = np.asarray([[k, *a] for k, a, _ in keys], dtype=np.int32)
    replies = evaluate(models, words)
    errors = np.column_stack((abs(replies-y).sum(1), abs(6-replies-y).sum(1)))
    flags = (errors[:, 1] < errors[:, 0])
    if (flags.tolist() != [flag for _, _, flag in keys] or
            not fallback and errors.min(1).any()):
        raise RuntimeError('inconsistent accepted program')
    denominator = fsum(pool.values())
    weights = [v/denominator for v in pool.values()]
    if len(pool)>1:
        profiles = evaluate(models, goals())
        utilities = agreement(np.where(flags[:, None], 6-profiles, profiles), weights)
        trials = len(pool)*len(goals()[1])
    else:
        utilities, trials = [1.], 0
    order = sorted(range(len(pool)), key=lambda j: (-utilities[j], -weights[j], j))
    candidates = [[STYLES[keys[i][0]], list(keys[i][1])] for i in order]
    numerators = [(TIERS if not k else 1)+(2*TOTAL if not k and a == installed else 0)
                  for k, a, _ in keys]
    if full and not fallback and (sum(numerators) != total or canonical != len(pool)):
        raise RuntimeError('support size mismatch')
    return candidates, dict(flags=flags[order].tolist(), errors=errors[order].tolist(),
                            costs=errors.min(1)[order].tolist(), weights=[weights[i] for i in order],
                            masses=[numerators[i] if not fallback else 0 for i in order],
                            agreement=[utilities[i] for i in order], limit=limit,
                            complete=exact, canonical=canonical, total_mass=total if exact else None,
                            estimated_mass=total, fallback=fallback, controls=active_controls,
                            full_support=full and not fallback, sign_tie=ties,
                            posterior_complete=full and not (ties or fallback),
                            paid_checks=len(y)*(1+len(pool)), mock_rollouts=trials, strata=strata)
