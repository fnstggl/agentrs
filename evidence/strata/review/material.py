"""Reference proofs for the reported feasible material classes and recommendations."""
from collections import Counter
from contextlib import contextmanager
import ctypes
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def require(v, why):
    if not v:
        raise ValueError(why)


def payload(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(value):
    return sha256(value if isinstance(value, bytes) else payload(value)).hexdigest()


def interval(center):
    return sum(1 << i for i in range(max(0, center-1), min(12, center+2)))


def key(spec):
    require(type(spec) is list and len(spec) == 3, 'graph')
    a, b, mode = spec
    for path in (a, b):
        require(len(path) == 16 and all(type(z) is int and 0 <= z < 12 for z in path)
                and all(abs(v-u) <= 1 for v, u in zip(path, path[1:])), 'invalid path')
    require(type(mode) is int and mode in (0, 1), 'mode')
    return mode, tuple(interval(i) | interval(j) for i, j in zip(a, b))


def scores(spec, words):
    lag, cover = key(spec)
    bit = np.array([int(bool(m & (1 << j))) for m in cover for j in range(12)]+[0], np.int32)
    rows = bit[np.asarray(words)]
    if lag:
        rows[:, 1:] *= 1-rows[:, :-1]
    return rows.sum(1)


def advance(v, step):
    return max(0, min(11, v+step))


@lru_cache(maxsize=None)
def count_paths(masks):
    """Propagate every signed proposal, including both ways of staying at an edge."""
    prior = {}
    for a, b in product(range(12), repeat=2):
        if interval(a) | interval(b) == masks[0]:
            prior[a, b] = (1, ((a,), (b,)))
    for next_mask in masks[1:]:
        updated = {}
        for (a, b), (mass, (left, right)) in prior.items():
            for u, v in product((-1, 0, 1), repeat=2):
                i, j = advance(a, u), advance(b, v)
                if interval(i) | interval(j) != next_mask:
                    continue
                proposal = left+(i,), right+(j,)
                old, graph = updated.get((i, j), (0, proposal))
                updated[i, j] = old+mass, min(graph, proposal)
        prior = updated
    require(prior, 'nonphysical material')
    total = sum(m for m, g in prior.values())
    a, b = min(g for m, g in prior.values())
    return total, [list(a), list(b)]


@lru_cache(maxsize=None)
def agree(a, b, joint, ma, mb, length=48):
    """Integer coefficient of zero count difference by multinomial or state recursion."""
    same = 192-a-b+2*joint
    if not (ma or mb):
        return sum(comb(length, 2*k)*comb(2*k, k)*((a-joint)*(b-joint))**k*same**(length-2*k)
                   for k in range(length//2+1))
    weights = (same-joint, a-joint, b-joint, joint)
    active = np.zeros((4, 2*length+1), dtype=object)
    active[0, length] = 1
    for step in range(length):
        nxt = np.zeros_like(active)
        for src, dst in product(range(4), repeat=2):
            if not weights[dst]:
                continue
            left = int(bool(dst & 1) and not (ma and src & 1))
            right = int(bool(dst & 2) and not (mb and src & 2))
            d = left-right
            lo, hi = length-step, length+step+1
            nxt[dst, lo+d:hi+d] += active[src, lo:hi]*weights[dst]
        active = nxt
    require(active.sum() == 192**length, 'word count')
    return sum(active[:, length])


def recommend(keys, weights):
    if not keys:
        return None, None
    values = [192**48*w for w in weights]
    bits = [int.from_bytes(b''.join(q.to_bytes(2, 'little') for q in masks), 'little')
            for mode, masks in keys]
    for i, j in combinations(range(len(keys)), 2):
        count = agree(bits[i].bit_count(), bits[j].bit_count(), (bits[i] & bits[j]).bit_count(),
                      keys[i][0], keys[j][0])
        values[i] += count*weights[j]
        values[j] += count*weights[i]
    best = max(range(len(keys)), key=lambda i: (values[i], weights[i]))
    return best, values[best]/(192**48*sum(weights))


@contextmanager
def engine():
    with TemporaryDirectory(prefix='strip-check-') as d:
        src = Path(__file__).with_name('crosscheck.cpp')
        target = Path(d)/'audit.so'
        subprocess.run(['g++', '-O3', '-std=c++17', '-march=native', '-fPIC', '-shared',
                        str(src), '-o', str(target)], check=True)
        solve = ctypes.CDLL(str(target)).crosscheck
        solve.argtypes = [np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS'), ctypes.c_int,
                          ctypes.c_int, ctypes.c_int, np.ctypeslib.ndpointer(np.uint32, flags='C_CONTIGUOUS'),
                          ctypes.POINTER(ctypes.c_int)]
        solve.restype = ctypes.c_int
        yield solve


def independently(solver, rows, mode, budget=100_000_000):
    x = np.array([[*q, y] for q, y in rows], np.uint8)
    out = np.empty((49, 16), np.uint32)
    used = ctypes.c_int()
    result = solver(x, len(x), mode, budget, out, ctypes.byref(used))
    require(result != -1, 'native constraints')
    if result < 0:
        return None, used.value
    found = {tuple(m) for m in out[:result].tolist()}
    require(len(found) == result, 'duplicate path')
    return found, used.value


def check_log(log, expected_count, limits):
    calls = log['native']
    require(len(calls) in (1, 2), 'native calls')
    for k, summary in enumerate(calls):
        require(summary['reverse'] == bool(k), 'direction')
        require(summary['stop'] in ('', 'support', 'trials'), 'search limit')
        require(0 <= summary['accepted'] <= summary['trials'] <= limits['reverse' if k else 'trials'],
                'search counter')
        if summary['stop'] == 'support':
            require(summary['count'] == limits['cap'], 'support limit')
        if summary['stop'] == 'trials':
            require(summary['trials'] == limits['reverse' if k else 'trials'], 'trial limit')
    if len(calls) == 2:
        require(calls[0]['stop'] and calls[0]['count'] == 0, 'reverse fallback')
    status = log['sat']['status']
    if status != 'unused':
        require(calls[-1]['stop'] and calls[-1]['count'] == 0, 'Boolean fallback')
    done = (not calls[-1]['stop']) or status == 'unsat'
    require(log['complete'] == done and expected_count == log['count']
            == calls[-1]['count']+int(status == 'sat'), 'per-mode status')


def support(solver, cache, normalized, ref, case, totals):
    info = case['stats']
    bank = info['witnesses']
    require(sha(bank) == info['digest'] and info['count'] == len(bank) == len(info['weights']),
            'bank digest')
    keys = [key(w) for w in bank]
    require(keys == sorted(set(keys)), 'sorted unique bank')
    truth = key(ref)
    q, y = zip(*normalized)
    for g, (mode, masks), expected in zip(bank, keys, info['weights'], strict=True):
        mass, representative = count_paths(masks)
        require(mass == expected and g == [*representative, mode], 'material prior or witness')
        require(np.array_equal(scores(g, q), y), 'inconsistent witness')
        totals['witnesses'] += 1
    expect = [sum(m == k for m, masks in keys) for k in range(2)]
    require(expect == info['by_mode'] and len(info['modes']) == 2, 'mode counts')
    for k, log in enumerate(info['modes']):
        require(log['mode'] == k, 'mode index')
        check_log(log, expect[k], info['parameters'])
        if log['complete']:
            totals['complete_branches'] += 1
            if truth[0] == k:
                require(truth in keys, 'complete branch lost truth')
            identity = sha(normalized), k
            if identity not in cache:
                found, work = independently(solver, normalized, k)
                totals['crosscheck_visits'] += work
                cache[identity] = found
            found = cache[identity]
            require(found is not None and found == {m for mode, m in keys if k == mode},
                    'independent enumeration differed or stopped')
        else:
            totals['limited_branches'] += 1
    complete = all(e['complete'] for e in info['modes'])
    require(info['complete'] == complete, 'global completion flag')
    totals['complete_fits'] += int(complete)
    totals['limited_fits'] += int(not complete)
    totals['no_witness'] += int(not keys)
    totals['truth_in_bank'] += int(truth in keys)
    totals['truth_elected'] += int(case['spec'] is not None and key(case['spec']) == truth)
    best, agreement = recommend(keys, info['weights'])
    require(best == info['selected'] and agreement == info['agreement'], 'ranking or reported agreement')
    require(case['spec'] == (None if best is None else bank[best]), 'chosen program')
    totals['rank_pairs'] += comb(len(keys), 2)
