"""Independent score table for all 17 polarity scripts on two invented prefixes."""
import ctypes as C
import json
import os
import random
from pathlib import Path

import numpy as np

MASK = (0xfff, 0xaaa, 0xccc, 0xe38, 0xf0f, 0xfc0, 0xe7c, 0xb2e, 0x934,
        0xfbf, 0xaab, 0x880, 0xc63, 0xfce, 0xef8, 0xd9c, 0x93c)
LEVELS = np.array([-2, -1, 1, 2]*2 + [5, -5])
Y = (((np.arange(4096)[:, None] >> np.arange(12)) % 2) * 2 - 1).astype(int)


def probability(directions, answers):
    # Simultaneous values per answer path. Store the directions of surviving jobs.
    n = len(answers)
    out = np.ones((10, n))
    for mode in (0, 1):
        memory = np.zeros((n, 3), dtype=int)
        for j, direction in enumerate(directions):
            given = answers[:, j]
            level = memory[:, 0] + memory.sum(axis=1)
            for i in range(4*mode, 4*mode+4):
                out[i] *= (10 + given*direction*level*LEVELS[i])/20
            if not mode:
                out[8] *= .5 + direction*given/4
                out[9] *= .5 - direction*given/4
            take = given == 1
            memory[take, 1:] = memory[take, :2]
            memory[take, 0] = direction
            if mode:
                memory[~take, :2] = memory[~take, 1:]
                memory[~take, 2] = 0
    return out


def prefix_masses(x, y):
    structural = np.tile(np.array([.25]*4), (2, 14, 1))
    structural[:, 1] = [.5, 0, 0, .5]
    fixed = np.full((14, 2), 1/26)
    fixed[0] = 1
    for w, row in zip(x, y):
        site = w[0]//2
        direction = np.array(w) % 2 * 2 - 1
        p = 4096 * probability(direction, np.array([row]))[:, 0]
        if site:
            structural[:, site] *= p[:8].reshape(2, 4)
        for candidate in range(14):
            fixed[candidate] *= p[8:] if not candidate or candidate != site else p[8:][::-1]
    normalizers = structural.sum(axis=-1)
    weights = normalizers.prod(axis=1)
    joint = structural * (weights[:, None]/normalizers)[:, :, None]
    response = np.empty((13, 10))
    for k in range(1, 14):
        response[k-1, :8] = joint[:, k, :].ravel()
        response[k-1, 8:] = fixed.sum(axis=0)-fixed[k]+fixed[k, ::-1]
    return response/response.sum(axis=1)[:, None]


def evaluate(mass, pmf):
    logs = np.log2(pmf)
    mixing = mass @ pmf
    entropy = -np.sum(mixing * np.log2(mixing), axis=1)
    conditional = -(mass @ np.sum(pmf * logs, axis=1))
    mi = entropy-conditional
    labels = np.unique(LEVELS)
    cost = abs(LEVELS[:, None]-labels)
    joint = mass[:, :, None] * pmf[None]
    prior = np.min(mass @ cost, axis=1)
    errors = joint.transpose(0, 2, 1) @ cost
    median = prior-errors.min(axis=2).sum(axis=1)
    old = np.minimum(mass[:, :4].sum(axis=1), mass[:, 4:8].sum(axis=1))
    new = np.minimum(joint[:, :4].sum(axis=1), joint[:, 4:8].sum(axis=1)).sum(axis=1)
    law = old-new
    return np.column_stack((mi, median, law, mi+.35*median+2*law)), conditional


def scores(lib, x, y):
    i, u, d, ptr = C.c_int, C.c_uint64, C.c_double, C.POINTER
    f = C.CDLL(lib).backlog
    f.argtypes = [i, ptr(i), ptr(i), i, ptr(u), ptr(i), ptr(d), ptr(d)]
    f.restype = i
    def flat(data):
        return (i*(12*len(data)))(*(a for row in data for a in row))
    logs, out, stats, trace = (u*32)(), (i*50)(), (d*16)(), (d*(17*13*4))()
    f(len(x), flat(x), flat(y), 1, logs, out, stats, trace)
    return np.array(trace).reshape(17, 13, 4), out[12], np.array(stats[6:16])


def check(n):
    g = random.Random(612372+n)
    x = [[1]*12, [0]*12] + [[2*k+g.randrange(2) for _ in range(12)]
                            for k in [*range(1, 14), 2]]
    y = [g.choices([-1, 1], k=12) for _ in x]
    x, y = x[:n], y[:n]
    m = prefix_masses(x, y)
    accumulated = np.zeros(13)
    expected, stale = [], []
    for mask in MASK:
        prob = probability([1 if mask & (1 << i) else -1 for i in reversed(range(12))], Y)
        np.testing.assert_allclose(prob.sum(axis=1), 1., atol=1.e-12)
        table, h = evaluate(m, prob)
        expected.append(table)
        old = table.copy()
        old[:, [0, 3]] -= accumulated[:, None]
        stale.append(old)
        accumulated += h
    values = {}
    for arm, target, env, name in [('original', stale, 'BACKLOG_RIVAL_LIB', 'rival.so'),
                                   ('reset', expected, 'BACKLOG_RESET_LIB', 'reset.so')]:
        lib = os.environ.get(env, str(Path('work/.cache/backlog') / name))
        observed, index, weights = scores(lib, x, y)
        np.testing.assert_allclose(observed, target, atol=1.e-9, rtol=1.e-10)
        np.testing.assert_allclose(weights, m[index % 13], atol=1.e-10)
        assert observed.reshape(-1, 4)[index, 3] >= observed[:, :, 3].max() - 1.e-11
        values[arm] = dict(script=index//13, key=1+index%13,
                           expectation_error=float(np.max(abs(observed-target))),
                           max_information_error=float(np.max(abs(observed[:, :, 0]-np.array(expected)[:, :, 0]))))
    return dict(prefix=n, actions=221, **values)


if __name__ == '__main__':
    print(json.dumps([check(2), check(16)], sort_keys=True, separators=(',', ':')))
