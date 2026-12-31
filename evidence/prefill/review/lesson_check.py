"""Independent reconstruction of the smaller-form probes and local evidence."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import log, comb
from pathlib import Path
from random import Random
import sys

import numpy as np

LINE = (6, 0, 0, 6, 0, 0, 0)
FILES = ('prefill/practice.md', 'prefill/small.py', 'prefill/lessons.py', 'prefill/host.py',
         'prefill/inquiry.py', 'lab/prefill.py', 'lab/bindings.py', 'lab/infix.py',
         'infix/host.py', 'rollup/practice.py', 'work/route.py')


def check(ok, why):
    if not ok:
        raise ValueError(why)


def serial(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(x):
    return sha256(x if type(x) is bytes else serial(x)).hexdigest()


def function(k, a, b):
    return (min(a, b), max(a, b), min(6, a+b), max(0, a-b), abs(a-b),
            (a+b)//2, 6-abs(a-b))[k % 7]


def readout(reader, z):
    return function(reader, LINE[reader % 7], z)


def device(i, n):
    rng = Random(i+16796350)
    while True:
        writers = [rng.randrange(n) for _ in range(3*n)]
        if len(set(writers)) == n:
            break
    readers = rng.sample(list(range(n))*3, 3*n)
    total, flip = bool(rng.randrange(2)), bool(rng.randrange(2))

    def answer(word):
        slots = [0]*n
        for token in word:
            if token < 7:
                score = token
            elif token < 154:
                k, v = divmod(token-7, 7)
                check(0 <= k < 3*n, 'writer range')
                pos = writers[k]
                slots[pos] = min(6, slots[pos]+v) if total else v
                score = function(k, score, v)
            else:
                k = token-154
                check(0 <= k < 3*n, 'reader range')
                score = function(k, score, slots[readers[k]])
        return 6-score if flip else score
    return answer


def schedule(i, n):
    rng = Random(i+16896350)
    keys = range(3*n)
    base = rng.sample(keys, 2)
    early = [[1], [1, 12]]
    for t in range(14):
        b = rng.randrange(3*n)
        if i % 3 == 2:
            ids = [base[rng.randrange(2)], rng.randrange(3*n)]
        elif i % 3 == 1:
            count = 1 if rng.randrange(4) == 0 else 2
            ids = [int(rng.random()*len(keys)) for _ in range(count)]
        else:
            ids = base
        amounts = (2, 4) if t % 3 == 0 else [rng.randrange(2-t % 3, 7) for _ in range(2)]
        entries = [7*k+7+v for k, v in zip(ids, amounts)]
        early.append([0, *entries, LINE[b % 7], b+154])
    w, r = rng.sample(keys, 4), rng.sample(keys, 4)
    grid = [[0, 7*u+9, LINE[b % 7], b+154] for u, b in product(w, r)]
    return early, w, r, grid


def accounting(words):
    bill = Counter()
    for q in words:
        writes = sum(7 <= t < 154 for t in q)
        defaults = sum(t >= 154 for t in q)
        lines = sum(t < 7 for t in q)
        bill.update(resets=1, replies=1, buttons=writes+defaults, ratings=lines+writes,
                    defaults=defaults, tokens=len(q), breaks=lines-1)
    return dict(bill)


def fields(x, y, n):
    # Enumerate assignments of distinct writers, with integer relative masses.
    info = np.zeros((2, 3*n, 3*n, 7), dtype=np.float64)
    for word, z in zip(x[2:], y[2:], strict=True):
        reader = word[-1]-154
        pairs = [divmod(t-7, 7) for t in word[1:-2]]
        writers = sorted({u for u, _ in pairs})
        target = 6-z if y[0] == 5 else z
        denom = n**len(writers)
        yes = [[0]*len(writers) for _ in range(2)]
        mass = [0, 0]
        for pattern in product((False, True), repeat=len(writers)):
            active = {w for w, use in zip(writers, pattern) if use}
            values = [v for w, v in pairs if w in active]
            weight = (n-1)**(len(writers)-len(active))
            for law, result in enumerate((values[-1] if values else 0, min(6, sum(values)))):
                if readout(reader, result) == target:
                    mass[law] += weight
                    for j, bit in enumerate(pattern):
                        if bit:
                            yes[law][j] += weight
        for law, total in enumerate(mass):
            for j, u in enumerate(writers):
                a, b = yes[law][j], total-yes[law][j]
                positive = n*a/denom
                negative = n*b/(denom*(n-1))
                evidence = log((positive+1e-10)/(negative+1e-10))
                info[law, u, reader] += (min(6., max(-6., evidence)), 1,
                                         int(a > 0 == b), int(b > 0 == a), int(not total),
                                         max(-12., log(total/denom+1e-10)), a/total if total else 0.)
    return info


def labels(row):
    flag = row['y'][0] == 5
    values = []
    for b, y in zip(row['r']*4, row['future'], strict=True):
        absent, present = readout(b, 0), readout(b, 2)
        value = 6-y if flag else y
        check(absent != present and value in (absent, present), 'future response code')
        values.append(int(value == present))
    return np.asarray(values).reshape(4, 4)


def check_row(i, row):
    n = 3+(i//20) % 3
    answer = device(i, n)
    x, w, r, q = schedule(i, n)
    y = list(map(answer, x))
    check(y[0] == y[1] in (1, 5), 'commissioning')
    detail = fields(x, y, n)
    logits = detail[..., 0][:, w, :][:, :, r]
    chance = (1/(1+(n-1)*np.exp(-logits))).mean(axis=0)
    error = float(np.max(np.abs(np.asarray(row['forecast'])-chance)))
    check(error < 1e-13, 'forecast')
    prefix = dict(i=i, slots=n, x=x, y=y, w=w, r=r, q=q, forecast=row['forecast'],
                  bill=accounting(x+q))
    check(sha(prefix) == row['before'], 'prefix')
    prefix.update(before=sha(prefix), future=list(map(answer, q)))
    check(serial(prefix) == serial(row), 'schedule, charge or reply')
    return error, labels(row), detail


def verify(root):
    src = json.loads((root/'key').read_bytes())
    check(src == {f: sha(Path(f).read_bytes()) for f in FILES}, 'source key')
    idx = json.loads((root/'index').read_bytes())
    check(len(idx) == 500, 'index')
    amounts, count, sizes = Counter(), Counter(), Counter()
    anchors = {i: Counter() for i in (3, 4, 5)}
    largest = 0.
    for j in range(500):
        group, _ = json.loads((root/f'{j}.json').read_bytes())
        check(len(group) == 20 and sha(group) == idx[j], 'batch digest')
        for k, row in enumerate(group):
            error, grid, detail = check_row(20*j+k, row)
            sizes[row['slots']] += 1
            amounts.update(row['bill'])
            largest = max(largest, error)
            w, r = grid.sum(1), grid.sum(0)
            anchors[row['slots']].update(
                denominator=3*int(grid.sum()),
                same_readers=int((w*(w-1)).sum()), same_writers=int((r*(r-1)).sum()))
            observed = detail[0, row['w'], :, 1][:, row['r']] > 0
            early = row['x'][2:]
            count.update(forms=1, reversed=int(row['y'][0] == 5), probes=grid.size,
                         links=int(grid.sum()), empty_grids=int(not grid.any()),
                         unmeasured=int((~observed).sum()), new_positives=int(grid[~observed].sum()),
                         repeated=sum(len(z) == 5 and z[1]//7 == z[2]//7 for z in early),
                         explicit_zero=sum(t % 7 == 0 for z in early for t in z[1:-2]),
                         doubles=sum(len(z) == 5 for z in early))
    rates = {}
    for n, rates_n in anchors.items():
        def onto(m):
            return sum((-1)**j*comb(n, j)*(n-j)**m for j in range(n+1))
        rates[n] = dict(**rates_n, reader_rate=rates_n['same_readers']/rates_n['denominator'],
                        writer_rate=rates_n['same_writers']/rates_n['denominator'],
                        reader_prior=2/(3*n-1), writer_prior=onto(3*n-1)/onto(3*n))
    return dict(charges=amounts, counts=count, sizes=sizes, max_error=largest, rates=rates,
                source=sha(src), index=sha(idx))


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1])), sort_keys=True, separators=(',', ':')))
