"""Simulated independent machine reports, coding fixtures and bounded inspection port."""
from random import Random
from lab.graph import check

KINDS = ('keep', 'invert', 'direct', 'range', 'peak')
ID = tuple(range(9))


def systems(g):
    r = Random(2606140+g)
    p = tuple(r.sample(range(9), 9))
    q = tuple(r.sample(range(9), 9))
    code = r.randrange(2)
    return dict(keep=('direct', ID, (), 0), invert=('direct', ID, (), 1),
                direct=('direct', p, (), code), range=('range', p, q, code), peak=('peak', p, q, code))


def records(spec, seed, number):
    law, p, q, code = spec
    rng = Random(seed)
    def event():
        return tuple(tuple(rng.randrange(4) for _ in range(9)) for _ in range(3))
    def instrument(j, raw):
        h, x, y = raw
        a = x[p[j]]
        if law == 'direct':
            return a
        if law == 'peak':
            return max(a, h[q[j]])
        check(law == 'range')
        return abs(a-y[q[j]])
    pairs, targets = [], []
    for _ in range(number):
        matched = rng.randrange(2)
        first = event()
        second = event()
        b = []
        for j in range(9):
            keep = rng.randrange(5) < 3
            replacement = event()
            raw = (first if matched else second) if keep else replacement
            b.append(instrument(j, raw))
        pairs.append((*first, tuple(b)))
        targets.append(matched ^ code)
    return pairs, targets


def port(spec, group):
    records0, targets = records(spec, 2706140+group, 46)
    code = spec[-1]
    inputs = tuple(((v,)*9,)*4 for v in (0, 3))+tuple(records0)
    labels = [1-code, code]+targets
    tape = []
    used = set()
    def inspect(i):
        check(type(i) is int and 0 <= i < len(labels) and i not in used and
              len(tape) < 32 and (len(tape) >= 2 or len(tape) == i))
        used.add(i)
        tape.append((i, labels[i]))
        return labels[i]
    return inputs, inspect, tape


def goals(spec, group):
    return records(spec, 2806140+group, 512)
