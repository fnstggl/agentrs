"""Translate nested numeric comparisons and carried references into D01."""
import numpy as np
from bookflow.compile import Emitter
from lab.integer_batch import run
from lab.graph import check, Program


def compile_tree(spec):
    mode, pairs, leaves = spec
    check(mode in ('simple', 'current', 'history') and
          len(pairs) == (0 if mode == 'simple' else 7) and len(leaves) == len(pairs)+1)
    check(all(len(p) == 2 for p in pairs))
    check(all(type(i) is int and 0 <= i < 8 for i in [*leaves, *(v for p in pairs for v in p)]))
    e = Emitter()
    phase, end = e.clock(8)
    x = e.node('input')
    row = [e.latch(e.eq(phase, e.literal(i)), x) for i in range(7)]+[x]
    prior = row.copy()
    if mode == 'history':
        for col in sorted(set(b for a, b in pairs)):
            cell = e.cell()
            old = e.read(cell)
            fresh = e.choose(e.eq(row[col], e.literal(0)), old, row[col])
            e.write(cell, e.choose(end, fresh, old))
            prior[col] = old
    def build(i):
        if i >= len(pairs):
            return row[leaves[i-len(pairs)]]
        a, b = pairs[i]
        delta = e.add(row[a], e.node('affine', prior[b], -1, 3))
        below = e.eq(e.gather(delta, (1, 1, 1, 0, 0, 0, 0)), e.literal(1))
        return e.choose(below, build(i*2+1), build(i*2+2))
    return e.finish(build(0))


def execute(raw, sheets):
    vm = Program.load(raw)
    check(vm.dump() == raw)
    x = np.asarray(sheets)
    check(x.ndim == 3 and x.shape[2] == 8 and x.dtype.kind == 'i' and x.min() >= 0 and x.max() < 4)
    return run(vm, x.reshape(len(x), -1))[:, 7::8]


def decode(rows):
    x, y = map(np.asarray, zip(*rows))
    check(x.shape == (len(rows), 8, 8) and y.shape == (len(rows), 8))
    check(np.all(x[0] == 0) and np.all(x[1] == 3))
    check(y[0, 0] in (0, 3) and np.all(y[0] == y[0, 0]) and np.all(y[1] == 3-y[0, 0]))
    return x, (3-y if y[0, 0] else y), int(y[0, 0] == 3)


def last(x):
    t = np.arange(1, x.shape[1]+1)[None, :, None]
    loc = np.maximum.accumulate(t*(x != 0), axis=1)
    pad = np.zeros_like(x[:, :1])
    values = np.concatenate((pad, x), axis=1)
    return np.take_along_axis(values, np.concatenate((pad, loc[:, :-1]), axis=1), axis=1)


def predict(spec, x, past=None):
    law, pairs, leaves = spec
    z = last(x) if past is None and law == 'history' else past
    right = z if law == 'history' else x
    values = [None]*len(pairs)+[x[:, :, j] for j in leaves]
    for i in reversed(range(len(pairs))):
        a, b = pairs[i]
        values[i] = np.where(x[:, :, a] < right[:, :, b], values[2*i+1], values[2*i+2])
    return values[0]
