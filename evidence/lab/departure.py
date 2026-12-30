"""Bounded max-plus calculations in the ordinary clocked D01 interpreter."""
import numpy as np
from bookflow.compile import Emitter
from lab.graph import Program, check
from lab.integer_batch import run

LIMIT = 8*(72+12*6)
POSITIVE = tuple(max(i, 0) for i in range(-LIMIT, LIMIT+1))
INSTALLED = ['serial', list(range(12)), []]


def pack(lots):
    rows = np.asarray(lots)
    check(rows.ndim == 3 and rows.shape[2] == 13 and 1 <= rows.shape[1] <= 8)
    check(rows.dtype.kind == 'i' and rows.min() >= 0 and rows[:, :, 0].max() <= 72
          and rows[:, :, 1:].max() <= 6)
    codes = rows[:, :, 1::2]+7*rows[:, :, 2::2]
    return np.concatenate((rows[:, :, :1], codes), axis=-1).reshape(len(rows), -1)


def build(spec):
    kind, order, stops = spec
    check(kind in ('serial', 'join', 'block') and sorted(order) == list(range(12)))
    check(all(type(j) is int for j in (*order, *stops)))
    check(len(stops) == (4 if kind == 'block' else 0)
          and len(set(stops)) == len(stops) and set(stops) <= set(range(11)))
    em = Emitter()
    phase, end = em.clock(7)
    token = em.node('input')
    gap, *pairs = [em.latch(em.eq(phase, em.literal(i)), token) for i in range(6)]
    # Partial steps compute unused outputs as well. The current token can be a gap.
    fields = [em.gather(a, tuple((v//scale) % 7 for v in range(73)))
              for a in [*pairs, token] for scale in (1, 7)]
    cells = em.bank([0]*13)
    old = list(map(em.read, cells))
    arrival = em.add(old[12], gap)
    new = [None]*12+[arrival]

    def later(a, b):
        index = em.add(a, em.node('affine', b, -1, LIMIT))
        return em.add(b, em.gather(index, POSITIVE))

    def path(t, start, stop):
        for i in range(start, stop):
            t = em.add(later(t, old[i]), fields[order[i]])
            if i in stops:
                t = later(t, old[i+1])
            new[i] = t
        return t

    if kind == 'join':
        branch = later(path(arrival, 0, 4), path(arrival, 4, 8))
        finish = path(branch, 8, 12)
    else:
        finish = path(arrival, 0, 12)
    for cell, prev, value in zip(cells, old, new, strict=True):
        em.write(cell, em.choose(end, value, prev))
    return em.finish(finish)


def evaluate(raw, lots):
    vm = Program.load(raw)
    check(vm.dump() == raw)
    return run(vm, pack(lots))[:, 6::7]


def refit(raw, x, y):
    guess = evaluate(raw, x)
    labels = np.asarray(y)
    check(labels.shape == guess.shape and labels.dtype.kind == 'i')
    errors = [int(np.abs(labels-s*guess).sum()) for s in (1, -1)]
    return (1 if errors[0] <= errors[1] else -1), errors
