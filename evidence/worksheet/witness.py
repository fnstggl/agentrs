"""Constructive assessment-side checks, independent of formula search."""
import json
from itertools import permutations
import sqlite3
import numpy as np
from lab.sheet import check, compile_tree, decode, execute, predict
from work.route import digest, canonical
from .host import systems, goals, blind, port, OPEN, render


def scalar(spec, sheets):
    law, tests, leaves, flip = spec
    result = []
    for book in sheets:
        values = []
        prior = [0]*8
        for row in book:
            ref = prior if law == 'history' else row
            i = 0
            while i < len(tests):
                a, b = tests[i]
                i = i*2 + (1 if row[a] < ref[b] else 2)
            v = row[leaves[i-len(tests)]]
            values.append(3-v if flip else v)
            prior = [p or q for p, q in zip(row, prior, strict=True)]
        result.append(tuple(values))
    return tuple(result)


def probes():
    # Two independent ternary digits can encode any of eight column numbers.
    books = list(OPEN)
    for place in (1, 3):
        row = tuple((i//place) % 3 for i in range(8))
        books.append((row, (3,)*8, row)+((0,)*8,)*5)
    # Isolate column zero, then force both outcomes of every possible root.
    columns = [(1, 1, 1)]+list(permutations((0, 1, 2)))
    rows = [(0,)+(1,)*7]+[(3, *coords) for coords in zip(*columns)]
    books.append(tuple(rows+[(0,)*8]*4))
    return tuple(books)


def proof(g):
    group = systems(g)
    sheets = probes()
    records = {}
    for name, spec in group.items():
        submit, tape = port(spec)
        for q in sheets:
            submit(q)
        x, y, flip = decode(tape)
        check(flip == spec[-1])
        vm = compile_tree(spec[:3])
        raw = vm.dump()
        for inputs in (sheets, blind(g, 'uniform'), blind(g, 'balanced'), goals(g)):
            truth = render(spec, inputs)
            expected = np.array(truth)
            check(scalar(spec, inputs) == truth)
            natural = 3-expected if flip else expected
            check(np.array_equal(natural, execute(raw, inputs)))
            check(np.array_equal(natural, predict(spec[:3], np.asarray(inputs))))
        if name == 'history':
            check(np.any(y[2:4, 0] != y[2:4, 2]))
            check(np.array_equal(x[2:4, 0], x[2:4, 2]))
            check(y[2, 0]+3*y[3, 0] == spec[2][7] and y[2, 2]+3*y[3, 2] == spec[2][0])
        if name == 'current':
            check(np.any(y[4] != x[4, :, 0]))
            check(np.array_equal(y[2:4, 0], y[2:4, 2]))
        records[name] = dict(nodes=len(vm.ops), registers=len(vm.initial), bytes=len(raw.encode()),
                             digest=digest(raw.encode()), observations=[v for w, v in tape])
    check(records['history']['observations'][:2] == records['current']['observations'][:2])
    return records


if __name__ == '__main__':
    print(canonical(dict(sqlite=sqlite3.sqlite_version, checks=[proof(g) for g in range(16)])).decode())
