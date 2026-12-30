"""Positive fixtures and deliberate failures for the offline deployment reader."""
from copy import deepcopy
from collections import Counter
from random import Random
import unittest
import numpy as np

from deployment import (DENOMS, OLD, assemble, canonical, digest, disagreement, execute, key,
                        predict, validate, words)
from completion import estimate
from grade import assess, paired_bounds, score


def example():
    direct = deepcopy(OLD*3)+[[[1, 0, 0], [2, 3, 0], [4, 5, 0], [6, 7, 0]]]
    delayed = deepcopy(direct)
    delayed[-1][0][2] = delayed[-1][1][2] = 1
    return direct, delayed


def scalar(rule, waves):
    state = {}
    for wave in waves:
        x = wave[:]
        for s, stage in enumerate(rule):
            z = [None]*8
            for i, j, d in stage:
                gt = x[i] > x[j]
                move = state.get((s, i), False) if d else gt
                z[i], z[j] = (x[j], x[i]) if move else (x[i], x[j])
                state[s, i] = gt
            x = z
    return x


class TestReader(unittest.TestCase):
    def test_tied_only(self):
        a, b = example()
        self.assertEqual(disagreement(key(a), key(b)),
                         [[0, DENOMS[0]], [7*DENOMS[1]//64, DENOMS[1]]])
        pair = [[0]*8, list(range(8))]
        self.assertNotEqual(scalar(a, pair), scalar(b, pair))

    def test_direct_vm_and_malformed_program(self):
        rng = Random(309351)
        waves = [[[rng.randrange(8) for _ in range(8)] for _ in range(4)] for _ in range(32)]
        a, b = example()
        for rule in (OLD, a, b):
            expected = [scalar(rule, q) for q in waves]
            raw = canonical(assemble(rule))
            inputs = [words(q) for q in waves]
            self.assertEqual(execute(raw, inputs).tolist(), expected)
            self.assertEqual(predict(rule, waves).tolist(), expected)
        a[0][0][0] = 1
        with self.assertRaises(ValueError):
            assemble(a)

    def test_functional_program(self):
        v = [0]*8
        q = list(range(8))
        f, info = estimate([[v, v, v], [v, q, q]])
        self.assertTrue(info['original'])
        inp = [[v, q[::-1]], [q, q]]
        result = execute(canonical(assemble(f)), list(map(words, inp)))
        self.assertTrue(np.array_equal(result, predict(OLD, inp)))
        f['table'][1] = 0
        with self.assertRaises(ValueError):
            validate(f)

    def test_malformed_grades(self):
        direct, memory = example()
        x = list(range(8))
        q = [[x]*4]*1024
        words4 = [words(v) for v in q]
        y = predict(direct, q)
        code = assemble(memory)
        p, t = disagreement(key(memory), key(direct))
        band = score(y[:512], y[:512])
        record = dict(hash=digest(code), pred=digest(y.tobytes()), head=0, bytes=len(canonical(code)),
                      nodes=len(code['nodes']), cells=len(code['initial']), iid=band, ties=band,
                      exact=dict(iid=p, ties=t, witness=[[0]*8, x]))
        def trial(expected):
            assess(memory, expected, 'candidate', 0, y, direct, {}, q, words4, Counter())
        trial(record)
        for altered in (dict(pred='wrong'), dict(hash='wrong'), dict(head=1),
                        dict(exact=dict(record['exact'], witness=[x, x])),
                        dict(exact=dict(record['exact'], ties=[0, DENOMS[1]]))):
            with self.assertRaises(ValueError):
                trial(dict(record, **altered))

    def test_no_credit_and_pairing(self):
        a = dict(missing=True, head=0, hash=None, pred=None, iid=[0, 0, 28672], ties=[0, 0, 28672])
        assess(None, a, 'none', 0, None, None, {}, [], [], Counter())
        with self.assertRaises(ValueError):
            assess(None, dict(a, iid=[1, 0, 0]), 'none', 0, None, None, {}, [], [], Counter())
        interval, bootstrap = paired_bounds([0]*8, 232)
        self.assertIsNone(bootstrap)
        self.assertTrue(interval[1] < 0 < interval[2])
        self.assertEqual(paired_bounds([-512, 512]*4, 232)[1], [-75.0, 75.0])


if __name__ == '__main__':
    unittest.main()
