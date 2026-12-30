from collections import Counter
from itertools import combinations_with_replacement, product
from math import prod
import base64
import unittest
import numpy as np

from execution import build, evaluate, soft_scores
from grade import validate_program, witness
from material import agree, count_paths, engine, independently, interval, key, scores


class TestReader(unittest.TestCase):
    def test_collapsing_aliases(self):
        labels = {}
        for u, v in combinations_with_replacement(range(12), 2):
            m = interval(u) | interval(v)
            labels.setdefault(m, []).append((u, v))
        self.assertEqual(len(labels), 72)
        self.assertEqual(sum(len(p) == 2 for p in labels.values()), 6)
        # Choose the representation farthest from either edge for each label.
        representative = {m: min(pairs, key=lambda z: z[1]-z[0]) for m, pairs in labels.items()}
        def ok(a, b):
            return all(abs(x-y) <= 1 for x, y in zip(a, b))
        for l, r in product(labels, repeat=2):
            allowed = any(ok(a, b) for a in labels[l] for b in labels[r])
            self.assertEqual(allowed, ok(representative[l], representative[r]))

    def test_forced_edge_and_limits(self):
        # Eight hits require site zero covered. The remaining four negative
        # samples then exclude every center except zero.
        queries = []
        for i in range(16):
            w = [12*i, 192]*8 + [v for k in (2, 5, 8, 11) for v in (12*i+k, 192)]+[192]*8
            queries.append([w, 8])
        mask = (3,)*16
        self.assertEqual(count_paths(mask), (4**15, [[0]*16, [0]*16]))
        with engine() as solver:
            for mode in (0, 1):
                materials, _ = independently(solver, queries, mode)
                self.assertEqual(materials, {mask})
            more = queries+[[[0]*32, 32]]
            self.assertEqual(independently(solver, more, 1)[0], set())
            self.assertEqual(independently(solver, more, 0)[0], {mask})
            self.assertIsNone(independently(solver, more, 0, budget=1)[0])

    def test_count_agreement(self):
        multiplicities = [50, 28, 39, 75]
        def response(sequence, bit, lag):
            hits = [bool(v & bit) for v in sequence]
            return sum(h and (not lag or not i or not hits[i-1]) for i, h in enumerate(hits))
        for i, j in product(range(2), repeat=2):
            expected = sum(prod(multiplicities[x] for x in seq) for seq in product(range(4), repeat=5)
                           if response(seq, 1, i) == response(seq, 2, j))
            self.assertEqual(agree(103, 114, 75, i, j, 5), expected)

    def test_physical_and_soft_vm(self):
        a, b = [0]*16, [11]*16
        dose = [a, b, 0]
        recovery = [a, b, 1]
        q = [[0, 1, 191, 192]*8, [2, 191, 191, 2]*8]
        for rule, expected in ((dose, [24, 16]), (recovery, [8, 8])):
            self.assertEqual(scores(rule, q).tolist(), expected)
            self.assertEqual(evaluate(build(rule), q)[0].tolist(), expected)
        self.assertEqual(key(dose), key([b, a, 0]))
        self.assertIsNone(witness(dose, [b, a, 0]))
        self.assertIsNotNone(witness(dose, recovery))
        t = np.zeros((193, 193), np.uint8)
        t[192, 0], t[0, 1], t[1, 191] = 120, 60, 120
        f = dict(scale=240, field=base64.b64encode(t.tobytes()).decode())
        self.assertEqual(soft_scores(f, q).tolist(), [10, 0])
        self.assertEqual(evaluate(build(f), q)[0].tolist(), [10, 0])
        with self.assertRaises(ValueError):
            build([a, b[:-1]+[0], 0])

    def test_missing_appearance(self):
        bill = Counter()
        got = validate_program(None, 'missing', None, 1, None, None, {}, bill)
        self.assertTrue(got['missing'])
        self.assertEqual(got['iid'], [0, 24576])
        self.assertEqual(got['smooth'], [0, 24576])
        self.assertEqual(bill['missing_appearances'], 1)


if __name__ == '__main__':
    unittest.main()
