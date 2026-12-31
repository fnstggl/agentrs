"""Tiny exhaustive checks for the independent distance traversal."""
from copy import deepcopy
from itertools import product
import unittest
import numpy as np

if __package__:
    from . import distance_check as dc
else:
    import distance_check as dc


def scalar(bank, args, wire):
    data = []
    for t, row in enumerate(bank.T):
        if t % 8 == 0:
            left = right = 0
        g, p, h, q = [int(row[j]) for j in args]
        old = {-1: 0, 0: left, 1: right}
        if g > old[wire[0]]:
            left = 0
        left += p
        old[2] = left
        if h > old[wire[1]]:
            right = 0
        right += q
        data.append(left-right)
    return np.array(data).reshape(-1, 8)


def brute(bank, y, parent):
    answers, costs = [], []
    for wire in dc.WIRES:
        best = None
        for args in product(range(len(bank)), repeat=4):
            z = scalar(bank, args, wire)
            sign = 1 if np.array_equal(z, y) else -1
            if not np.array_equal(sign*z, y):
                continue
            edits = sum(x != p for x, p in zip(args, parent[:4]))
            if best is None or edits < best['cost']:
                best = dict(edit=[*args, *wire], sign=sign, cost=edits)
        answers.append(best)
        costs.append(None if best is None else best['cost'])
    return costs, answers


class TestDistance(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(100829)
        for wire in ((-1, 2), (1, 0), (0, 1)):
            bank = rng.integers(-9, 10, (4, 16), dtype=np.int16)
            bank[:, 0] = 0
            y = -scalar(bank, [1, 0, 3, 2], wire)
            parent = [2, 3, 0, 1, *wire]
            expected, answers = brute(bank, y, parent)
            output = dc.solve(bank, y, parent)[0]
            self.assertEqual(output, expected)
            dc.validate(answers, output, bank, y, list(range(len(bank))), parent)

    def test_thresholds_and_resets(self):
        bank = np.array([[-9]*8+[9]*8, [9]*8+[-9]*8, [0]*16], dtype=np.int16)
        parent = [0, 1, 0, 0, -1, 2]
        y = scalar(bank, parent[:4], (-1, 2))
        self.assertEqual(int(y[0, -1]), 144)
        expected, _ = brute(bank, y, parent)
        self.assertEqual(dc.solve(bank, y, parent)[0], expected)
        y[0, 0] = 30
        self.assertEqual(dc.solve(bank, y, parent)[0], [None]*12)

    def test_duplicate_signals_and_tampered_witnesses(self):
        v = np.zeros((2, 8), dtype=np.int16)
        y = np.zeros((1, 8), dtype=np.int16)
        index, bank = dc.signals(v)
        self.assertEqual(index, [0, 0])
        original = [1, 0, 0, 0, -1, -1]
        distances = dc.solve(bank, y, [0]*6)[0]
        self.assertEqual(distances, [0]*12)
        answers = [dict(edit=[*original[:4], *wire], cost=0, sign=1) for wire in dc.WIRES]
        self.assertEqual(dc.validate(answers, distances, v, y, index, original), 12)
        for field in ('cost', 'sign', 'wire', 'alias', 'missing'):
            wrong = deepcopy(answers)
            if field == 'sign':
                wrong[0]['sign'] = -1
            elif field == 'cost':
                wrong[0]['cost'] = 1
            elif field == 'wire':
                wrong[0]['edit'][4] = 1
            elif field == 'alias':
                wrong[0]['edit'][0] = 0
            else:
                wrong[0] = None
            with self.assertRaises(ValueError, msg=field):
                dc.validate(wrong, distances, v, y, index, original)


if __name__ == '__main__':
    unittest.main()
