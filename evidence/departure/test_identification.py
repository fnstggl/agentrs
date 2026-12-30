"""Independent effects used by the all-input distinction proof."""
from itertools import combinations
import unittest
import numpy as np

if __package__:
    from .test_solver import depart
else:
    from test_solver import depart


def questions():
    """End each lot with a one-, two- or three-job legal distinguishing intervention."""
    tests = np.zeros((66+66+11, 8, 13), dtype=int)
    for i, (a, b) in enumerate(combinations(range(12), 2)):
        tests[i, -1, [a+1, b+1]] = 1
        tests[i+66, -2, a+1], tests[i+66, -1, b+1] = 1, 1
    for i in range(11):
        tests[i+132, -3:, i+1:i+3] = [(1, 6), (1, 1), (5, 1)]
    return tests


class Distinctions(unittest.TestCase):
    def test_all_boundaries(self):
        x = questions()
        for handoffs in [[]]+list(combinations(range(11), 4)):
            kind = 'block' if handoffs else 'serial'
            model = [kind, list(range(12)), handoffs]
            effects = depart(model, x[132:])[:, -1]
            self.assertEqual(effects.tolist(), [13 if i in handoffs else 9 for i in range(11)])

    def test_arms_and_orders(self):
        x = questions()
        records = [('serial', []), ('block', [0, 1, 5, 8]), ('join', [])]
        for kind, positions in records:
            p = [11, 7, 1, 8, 4, 2, 9, 5, 10, 3, 6, 0]
            model = [kind, p, positions if kind == 'block' else []]
            y = depart(model, x)[:, -1]
            for i, (a, b) in enumerate(combinations(range(12), 2)):
                first, second = p.index(a), p.index(b)
                opposite = kind == 'join' and {first//4, second//4} == {0, 1}
                self.assertEqual(y[i], 1 if opposite else 2)
                if kind != 'join' or first//4 == second//4:
                    self.assertEqual(y[i+66], 2 if first < second else 1)
            if kind == 'join':
                other = ['join', p[4:8]+p[:4]+p[8:], []]
                self.assertTrue(np.array_equal(depart(other, x), depart(model, x)))
