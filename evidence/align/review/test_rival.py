"""Exact tiny-family reduction, truncation checks, reproducibility and separation."""
from collections import Counter
import itertools
import random
import unittest

from align.review import rival
from align.review.rival_check import clean, recorded, signed_error, LETTERS


class TestRival(unittest.TestCase):
    def test_unique_and_distinct(self):
        u = [0, 43, 22, 39, 8, 6, 4, 11]
        w = [LETTERS[j][0] for j in u] + [next(k for k in range(10) if k not in LETTERS[u[-1]])]
        self.assertEqual(clean([[0]*8, u], w)[7:], [8, 8])
        self.assertEqual(clean([[1]*8, u], w)[7:], [8, 7])
        for label in range(45):
            if label == u[3]:
                continue
            v = u[:3] + [label] + u[4:]
            w[3] = min(set(LETTERS[u[3]]) - set(LETTERS[label]))
            for mode in [0, 1]:
                self.assertLess(clean([[mode]*8, v], w)[7], 8)

    def test_brute(self):
        # There are 168 distinct orders of five (0,1), two (0,2), one (0,3).
        # Exact counts pin their multiplicities because all eight positions use 0.
        r = [0]*5 + [1]*2 + [2]
        orders = sorted(set(itertools.permutations(r)))
        self.assertEqual(len(orders), 168)
        for sign, cost in itertools.product([1, -1], [0, 1]):
            g = random.Random(6210893 + cost)
            x = [[j]*12 for j in range(10)] + [g.choices(range(4), k=12) for _ in range(6)]
            y = [[sign*a + g.choice([1, 0, 0, -1]) for a in clean([[cost]*8, r], w)] for w in x]
            for i in range(10):
                fixed = sign * clean([[cost]*8, r], x[i])[-1]
                y[i][-2:] = [fixed - 1, fixed + 1]
            for cap in [10, 11, 16]:
                d = rival.census(x[:cap], y[:cap])
                self.assertTrue(d['complete'])
                total = 0
                for mode, key in enumerate(('skip', 'edit')):
                    expected = Counter()
                    for ref in orders:
                        diff = signed_error([[mode]*8, ref], sign, x[:cap], y[:cap])
                        if max(diff) <= 1:
                            expected[str(sum(diff))] += 1
                    total += sum(expected.values())
                    self.assertEqual(d['by_loss'][key + ('+' if sign == 1 else '-')], expected)
                self.assertEqual(d['candidates'], total)
                if cap == 10:
                    self.assertEqual(total, 336)
            spec, info = rival.solve(x, y)
            self.assertTrue(info['complete'])
            self.assertEqual(spec, [[cost]*8, r])
            self.assertEqual(d['candidates'], info['candidates'])
            self.assertAlmostEqual(d['top_weight'], info['top_weight'])

    def test_limit_and_validation(self):
        _, _, x, y, _ = recorded('count', 0, 1)
        d = rival.census(x, y, 1)
        self.assertFalse(d['complete'])
        self.assertEqual(d['work']['walk_fits'], 0)
        with self.assertRaises(ValueError):
            rival.solve(x[:12], y[:12])
        for a in [10, -1, True, 3.0]:
            x[0][0] = a
            with self.assertRaises(ValueError):
                rival.solve(x, y)

    def test_replay(self):
        ref, _, x, y, _ = recorded('active', 1, 1)
        answers = iter(y)
        repeat = rival.active(lambda order: next(answers))
        self.assertEqual(repeat['x'], x)
        self.assertEqual(repeat['y'], y)
        for i, action in enumerate(repeat['events']):
            self.assertEqual(action['before'], rival.digest([x[:i], y[:i], x[i]]))
        spec, note = rival.solve(x, y)
        self.assertEqual(spec, ref)
        self.assertTrue(note['hard'] and note['complete'])
        self.assertEqual((spec, note), rival.solve(x, y))

    def test_controls(self):
        for key in (0, 9):
            x = [[i]*12 for i in range(10)] + [[0, 1, 9]*4 for _ in range(6)]
            y = [[-int(t == key) for t in word] for word in x]
            spec, log = rival.solve(x, y)
            self.assertEqual(spec, [key, []])
            self.assertEqual(log['peak']['sign'], -1)


if __name__ == '__main__':
    unittest.main()
