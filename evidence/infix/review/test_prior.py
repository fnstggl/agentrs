"""Off-panel fixtures with an independent recursive parser."""
from itertools import permutations
from math import factorial
from random import Random
import json
import unittest
import numpy as np

if __package__:
    from .prior import fit, predict, STYLES, TOTAL, TIERS
else:
    from prior import fit, predict, STYLES, TOTAL, TIERS


def score(model, word, reverse=False):
    style, codes = model
    args = [k%7 for k in word]
    ops = [codes[k//7-1] for k in word[1:]]

    def part(i, j):
        if i == j:
            return args[i]
        rank = min(op//7 for op in ops[i:j])
        group = [l for l in range(i, j) if ops[l]//7 == rank]
        split = (j-1 if style == 'immediate' else group[0]
                 if style == 'pending' and rank == 0 else group[-1])
        a, b = part(i, split), part(split+1, j)
        return (min(a, b), max(a, b), min(6, a+b), max(0, a-b), abs(a-b),
                (a+b)//2, 6-abs(a-b))[ops[split]%7]

    v = part(0, len(ops))
    return 6-v if reverse else v


def fixture(seed, style, mixed, n=16, known=15):
    rng = Random(seed)
    item = [style, rng.sample(range(21), 21)]
    reverse = bool(rng.randrange(2))
    x = [[1]]+[[1, 7*i+12] for i in range(known)]
    for _ in range(mixed):
        x.append([rng.randrange(7)]+[rng.randrange(7, 154) for _ in range(5)])
    while len(x) < n:
        x.append([rng.randrange(7)]+[rng.randrange(7, 154) for _ in range(rng.randrange(2, 6))])
    return x, [score(item, a, reverse) for a in x]

class TestPrior(unittest.TestCase):
    def test_independent_parser(self):
        rng = Random(369183)
        bank = [[k, rng.sample(range(21), 21)] for _ in range(4) for k in STYLES]
        flags = [bool(i % 2) for i in range(len(bank))]
        words = [[rng.randrange(7)]+[rng.randrange(7, 154) for _ in range(n)]
                 for n in range(13) for _ in range(12)]
        expected = [[score(model, word, flag) for word in words] for model, flag in zip(bank, flags)]
        np.testing.assert_array_equal(predict(bank, flags, words), expected)

    def test_multiplicity_and_controls(self):
        x, y = fixture(749832, 'immediate', 0)
        _, s = fit(x, y, limit=32)
        remaining = [3-y[1:].count(j) for j in range(7)]
        semantic = factorial(6)
        for r in remaining:
            semantic //= factorial(r)
        self.assertTrue(s['complete'] and not s['full_support'])
        self.assertEqual(s['total_mass'], 3*semantic*TIERS)
        self.assertEqual(s['canonical'], semantic*(1+2*TIERS))
        self.assertAlmostEqual(sum(s['weights']), 1.)
        bank, s = fit([[1]], [5], limit=32)
        self.assertEqual(s['total_mass'], 5*TOTAL)
        self.assertEqual(s['canonical'], TOTAL//TIERS+2*TOTAL)
        self.assertEqual(bank[0], ['immediate', list(range(21))])
        self.assertTrue(all(s['flags']))
        self.assertEqual(s['masses'][0], 2*TOTAL+TIERS)
        self.assertAlmostEqual(s['weights'][0], .4)
        json.dumps(s, allow_nan=False)

    def test_compound_exact_count(self):
        # After 20 calibrations the remaining operation follows from multiplicity.
        # Only two operations participate in the measured mixed expression.
        model = ['pending', list(range(21))]
        x = [[1]]+[[1, 7*j+12] for j in range(20)]+[[4, 7*4+1, 7*3+3]]
        y = [score(model, w, True) for w in x]
        bank, stats = fit(x, y, limit=64)
        self.assertTrue(stats['complete'])
        for item in stats['strata']:
            count = 0
            for left in permutations(range(3)):
                for right in permutations(range(3)):
                    key = list(range(21))
                    for f, order in ((3, left), (2, right)):
                        for j in range(3):
                            key[7*j+f] = order[j]*7+f
                    count += score([item['style'], key], x[-1], item['reverse']) == y[-1]
            self.assertEqual(item['count'], count*6**5 if item['reverse'] else 0)
        for candidate in bank:
            self.assertEqual([score(candidate, w, True) for w in x], y)

    def test_late_reconstruction(self):
        for kind in STYLES:
            x, y = fixture(749832, kind, 10, n=32, known=21)
            bank, s = fit(x, y, limit=512)
            self.assertTrue(s['full_support'] and s['complete'])
            self.assertEqual(sum(s['masses']), s['total_mass'])
            self.assertEqual(len(bank), s['canonical'])
            self.assertTrue(np.all(predict(bank, s['flags'], x) == y))

    def test_incomplete_backoff(self):
        x, y = fixture(749832, 'priority', 5, n=16, known=10)
        bank, s = fit(x, y, limit=32)
        self.assertFalse(s['complete'] or s['full_support'] or s['fallback'])
        self.assertTrue(np.all(predict(bank, s['flags'], x) == y))
        self.assertIsNone(s['total_mass'])
        self.assertIsNone(s['canonical'])
        # Real failure outside the calibrated design, kept as a negative check.
        x, y = fixture(794163, 'priority', 21, n=32, known=10)
        _, s = fit(x, y, limit=64)
        self.assertTrue(s['fallback'])
        self.assertFalse(s['complete'] or s['full_support'])
        self.assertGreater(s['costs'][0], 0)
        self.assertTrue(any(a['drawn'] and not a['accepted'] for a in s['strata']))

    def test_tie_and_validation(self):
        bank, s = fit([[3]], [3], limit=8)
        self.assertTrue(s['sign_tie'])
        self.assertFalse(any(s['flags']) or s['posterior_complete'])
        self.assertEqual(s['total_mass'], 5*TOTAL)
        _, s = fit([[1]], [3])
        self.assertTrue(s['complete'] and s['fallback'])
        self.assertEqual(s['total_mass'], 0)
        self.assertEqual(s['flags'], [False])
        for word in ([], [7], [0, 6], [False], [0, 154], [2]*7):
            with self.assertRaises(ValueError):
                fit([word], [4])
        with self.assertRaises(ValueError):
            predict([['priority', [1]*21]], [0], [[3]])


if __name__ == '__main__':
    unittest.main()
