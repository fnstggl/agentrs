"""Independent synthetic histories for the conventional prefill comparison."""
from random import Random
import json
import unittest
import numpy as np

if __package__:
    from .prior import fit, bank, predict, native, LINE
else:
    from prior import fit, bank, predict, native, LINE


def rating(model, question, reverse=False):
    mode, shift, w, r = model
    b = question[-1]-154
    if len(question) == 1:
        a = 1
    else:
        if len(question) == 2:
            a, b, value = 1, 0, 5
        else:
            a = question[-2]
            sequence = [] if mode == 'flat' else [v%7 for v in question[1:-2] if w[v//7-1] == r[b]]
            value = (sequence[-1] if sequence else 0) if mode == 'last' else min(6, sum(sequence))
        a = (min(a, value), max(a, value), min(6, a+value), max(0, a-value),
             abs(a-value), (a+value)//2, 6-abs(a-value))[(b+shift)%7]
    return 6-a if reverse else a


def fixture(seed, n, mode, reverse=False, shift=0):
    rng = Random(seed)
    w = list(range(7))+[rng.randrange(7) for _ in range(14)]
    rng.shuffle(w)
    r = rng.sample(list(range(7))*3, 21)
    model = [mode, shift, w, r] if mode != 'flat' else ['flat', shift, [], []]
    x = [[1], [1, 12]]
    for _ in range(n-2):
        b = rng.randrange(21)
        x.append([rng.randrange(7)]+[rng.randrange(7, 154) for _ in range(rng.randrange(1, 4))]
                 +[LINE[b%7], 154+b])
    return x, [rating(model, a, reverse) for a in x]


def direct_agreement(left, right, a, b, shared, coarse):
    # Uniform independent draws over 21 actual writer ids and seven values.
    state = np.zeros((7, 7))
    state[0, 0] = 1
    i, j, who, v = np.indices((7, 7, 21, 7))
    x = np.where(who < a, v if left == 1 else np.minimum(6, i+v), i)
    y = np.where((a-shared <= who) & (who < a-shared+b),
                 v if right == 1 else np.minimum(6, j+v), j)
    good = (i[:, :, 0, 0]//(1+coarse) == j[:, :, 0, 0]//(1+coarse))
    average = 0
    for k in range(1, 11):
        next_state = np.zeros_like(state)
        np.add.at(next_state, (x, y), state[i, j]/147)
        state = next_state
        if k in (5, 7, 9, 10):
            average += state[good].sum()/4
    return average


class TestPrior(unittest.TestCase):
    def test_kernel(self):
        for p in ((1, 1, 15, 15, 15), (2, 2, 6, 13, 3), (1, 2, 8, 12, 1),
                  (1, 1, 1, 1, 0), (2, 1, 7, 0, 0)):
            for coarse in (0, 1):
                self.assertAlmostEqual(native().prefill_agreement(*p, coarse),
                                       direct_agreement(*p, coarse), places=12)

    def test_exact_likelihood_references(self):
        from math import comb
        denominator = sum((-1)**j*comb(7, j)*(7-j)**21 for j in range(8))
        both = sum((-1)**j*comb(6, j)*(7-j)**19 for j in range(7))/denominator
        # A compulsory link, two linked readers, an ambiguous pair and a floor collision.
        for probes, replies, expected in (
                ([[0, 9, 6, 154]], [2], (1/7, 1/7)),
                ([[0, 9, 6, 154], [0, 9, 0, 155]], [2, 2], (1/70, 1/70)),
                ([[0, 9, 16, 6, 154]], [2], (2/7-both, 2/7-2*both)),
                ([[0, 8, 0, 159]], [0], (1., 1.))):
            _, s = bank([[1], [1, 12]]+probes, [1, 1]+replies)
            for mode, reference in zip(('last', 'total'), expected):
                self.assertAlmostEqual(s['mode_mass'][mode]/reference, 1., delta=.025)

    def test_reversal_overwrite_and_duplicates(self):
        x = [[1], [1, 12], [3, 9, 9, 6, 154], [0, 9, 7, 6, 154]]
        for mode, y in (('last', [5, 5, 4, 6]), ('total', [5, 5, 2, 4])):
            choices, s = bank(x, y)
            self.assertTrue(all(t[0] == mode for t in choices))
            self.assertTrue(all(s['flags']))
            self.assertAlmostEqual(sum(s['weights']), 1.)
            for item in choices:
                self.assertEqual([rating(item, q, True) for q in x], y)
            self.assertEqual(s['strata'][mode]['fixed'], 1)
            self.assertEqual(s['strata'][mode]['attempts'], 32768)

    def test_costs_and_assignments(self):
        x, y = fixture(34081, 32, 'total', reverse=True)
        winner, s = fit(x, y)
        choices, q = bank(x, y)
        self.assertEqual((s['survivors'], s['weights']), (choices, q['weights']))
        self.assertEqual(winner[0], 'total')
        self.assertEqual(s['errors'][1], 0)
        self.assertGreaterEqual(s['estimated_quality'], s['initial_quality']-1e-12)
        self.assertTrue(s['decision']['matchings'] > 0)
        self.assertFalse(s['fallback'] or s['complete'])
        self.assertEqual([rating(winner, w, s['flag']) for w in x], y)
        other, _ = fixture(901821, 21, 'last')
        np.testing.assert_array_equal(predict(choices, s['flags'], other[2:]),
                                      [[rating(item, word, True) for word in other[2:]]
                                       for item in choices])
        json.dumps(s, allow_nan=False)

    def test_flat_and_shift(self):
        for shift in range(7):
            x, y = fixture(80198, 12, 'flat', True, shift)
            winner, s = fit(x, y)
            self.assertEqual(winner, ['flat', shift, [], []])
            self.assertTrue(s['flag'] and s['flat_dominates'])
            self.assertEqual(s['cost'], 0)
            self.assertEqual(s['complete'], shift != 0)
            if shift:
                np.testing.assert_array_equal(predict([winner], [True], x[2:]), [y[2:]])

    def test_impossible_or_invalid(self):
        x = [[1], [1, 12], [1, 9, 6, 154], [1, 9, 6, 154]]
        _, s = fit(x, [1, 1, 0, 2])
        self.assertTrue(s['fallback'] and s['complete'])
        self.assertGreater(s['cost'], 0)
        for q in ([1, 9, 9, 154], [1, 0, 6, 154], [2, 7, 6, 175], [1, -1, 6, 154],
                  [0, 7, 7, 7, 7, 6, 154], [1, 7, 6, True]):
            with self.assertRaises(ValueError):
                fit([[1], [1, 12], q], [1, 1, 0])
        for scale in (0, True, 11, 1.1):
            with self.assertRaises(ValueError):
                bank([[1], [1, 12]], [1, 1], scale=scale)


if __name__ == '__main__':
    unittest.main()
