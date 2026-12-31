"""Numerical comparisons on synthetic independent inputs and analytic reductions."""
import itertools
import random
import math
import unittest
from collections import defaultdict

import numpy as np

from beacons.review import rival
from beacons.review.rival_check import dot, draw, pair_loss, read, response


def independent_margins(x, y):
    # Multiply probabilities directly for every individual local law.
    local = np.ones((2, 2, 10, 100))
    static = np.ones((2, 11))
    for word, row in zip(x, y):
        prior = {}
        for token, ans in zip(word, row):
            t, side = divmod(token, 2)
            polarity = (2*side - 1) * ans
            for key in range(11):
                f = polarity * (1 - 2*(t == key))
                static[0, key] *= 1 + f/2
                static[1, key] *= 1 - f/2
            for a, b in itertools.combinations([i for i in range(10) if i != t], 2):
                for m in (0, 1):
                    f = polarity * read((a, b, m+1), prior)
                    local[m, 0, t, 10*a+b] *= 1 + f/2
                    local[m, 1, t, 10*a+b] *= 1 - f/2
            prior.pop(t, None)
            prior[t] = ans
    paths = np.array([(0, *p) for p in itertools.permutations(range(1, 10))
                      if p[0] > p[-1]], np.int8)
    weights = np.ones((2, 2, len(paths))) / (2*len(paths))
    pairs = []
    for i in range(10):
        r, t = np.where(paths == i)
        p, q = paths[r, t-1], paths[r, (t+1) % 10]
        pairs.append(10*np.minimum(p, q)+np.maximum(p, q))
        weights *= local[:, :, i, pairs[-1]]
    static[:, :10] /= 20
    total = weights.sum() + static.sum()
    weights /= total
    static /= total
    by_class = [*static[:, 10], static[:, :10].sum(), *weights.sum(axis=(1, 2))]
    incident = []
    for i in range(10):
        values = defaultdict(float)
        for s, sign in enumerate((1, -1)):
            for j in range(11):
                values[-1, -2, sign*(5-10*(j == i))] += static[s, j]
            for m in range(2):
                z = np.bincount(pairs[i], weights[m, s], minlength=100)
                for k in np.flatnonzero(z):
                    values[(*divmod(int(k), 10), sign*(m+1))] = z[k]
        incident.append(values)
    return by_class, max(static.max(), weights.max()), incident


def loss(values, rule):
    return sum(w * pair_loss(rule, z) for z, w in values.items())


class TestRival(unittest.TestCase):
    def test_geometry(self):
        p = [np.mean([1-(1-n*.1)**t for t in range(24)]) for n in range(4)]
        r = [1, 2, 1]
        self.assertAlmostEqual(pair_loss(r, [3, 4, 1]), 2*p[2])
        self.assertAlmostEqual(pair_loss(r, [2, 3, 1]), 2*p[2]-2*p[3]/3)
        self.assertAlmostEqual(pair_loss(r, [1, 5, 3]), p[1])
        self.assertAlmostEqual(pair_loss(r, [1, 2, 2]), 2*p[1])
        self.assertAlmostEqual(pair_loss([1, 2, 2], [2, 3, -2]), 2*(2*p[1]-p[2]))

    def test_both_signs_calibration_and_prior(self):
        x = [[1]*12, [3]*12] * 8
        for s in [1, -1]:
            key, log = rival.solve(x, [[s]*12 for _ in x])
            self.assertEqual(key, [10, []])
            self.assertEqual(log['corr'], s*192)
        _, log = rival.solve(x, [[-1, 1]*6 for _ in x])
        self.assertAlmostEqual(log['mass']['Recent'], .5, places=9)
        self.assertAlmostEqual(log['mass']['Agreement'], .5, places=9)

    def test_full_conditional_decision(self):
        g = random.Random(605130)
        x = [[1]*12, [3]*12] + [g.sample(range(20), 12) for _ in range(14)]
        truth, orientation = draw(83, 1)
        y = []
        for w in x:
            row = []
            def readback(t, z):
                row.append(1 if g.random() < .5 + z*orientation/4 else -1)
                return row[t]
            response(truth, w, readback)
            y.append(row)
        key, info = rival.solve(x, y)
        mass, peak, margin = independent_margins(x, y)
        np.testing.assert_allclose(mass, list(info['mass'].values()), rtol=1e-8, atol=1e-10)
        self.assertAlmostEqual(peak, info['peak']['weight'], places=9)
        self.assertEqual(info['corr'], dot(key, x, y))
        # Enumerate every distinct signed local action, then minimize over the calibrated
        # correlation using a dictionary DP. Static keys are alternatives at graph level.
        reachable = {0: 0.}
        for i, weights in enumerate(margin):
            actions = [(0, 1, 0)]
            inputs = [k for k in range(10) if k != i]
            for a, b in itertools.combinations(inputs, 2):
                actions.extend((a, b, c) for c in [1, -1, 2, -2])
            for a in inputs:
                b = next(j for j in inputs if a != j)
                actions.extend([(a, b, 3), (a, b, -3)])
            self.assertEqual(len(actions), 163)
            choices = {}
            for action in actions:
                rows = [(0, 1, 0)] * 10
                rows[i] = action
                v = dot([-1, rows], x, y)
                choices[v] = min(choices.get(v, 1e3), loss(weights, action))
            updated = {}
            for c, val in reachable.items():
                for d, err in choices.items():
                    updated[c+d] = min(updated.get(c+d, 1e3), val+err)
            reachable = updated
        best = min(v for k, v in reachable.items() if k >= 0)
        for k in range(11):
            s = -1 if dot([k, []], x, y) < 0 else 1
            best = min(best, sum(loss(w, (-1, -2, s*(5-10*(k == i)))) for i,w in enumerate(margin)))
        self.assertAlmostEqual(1-best/40, info['q'], places=9)

    def test_information_with_one_unseen_stripe(self):
        x = [[2*(j % 9)+1]*12 for j in range(27)]
        y = [[1]*12]*27
        word, log = rival.choose(x, y)
        self.assertEqual(log['work']['bank_states'], 2)
        self.assertAlmostEqual(log['mass']['Keep'], 20/21)
        n = sum(t//2 == 9 for t in word)
        self.assertEqual(n, 12)
        # The retained states agree everywhere except at 9. The stratification
        # boundary at 128/21 permits 6 or 7 minority representatives.
        def binary_information(q):
            value = 0.
            for r in range(n+1):
                a = .75**r * .25**(n-r)
                b = .25**r * .75**(n-r)
                mean = (1-q)*a + q*b
                value += math.comb(n, r) * ((1-q)*a*math.log2(a/mean) + q*b*math.log2(b/mean))
            return value
        gap = min(abs(log['information']-binary_information(m/128)) for m in (6, 7))
        self.assertLess(gap, 1e-9)

    def test_openings_and_determinism(self):
        x, y = [[1]*12, [3]*12], [[-1, 1]*6, [1, -1]*6]
        a = rival.choose(x, y)
        self.assertEqual(a, rival.choose(x, y))
        self.assertEqual(len(a[0]), 12)
        self.assertEqual(a[1]['work']['outcomes'], 4096*30)
        self.assertEqual(rival.choose([], [])[0], x[0])
        self.assertEqual(rival.choose(x[:1], y[:1])[0], x[1])
        with self.assertRaises(ValueError):
            rival.solve(x, y)
        with self.assertRaises(ValueError):
            rival.solve(x*8, [[0]*12]*16)


if __name__ == '__main__':
    unittest.main()
