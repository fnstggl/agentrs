"""Finite exact counterchecks for the extension argument and numeric reader."""
from fractions import Fraction as F
from itertools import product
import math
import unittest
import numpy as np

import extension_review as r


# Two direct worlds, four delayed worlds. Families have equal mass.
# Columns are the two opening answers, a later bit and two fresh goals.
FACT = [(1, 1, 0, 0, 1), (1, 0, 1, 0, 0),
        (1, 1, 1, 1, 0), (1, 1, 0, 0, 0), (1, 1, 1, 1, 1), (0, 1, 0, 1, 1)]
PRIOR = [2, 2, 1, 1, 1, 1]


def conditional(privileged=False):
    # First ask column zero. Given reply one, ask column one on three
    # of four policy tapes. Otherwise ask it on one of four tapes.
    mass = {}
    for i, bits in enumerate(FACT):
        for tape in range(4):
            threshold = 1 + 2*bits[0]
            if privileged and i == 0:
                threshold = 1
            second = 1 if tape < threshold else 2
            if (bits[0], second, bits[second]) == (1, 1, 1):
                mass[i] = mass.get(i, 0) + PRIOR[i]
    return {i: F(w, sum(mass.values())) for i, w in mass.items()}


def score(weights, questions):
    def risk(q):
        yes = sum(w*FACT[i][3+q] for i, w in weights.items())
        # Fixed cold rule predicts the late answer on the first question
        # and its complement on the second.
        miss = sum(w*((FACT[i][2]^q) != FACT[i][3+q]) for i, w in weights.items())
        return min(yes, 1-yes), miss
    return tuple(sum(column)/len(questions) for column in zip(*map(risk, questions)))


def empirical(worlds, questions):
    w = {i: F(worlds.count(i), len(worlds)) for i in set(worlds)}
    low, err = score(w, questions)
    return low-err


class TestReview(unittest.TestCase):
    def test_adaptive_cancellation(self):
        p = conditional()
        self.assertEqual(p, {0: F(2, 5), 2: F(1, 5), 3: F(1, 5), 4: F(1, 5)})
        self.assertNotEqual(p, conditional(privileged=True))
        self.assertEqual(score(p, (0, 1)), (F(2, 5), F(1, 5)))
        self.assertEqual(r.RATIO, 160)

    def test_exact_product_sample(self):
        p = conditional()
        n, m = 3, 2
        grid = {(w, q): empirical(w, q)
                for w in product(p, repeat=n) for q in product((0, 1), repeat=m)}
        mean, dx, dy = F(0), F(0), F(0)
        for (w, q), point in grid.items():
            mean += math.prod(p[i] for i in w) * point / 2**m
            for i in range(n):
                for z in p:
                    dx = max(dx, abs(point - grid[w[:i]+(z,)+w[i+1:], q]))
            for i in range(m):
                dy = max(dy, abs(point - grid[w, q[:i]+(1-q[i],)+q[i+1:]]))
        self.assertEqual(mean, F(1, 25))
        self.assertGreater(F(1, 5), mean)
        self.assertLessEqual(F(1, 5)-mean, .5/math.sqrt(n))
        self.assertLessEqual(dx, F(2, n))
        self.assertLessEqual(dy, F(3, 2*m))

    def test_sampling_with_reuse(self):
        dup = r.interval(list(range(62))+[1, 2], 1000, 200)
        self.assertAlmostEqual(dup['effective'], 4096/68)
        single = r.interval(['u'], 500, 200)
        repeated = r.interval(['u']*4, 2000, 800)
        self.assertEqual(single['gain'], repeated['gain'])
        self.assertGreater(dup['gain'][2]-dup['gain'][0], dup['gain'][0]-dup['gain'][1])

    def test_terms(self):
        for j, (i, k, d) in enumerate(r.TERMS):
            a = [1 << i, 0, 0, 0, 0]
            a[d] |= 1 << k
            b = [1 << i, 0, 1 << k, 0, 0]
            difference = r.table([[a, b], [b, a]])
            ref = np.zeros(85, int)
            ref[1+j] = 1
            np.testing.assert_array_equal(difference[:, :-1], np.stack([ref, -ref]))

    def test_small_ridge_and_integer_scores(self):
        rng = np.random.default_rng(23015)
        x = r.table(rng.integers(0, 256, (5, 2, 5)))
        w = rng.integers(-1, 2, size=(31, 84), dtype=np.int16)
        y = r.answers(w, x)
        fit = r.regress(w, x)
        augmented = np.column_stack((np.ones(len(w)), y))
        # Solve by explicit pseudo-observations with an unpenalized intercept.
        design = np.vstack((augmented, np.sqrt(.001*len(w))*np.eye(6)[1:]))
        rhs = np.vstack((w, np.zeros((5, 84))))
        reference = np.linalg.lstsq(design, rhs, rcond=None)[0]
        a, q, b = fit
        np.testing.assert_allclose(np.vstack([b-q@a, a]), reference, atol=1e-11)
        coefficients = r.emit(fit, y)
        fresh = r.table(rng.integers(0, 256, (23, 2, 10)))
        truth = r.answers(w, fresh)
        losses = np.count_nonzero((coefficients@fresh.T >= 0) != truth)
        yes = truth.sum(0)
        self.assertEqual(r.counts(w, coefficients, fresh),
                         (int(np.minimum(yes, len(w)-yes).sum()), int(losses)))

    def test_tampering(self):
        row = dict(error=77, minority=5, fit={'seed': 123})
        report = dict(row, cpu=0, wall=0, peak=0, train_cpu=0)
        r.check_case(row, report)
        for k, v in [('minority', 4), ('error', 78), ('fit', {'seed': 321})]:
            with self.assertRaises(ValueError):
                r.check_case(row, dict(report, **{k: v}))


if __name__ == '__main__':
    unittest.main()
