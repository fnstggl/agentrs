"""Synthetic, reduced exact calculations. No source or grading imports."""
import itertools
import random
import unittest

from backlog.review import rival


def density(x, y, gains, law, key=-1, orientation=1):
    mass = 1.
    for w, answers in zip(x, y):
        prev = []
        for req, outcome in zip(w, answers):
            kind, bit = divmod(req, 2)
            direction = 2*bit-1
            if key < 0:
                level = sum(prev) + (prev[-1] if prev else 0)
            else:
                level = orientation*(-5 if key == kind and key else 5)
            mass *= (10+level*direction*outcome)/10
            if key < 0:
                if outcome > 0:
                    prev = prev[-2:] + [gains[kind]*direction]
                elif law and prev:
                    prev.pop()
    return mass


def integration(x, y, letters):
    levels = (-2, -1, 1, 2)
    values = [0.]*5
    projected = [0.]*2
    histogram = [[0.]*4 for _ in letters]
    top = 0.
    for sign, h in enumerate([1, -1]):
        for k in range(14):
            z = density(x, y, None, None, k, h)/(26 if k else 1)
            values[2 if k else sign] += z
            projected[sign] += z
            top = max(top, z)
        for law in (0, 1):
            for vs in itertools.product(levels, repeat=len(letters)):
                gains = {0: 0, 1: 2*h, **dict(zip(letters, vs))}
                z = density(x, y, gains, law)/(2*4**len(letters))
                values[3+law] += z
                projected[sign] += z
                top = max(top, z/4**(12-len(letters)))
                for i, v in enumerate(vs):
                    histogram[i][levels.index(v)] += z
    total = sum(values)
    return ([a/total for a in values], [z/total for z in projected],
            [[v/sum(values[3:]) for v in row] for row in histogram], top/total)


class TestRival(unittest.TestCase):
    def test_mixed(self):
        # Cross both sides of the eight by four split with active triples.
        letters = [2, 9, 10, 11, 13]
        g = random.Random(9875701)
        x = [[1]*12, [0]*12] + [[2*g.choice([0, 1]+letters)+g.randrange(2)
                                for _ in range(12)] for _ in range(14)]
        y = [g.choices([-1, 1], k=12) for w in x]
        mass, sign, values, peak = integration(x, y, letters)
        _, info = rival.solve(x, y)
        self.assertEqual(info['work']['assignments'], 4*4**12)
        for a, b in zip(mass, info['mass'].values()):
            self.assertAlmostEqual(a, b, places=9)
        for a, b in zip(sign, info['orientation']):
            self.assertAlmostEqual(a, b, places=9)
        self.assertAlmostEqual(peak, info['map']['weight'], places=9)
        for i in range(2, 14):
            expected = values[letters.index(i)] if i in letters else [.25]*4
            for a, b in zip(expected, info['effective'][i-2]):
                self.assertAlmostEqual(a, b, places=9)

    def test_strict_inputs(self):
        with self.assertRaises(ValueError):
            rival.solve([[0]*12]*16, [[0]*12]*16)
        with self.assertRaises(ValueError):
            rival.solve([[0]*12]*12, [[1]*12]*12)
        with self.assertRaises(ValueError):
            rival.choose([list(range(12))]*2, [[1]*12]*2)

    def test_entropy_and_median(self):
        import numpy as np
        import math
        x = [[1]*12, [0]*12]
        y = [[-1, 1]*6, [1, -1]*6]
        order, info = rival.choose(x, y)
        self.assertEqual(len({token//2 for token in order}), 1)
        # Check the full autoregressive distribution without sharing recursion.
        rows = np.array(list(itertools.product([-1, 1], repeat=12)), dtype=int)
        models = np.array([-2, -1, 1, 2, -2, -1, 1, 2, 5, -5])
        likelihood = np.ones((10, 4096))
        for law in range(2):
            hist = np.zeros((4096, 3), dtype=int)
            for j, req in enumerate(order):
                direction = 1 if req%2 else -1
                level = hist @ np.array([2, 1, 1])
                for k in range(4*law, 4*law+4):
                    likelihood[k] *= (10+direction*models[k]*rows[:, j]*level)/20
                if law == 0:
                    for k in (8, 9):
                        likelihood[k] *= (10+direction*models[k]*rows[:, j])/20
                accepts = rows[:, j] == 1
                hist[accepts, 1:] = hist[accepts, :2]
                hist[accepts, 0] = direction
                if law:
                    hist[~accepts, :2] = hist[~accepts, 1:]
                    hist[~accepts, 2] = 0
        np.testing.assert_allclose(likelihood.sum(axis=1), 1.)
        mass = np.array(info['weights'])
        z = mass[:, None]*likelihood
        mi = np.sum(z*np.log2(likelihood/z.sum(axis=0)))
        self.assertAlmostEqual(mi, info['information'], places=9)
        costs = np.abs(models[:, None] - models[None, :])
        prior = min(costs @ mass)
        post = (costs @ z).min(axis=0).sum()
        self.assertAlmostEqual(prior-post, info['median'], places=9)
        before = min(sum(mass[:4]),sum(mass[4:8]))
        after = np.minimum(z[:4].sum(axis=0),z[4:8].sum(axis=0)).sum()
        self.assertAlmostEqual(before-after, info['law'], places=9)
        self.assertTrue(math.isfinite(info['value']))

    def test_population(self):
        from backlog.review.rival_check import quality, head
        key = [0, [], [], []]
        q = [-1, [0, 2]+[1]*12, [[3, 4, 0],[1, 2, 3]], [2,1,1]]
        self.assertAlmostEqual(quality(q, -1, q, -1), 1.)
        self.assertAlmostEqual(quality(key, 1, key, -1), .375)
        self.assertAlmostEqual(quality([1, [], [], []], 1, key, 1), 1-10/(14*16))
        self.assertEqual(head(key, [[1]*12], [[1, -1]*6]), 1)

    def test_prefix_consistency(self):
        g = random.Random(6595000)
        x = [[1]*12, [0]*12]+[[2*k+g.randrange(2) for _ in range(12)]
                                 for k in [*range(1, 14), 2]]
        y = [g.choices([-1, 1], k=12) for _ in x]
        _, info = rival.solve(x, y)
        _, event = rival.choose(x, y)
        self.assertAlmostEqual(info['mass']['Hold'], event['mode'][0], places=9)
        self.assertAlmostEqual(info['mass']['Undo'], event['mode'][1], places=9)


if __name__ == '__main__':
    unittest.main()
