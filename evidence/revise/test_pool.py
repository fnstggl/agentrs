"""Tests for the pooled decision benchmark, independent of the target host."""
from itertools import combinations
import unittest
import numpy as np
from . import freecold, pool
from .program import value
from .test_cold import universe, independent_grammar


class Check(unittest.TestCase):
    def test_independent_full_cube(self):
        X = universe(6)
        rng = np.random.default_rng(53)
        for n in (8, 22, 42):
            ix = rng.choice(len(X), n, replace=False)
            y = rng.integers(2, size=n)
            s, t = {}, {}
            a = freecold.solve(X[ix], y, s)
            b = pool.solve(X, ix, y, t)
            self.assertEqual(s['compatible'], t['compatible'])
            self.assertAlmostEqual(s['posterior_expected_accuracy'],
                                   t['posterior_expected_accuracy'])
            self.assertEqual(s['errors'], t['errors'])
            self.assertEqual(t['errors'], int((value(b, X[ix]) != y).sum()))

    def test_dependent_inputs(self):
        # Independent brute-force posterior. Unequal legal multiplicities,
        # missing combinations, and repeated conflicting labels.
        full = universe(3)
        rows = np.array([0, 1, 1, 3, 3, 3, 3, 5, 7])
        X = full[rows]
        functions = (np.arange(256)[:, None] >> np.arange(8)) & 1
        costs = independent_grammar(full, 7)
        costs[0] = costs[255] = 0
        k = sum((functions != functions[:, np.arange(8) ^ (1 << j)]).any(axis=1)
                for j in range(3))
        sizes = np.array([costs[j] for j in range(len(functions))])
        groups = 4*sizes + k
        prior = 2.**(-sizes.astype(float)) / np.bincount(groups)[groups]
        predictions = functions[:, rows]
        rng = np.random.default_rng(319)
        for n in range(1, 10):
            ids = rng.choice(len(X),size=n,replace=False)
            y = rng.integers(2, size=n)
            errors = (predictions[:, ids] != y).sum(axis=1)
            keep = errors == errors.min()
            prob = np.average(predictions[keep], axis=0, weights=prior[keep])
            stats = {}
            ast = pool.solve(X, ids, y, stats)
            self.assertEqual(stats['errors'], errors.min())
            self.assertEqual(stats['compatible'], keep.sum())
            best = np.where(predictions[keep], prob, 1-prob).mean(axis=1).max()
            self.assertAlmostEqual(best, stats['posterior_expected_accuracy'])
            self.assertAlmostEqual(best, np.where(value(ast,X), prob, 1-prob).mean())

    def test_width(self):
        v = (np.arange(4096)[:, None] >> (2*np.arange(6))) & 3
        X = np.array([v[:, i] == v[:, j] for i,j in combinations(range(6),2)],dtype=np.uint8).T
        ix = np.random.default_rng(75).choice(len(X),size=32,replace=False)
        y = X[ix, 1] ^ X[ix, 3] ^ X[ix, 7] ^ X[ix, 9]
        stats = {}
        t = pool.solve(X, ix, y, stats)
        self.assertEqual(stats['legal'],187)
        np.testing.assert_array_equal(y,value(t,X[ix]))
        with self.assertRaises(ValueError):
            pool.solve(X, [-1], [1])
        with self.assertRaises(ValueError):
            pool.solve(X, [2], [2])


if __name__ == '__main__':
    unittest.main()
