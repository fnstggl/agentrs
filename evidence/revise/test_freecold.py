"""From evidence/: python -m unittest revise.test_freecold"""
from math import comb
from functools import lru_cache
import unittest
import numpy as np
from .cold import solve as bounded
from .freecold import solve, _tables, _costs
from .program import compile_graph, value, pos, factor
from .test_cold import independent_grammar, run, universe
from lab.graph import Program


@lru_cache(None)
def _tiny_costs():
    return independent_grammar(universe(3), 7)


def brute3(X, y):
    """Enumerate all 256 functions *without* support projection."""
    costs = _tiny_costs()
    F = np.arange(256)[:, None] >> np.arange(8) & 1
    relevant = np.array([np.any(F != F[:, np.arange(8) ^ (1 << j)], axis=1)
                         for j in range(3)]).sum(axis=0)
    size = np.array([costs[i] if relevant[i] else 0 for i in range(256)])
    ids = X @ (1 << np.arange(3))
    losses = np.sum(F[:, ids] != y, axis=1)
    group = size * 4 + relevant
    counts = np.bincount(group)
    weights = (2. ** -size.astype(float)) / counts[group]
    weights[losses != losses.min()] = 0
    mean = (weights @ F) / weights.sum()
    optimum = np.where(F != 0, mean, 1 - mean).mean(axis=1)
    return int(losses.min()), float(np.max(optimum[weights > 0]))


class FreeColdTest(unittest.TestCase):
    def test_cover(self):
        total = sum(comb(4, k) * len(_tables(k)[0]) for k in range(5))
        self.assertEqual(total, 2**16)
        costs, _ = _costs(4)
        self.assertTrue(np.all(costs < 255))
        np.testing.assert_array_equal(costs, costs[::-1])
        exact = independent_grammar(universe(4), 5)
        self.assertEqual(set(np.flatnonzero(costs <= 5)), set(exact))
        for mask, size in exact.items():
            if mask not in (0, 65535):
                self.assertEqual(costs[mask], size)

    def test_bayes_optimum(self):
        rng = np.random.default_rng(95)
        for n in (1, 3, 7, 14):
            for _ in range(8):
                X, y = rng.integers(2, size=(n, 3)), rng.integers(2, size=n)
                stats = {}
                ast = solve(X, y, stats)
                loss, optimum = brute3(X, y)
                self.assertEqual(int((run(ast, X) != y).sum()), loss)
                self.assertEqual(stats['errors'], loss)
                self.assertAlmostEqual(stats['posterior_expected_accuracy'], optimum)

    def test_unrestricted_repeated_use(self):
        X = universe(4)
        costs, _ = _costs(4)
        # Select a hard function by generic formula length, not a host rule.
        bits = int(np.argmax(costs)) >> np.arange(16) & 1
        self.assertGreater(np.sum(run(bounded(X, bits), X) != bits), 0)
        stats = {}
        graph = solve(X, bits, stats)
        self.assertEqual(stats["compatible"], 1)
        np.testing.assert_array_equal(run(graph, X), bits)

    def test_compiler(self):
        rng = np.random.default_rng(95)
        X = universe(4)
        Z = np.zeros((len(X), 10), dtype=np.uint8)
        columns = np.array([1, 3, 7, 8])
        Z[:, columns] = X
        for values in [np.zeros(16, int), np.ones(16, int),
                       *rng.integers(2, size=(16, 16))]:
            t = factor(values, 4)
            np.testing.assert_array_equal(value(t, X), values)
            ast = solve(Z, values)
            np.testing.assert_array_equal(run(ast, Z), values)
            vm = Program.load(compile_graph(ast, 10))
            out = [vm.run(z.tolist())[-1] ^ int(pos(ast)[1]) for z in Z]
            np.testing.assert_array_equal(out, values)

    def test_duplicate_receipts_and_input_validation(self):
        X = universe(3)
        for data, y in [(X, np.arange(8)), (X, []), (X + 1, X[:, 0]),
                        (X[:0], []), (X, np.full(8, np.nan))]:
            with self.assertRaises(ValueError):
                solve(data, y)
        stats = {}
        solve(np.repeat(X[:1], 3, axis=0), [1, 0, 1], stats)
        self.assertEqual(stats["errors"], 1)


if __name__ == "__main__":
    unittest.main()
