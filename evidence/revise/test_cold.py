"""From evidence/: python -m unittest revise.test_cold"""
import json
from pathlib import Path
import unittest

import numpy as np
from .cold import solve


def run(t, X):
    if type(t) is int:
        assert 0 <= t < X.shape[1]
        return X[:, t]
    a = run(t[1], X)
    if t[0] == "!":
        return 1 - a
    b = run(t[2], X)
    return {"|": a | b, "&": a & b, "^": a ^ b}[t[0]]


def leaves(t):
    return 1 if type(t) is int else sum(leaves(s) for s in t[1:])


def independent_grammar(X, cap):
    """Brute force: both polarities, all ordered child pairs, all supports."""
    full = (1 << len(X)) - 1
    one = {sum(int(b) << j for j, b in enumerate(col)) for col in X.T}
    levels = [set(), one | {full ^ x for x in one}]
    for n in range(2, cap + 1):
        new = set()
        for i in range(1, n):
            for a in levels[i]:
                for b in levels[n - i]:
                    for c in (a & b, a | b, a ^ b):
                        new.add(c)
                        new.add(full ^ c)
        levels.append(new)
    return {v: cost for cost in range(cap, 0, -1) for v in levels[cost]}


def universe(d):
    return (np.arange(1 << d)[:, None] >> np.arange(d)) & 1


class ColdTest(unittest.TestCase):
    def test_all_three_bit_functions(self):
        X = universe(3)
        for cap in (3, 5):
            costs = independent_grammar(X, cap)
            for label in range(256):
                y = label >> np.arange(8) & 1
                stats = {}
                t = solve(X, y, stats, max_leaves=cap)
                found = (int((run(t, X) != y).sum()), leaves(t))
                self.assertEqual(found, min(((v ^ label).bit_count(), n)
                                            for v, n in costs.items()))
                self.assertEqual(found, (stats["errors"], stats["leaves"]))

    def test_repeated_and_contradictory(self):
        X = universe(3)
        rng = np.random.default_rng(73)
        for cap in (1, 2, 4, 5):
            costs = independent_grammar(X, cap)
            functions = np.array(list(costs))[:, None] >> np.arange(8) & 1
            for _ in range(4):
                ids = rng.integers(8, size=70)
                y = rng.integers(2, size=len(ids))
                model = solve(X[ids], y, max_leaves=cap)
                found = (int((run(model, X[ids]) != y).sum()), leaves(model))
                losses = np.sum(functions[:, ids] != y, axis=1)
                self.assertEqual(found, min(zip(losses, costs.values())))

    def test_labels_and_permutations(self):
        X = universe(5)
        rng = np.random.default_rng(802)
        for shift in range(5):
            x = np.roll(X, shift, axis=1)
            y = (x[:, 0] | (1 - x[:, 2])) ^ (x[:, 1] & (x[:, 3] ^ x[:, 4]))
            t = solve(x, y)
            order = rng.permutation(len(y))
            self.assertEqual(t, solve(x[order], y[order]))
            self.assertEqual(leaves(t), 5)
            np.testing.assert_array_equal(run(t, x), y)

    def test_bounded(self):
        X = universe(3)
        for data, y in [(X, np.arange(8)), (X, []), (X + 1, X[:, 0]),
                        (X[:0], []), (X, np.full(8, np.nan))]:
            with self.assertRaises(ValueError):
                solve(data, y)
        with self.assertRaises(ValueError):
            solve(X, X[:, 0], max_leaves=6)

    def test_old_source_ceiling(self):
        # This is a regression on the *old* public screen, not confirmation.
        from work import document
        path = Path(__file__).resolve().parents[1] / "work" / "screen.json"
        rows = json.loads(path.read_text())["rows"]
        domain = universe(6)
        counts = {}
        for row in rows:
            if row["case"] < 2:
                continue
            pairs = row["first"] + [(x, y) for x, _, y in row["probes"]]
            for n in (16, 32):
                ids, y = np.array(pairs[:n]).T
                t = solve(domain[ids], y)
                result = run(t, domain)
                truth = [document.render(row["case"], document.fresh(x, 0, 1))
                         for x in range(len(domain))]
                key = (row["mode"], n)
                counts[key] = counts.get(key, 0) + int((result == truth).sum())
        self.assertEqual(counts, {("information", 16): 896, ("information", 32): 896,
                                  ("blind", 16): 888, ("blind", 32): 896})


if __name__ == "__main__":
    unittest.main()
