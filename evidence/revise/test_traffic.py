"""Evaluator-only exhaustive capability checks, independent of solver syntax."""
from itertools import combinations
import unittest
import numpy as np
from .traffic import episode, permutation, names, GROUPS, KINDS


def floor(X, y, width):
    """Minimum number of wrong replies with any deterministic head over
    exactly width pair comparisons. More features can always be ignored.
    """
    eq = np.stack([X[:, a] == X[:, b] for a, b in combinations(range(X.shape[1]), 2)])
    best = len(X)
    for c in combinations(range(len(eq)), width):
        sig = np.zeros(len(X), np.uint8)
        for j in c:
            sig = 2 * sig + eq[j]
        n = np.bincount(2 * sig + y, minlength=2 << width)
        best = min(best, int(n.reshape(-1, 2).min(1).sum()))
    return best


class TestTraffic(unittest.TestCase):
    def test_minimum_comparisons(self):
        for kind, needed in zip(KINDS, (3, 4, 1, 1)):
            X, y, _ = episode(kind, 7)
            for k in range(needed):
                self.assertGreater(floor(X, y, k), 0)
            self.assertEqual(floor(X, y, needed), 0)

    def test_commissioning(self):
        for seed in (2, 3, 50):
            for recipient in (False, True, "remap"):
                rows = [episode(k, seed, recipient) for k in KINDS]
                X, _, first = rows[0]
                self.assertEqual(len(set(first)), 8)
                self.assertTrue(all(x[2] == first for x in rows))
                self.assertTrue(all(np.array_equal(x[0], X) for x in rows))
                np.testing.assert_array_equal(X @ (4 ** np.arange(5, -1, -1)), np.arange(4096))
                a, b, c, d = [r[1] for r in rows]
                np.testing.assert_array_equal(c[first], a[first])
                np.testing.assert_array_equal(c[first], b[first])
                np.testing.assert_array_equal(c, 1 - d)
                self.assertEqual(min(np.bincount(c[first])), 2)
                for s, t in ((a, b), (a, c), (b, c)):
                    self.assertGreater(len(set(np.flatnonzero(s != t)) - set(first)), 0)

    def test_names_and_rewiring(self):
        for seed in range(5):
            for kind in GROUPS["structural"]:
                X, y, _ = episode(kind, seed)
                _, remap, _ = episode(kind, seed, "remap")
                _, fresh, _ = episode(kind, seed, True)
                self.assertTrue(np.all(np.array(names(seed)) != np.arange(4)))
                idx = np.argsort(names(seed))[X[:, permutation(seed)]] @ (4 ** np.arange(5, -1, -1))
                np.testing.assert_array_equal(remap[idx], 1 - y)
                self.assertTrue(np.any(remap != fresh))

    def test_invalid(self):
        for k, seed, r in (("?", 0, False), ("forward", -1, False), ("unchanged", 0, "?")):
            with self.assertRaises(ValueError):
                episode(k, seed, r)


if __name__ == "__main__":
    unittest.main()
