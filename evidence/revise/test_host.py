"""Exhaustive evaluator checks on a finite development source."""
import unittest
from itertools import combinations

import numpy as np
from .host import D, GROUPS, KINDS, episode, permutation


def relevant(y):
    rows = np.arange(1 << D)
    return [i for i in range(D) if np.any(y != y[rows ^ (1 << (D-1-i))])]


def table(y):
    cols = relevant(y)
    indices = [sum((1 << (D-1-col)) * (v >> (len(cols)-1-j) & 1)
                   for j, col in enumerate(cols)) for v in range(1 << len(cols))]
    return y[indices].reshape((2,)*len(cols))


def read_once(f):
    # Necessary and sufficient for a read-once formula with ANY binary Boolean
    # gates, after dropping all irrelevant inputs. A binary root partitions
    # variables into two groups. Each group can emit only one bit, so there
    # can be at most two row types and two column types. Recurse on their IDs.
    n = f.ndim
    if n <= 2:
        return True
    for k in range(1, n):
        for left in combinations(range(n), k):
            if 0 not in left:
                continue
            right = tuple(i for i in range(n) if i not in left)
            m = f.transpose(left + right).reshape(1 << k, -1)
            a, ai = np.unique(m, axis=0, return_inverse=True)
            b, bi = np.unique(m, axis=1, return_inverse=True)
            if len(a) > 2 or b.shape[1] > 2:
                continue
            if read_once(ai.reshape((2,)*k)) and read_once(bi.reshape((2,)*(n-k))):
                return True
    return False


class TestHost(unittest.TestCase):
    def test_twins_and_recombination(self):
        for seed in range(12):
            for r in (False, True, "fresh"):
                data = [episode(k, seed, recipient=r) for k in KINDS]
                X, _, prefix = data[0]
                self.assertEqual(len(set(prefix)), 8)
                self.assertTrue(all(f == prefix for _, _, f in data))
                np.testing.assert_array_equal(X @ (1 << np.arange(9, -1, -1)), np.arange(1024))
                self.assertTrue(all(np.array_equal(x, X) for x, _, _ in data))
                a, b, u, v = [y for _, y, _ in data]
                np.testing.assert_array_equal(a[prefix], u[prefix])
                np.testing.assert_array_equal(b[prefix], u[prefix])
                np.testing.assert_array_equal(1 - v, u)
                for y in a, b:
                    self.assertEqual(len(relevant(y)), 4)
                    self.assertTrue(np.any(y != u))
                    self.assertTrue(np.all(np.bincount(y) == 512))
                # Any differing full sequence is an affordable separator.
                self.assertTrue(len(set(np.flatnonzero(a != b)) - set(prefix)) > 0)
                self.assertEqual(len(relevant(u)), 1)
                self.assertEqual(len(relevant(v)), 1)

    def test_interface_vs_fresh(self):
        for kind in GROUPS["structural"]:
            for seed in (0, 1, 200):
                X, y, _ = episode(kind, seed)
                _, pure, _ = episode(kind, seed, recipient=True)
                _, fresh, _ = episode(kind, seed, recipient="fresh")
                recipient_index = X[:, permutation(seed)] @ (1 << np.arange(9, -1, -1))
                np.testing.assert_array_equal(pure[recipient_index], 1 - y)
                self.assertTrue(np.any(pure != fresh))
                self.assertEqual(len(set(relevant(pure)) & set(relevant(fresh))), 3)

    def test_capability_gap(self):
        # Positive control for recursive test and nontrivial negative cases.
        a, b, c, d = np.indices((2,)*4)
        self.assertTrue(read_once((a ^ b) | (c & d)))
        for kind in KINDS:
            y = episode(kind, 0)[1]
            self.assertEqual(read_once(table(y)), kind in GROUPS["control"])

    def test_invalid(self):
        for kind, seed, recipient in (("other", 0, False), ("scope", -1, False),
                                      ("scope", 0, "unknown")):
            with self.assertRaises(ValueError):
                episode(kind, seed, recipient=recipient)


if __name__ == "__main__":
    unittest.main()
