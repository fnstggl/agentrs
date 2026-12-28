"""Regression tests for the alternative reader. No transfer cases used."""
import unittest

import numpy as np

if __package__:
    from . import stack
else:
    import stack


class TestStack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = 301
        cls.x, cls.y = stack.sci.world(cls.seed * 100000, stack.sci.PRACTICE[0])
        cls.x = stack.sci.standardize(cls.x)
        cls.prior = np.zeros(len(cls.x))
        cls.ids = np.arange(16)
        cls.params, cls.labels = stack.train(cls.seed, 32)

    def test_nested_stream_and_matched_cost(self):
        _, expected_cost = stack.sci.train(self.seed, 32)
        self.assertEqual(self.labels, expected_cost)
        chain = list(stack.checkpoints(self.seed, (0, 32, 128)))
        self.assertEqual([row[0] for row in chain], [0, 32, 128])
        for arm in ("gated", "global"):
            np.testing.assert_array_equal(chain[1][1][arm], self.params[arm])
            self.assertFalse(np.allclose(chain[2][1][arm], self.params[arm]))

    def test_first_step_exact_fit(self):
        rng = np.random.default_rng(self.seed)
        n = int(rng.integers(8, 32))
        perm = rng.permutation(len(self.x))
        s, q = perm[:n], perm[n:n+24]
        base, experts, gate = stack.design(self.x, self.prior, s, self.y[s])
        m, labels = stack.train(self.seed, 1)
        self.assertEqual(labels, n+24)
        for arm, w in m.items():
            rows = np.array([np.kron(gate[:len(w)], e - b)
                             for e, b in zip(experts[q], base[q])])
            scale = np.sqrt(len(q) * max(np.mean(self.y[s]**2), 0.25**2))
            ridge = np.sqrt(w.size/10.) * np.eye(w.size)
            fit = np.linalg.lstsq(np.vstack([rows/scale, ridge]),
                                  np.r_[(self.y[q] - base[q])/scale, np.zeros(w.size)],
                                  rcond=None)[0]
            np.testing.assert_allclose(w.ravel(), fit, atol=1e-12)

    def test_support_only_and_permutation(self):
        y2 = self.y.copy()
        y2[len(self.ids):] = np.nan
        for arm in stack.ARMS:
            def call(ids, y):
                return stack.predict(self.params, self.x, self.prior, ids, y[ids], arm)
            a = call(self.ids, self.y)
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a, call(self.ids, y2))
            np.testing.assert_allclose(a, call(self.ids[::-1], self.y), atol=1e-12)
            np.testing.assert_allclose(-a, call(self.ids, -self.y), atol=1e-12)
            np.testing.assert_array_equal(self.prior, call(self.ids[:0], self.y))

    def test_ridge_and_fixed_controls(self):
        args = self.x, self.prior, self.ids, self.y[self.ids]
        base = stack.sci.update(None, *args)[0]
        empty, labels = stack.train(self.seed, 0)
        self.assertEqual(labels, 0)
        for arm in ("gated", "global"):
            np.testing.assert_array_equal(stack.predict(empty, *args, arm), base)
            self.assertGreater(np.linalg.norm(stack.predict(self.params, *args, arm) - base), 1e-5)
        for arm in ("ridge", "mixed", "bayes"):
            np.testing.assert_array_equal(stack.predict(empty, *args, arm),
                                          stack.predict(self.params, *args, arm))


if __name__ == "__main__":
    unittest.main()
