import unittest
import numpy as np

if __package__:
    from .foreign import make, evaluate, _route
else:
    from foreign import make, evaluate, _route


class ForeignTest(unittest.TestCase):
    def test_actions_and_routes(self):
        x, y = make(573, 32)
        self.assertEqual((x.shape, y.shape), ((32, 32, 8), (32, 32)))
        self.assertEqual((x.dtype, y.dtype), (np.float32, np.int64))
        for X, Y in zip(x, y):
            self.assertEqual(len(np.unique(X, axis=0)), 32)
            self.assertEqual(len(np.unique(X[:, 4:], axis=0)), 8)
            np.testing.assert_array_equal(np.bincount(Y), [8]*4)
            for panel in np.unique(X[:, 4:], axis=0):
                m = (X[:, 4:] == panel).all(1)
                np.testing.assert_array_equal(np.sort(Y[m]), np.arange(4))
                np.testing.assert_array_equal(np.sort(X[m, :4].argmax(1)), np.arange(4))
        a, b = make(573, 2)
        np.testing.assert_array_equal(a, x[:2])
        np.testing.assert_array_equal(b, y[:2])
        self.assertFalse((make(574, 32)[1] == y).all())

    def test_order_matters_and_pulses_reset(self):
        pairs = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
        switches = np.array([[1, 1, -1, -1], [-1]*4, [1, 1, -1, -1]])
        def go(order):
            return _route(np.zeros(3, dtype=int), switches, pairs, order, np.ones(4), np.arange(4))
        np.testing.assert_array_equal(go([0, 1, 2, 3]), [2, 0, 2])
        np.testing.assert_array_equal(go([1, 0, 2, 3]), [1, 0, 1])

    def test_causal_reveal_and_scoring(self):
        x, y = make(951, 9)
        history = []
        def policy(X, obs, legal):
            t = len(history)
            np.testing.assert_array_equal(X, x)
            np.testing.assert_array_equal((obs >= 0).sum(1), np.full(9, t))
            np.testing.assert_array_equal(obs[obs >= 0], y[obs >= 0])
            np.testing.assert_array_equal(legal.sum(1), np.full(9, 24 - t if t < 8 else 0))
            i = legal.argmax(1)
            history.append(i)
            X.fill(0)
            obs.fill(99)
            legal.fill(False)
            return np.full((*obs.shape, 4), .25), i
        r = evaluate(policy, 951, 9, holdout=8)
        np.testing.assert_array_equal(r["choices"], history[:-1])
        np.testing.assert_allclose(r["nll"], np.log(4))
        np.testing.assert_allclose(r["fixed_brier"], .75)
        np.testing.assert_allclose(r["fixed_accuracy"], np.broadcast_to(r["fixed_accuracy"][0], (9, 9)))
        np.testing.assert_allclose(r["accuracy"][0], .25)

    def test_fail_closed(self):
        def repeat(X, obs, legal):
            return np.full((*obs.shape, 4), .25), np.zeros(len(obs), dtype=int)
        with self.assertRaises(ValueError):
            evaluate(repeat, 42, 2, budget=2)
        with self.assertRaises(ValueError):
            evaluate(lambda *args: (np.full((2, 32, 4), np.nan), None), 42, 2)
        with self.assertRaises(ValueError):
            evaluate(repeat, 42, 2, budget=9)


if __name__ == "__main__":
    unittest.main()
