"""Off-panel consistency, counting, ambiguity, and support tests."""
from itertools import combinations
from math import factorial
import json
import unittest
import numpy as np

if __package__:
    from .solver import fit
else:
    from solver import fit


def depart(model, batches):
    """Direct event scheduling. A handoff updates the upstream worker at service start."""
    kind, order, blocks = model
    out = []
    for lot in batches:
        arrival, free, row = 0, [0]*12, []
        for job in lot:
            arrival += int(job[0])

            def path(t, first, last):
                for i in range(first, last):
                    start = max(t, free[i])
                    if i-1 in blocks:
                        free[i-1] = start
                    t = start+int(job[order[i]+1])
                    free[i] = t
                return t

            if kind == 'join':
                joined = max(path(arrival, 0, 4), path(arrival, 4, 8))
                row.append(path(joined, 8, 12))
            else:
                row.append(path(arrival, 0, 12))
        out.append(row)
    return np.array(out)


def random_lots(seed, kind, n=16):
    rng = np.random.default_rng(seed)
    order = rng.permutation(12).tolist()
    if kind == 'join' and order[0] > order[4]:
        order = order[4:8]+order[:4]+order[8:]
    blocks = sorted(rng.choice(11, 4, replace=False).tolist()) if kind == 'block' else []
    target = [kind, order, blocks]
    x = rng.integers(0, 7, size=(n, 6, 13))
    if n >= 2:
        x[:2, :, 0] = 72
        x[:2, :, 1:] = 6*np.eye(12, dtype=int).reshape(2, 6, 12)
    return target, x


def witnesses(order, positions):
    # Strict order is forced by eleven pairwise comparisons.
    x = np.zeros((4+len(positions), 6, 13), dtype=int)
    for i in range(11):
        row, t = divmod(i, 3)
        x[row, 2*t, 0] = 72
        x[row, 2*t, 1+order[i]] = 6
        x[row, 2*t+1, 1+order[i+1]] = 6
    # A job with all services at 1 takes 12 ticks on a chain and 8 after a fork.
    x[3, 4:, 0] = 72
    x[3, 4, 1:] = 1
    for lot, i in zip(x[4:], positions):
        for t, (u, v) in enumerate(((1, 6), (1, 1), (5, 1))):
            lot[t, 1+order[i]] = u
            lot[t, 1+order[i+1]] = v
        lot[3:, 0] = 72
    return x


class Inverse(unittest.TestCase):
    def test_chain_and_obstructions(self):
        order = [2, 9, 7, 5, 0, 10, 11, 4, 3, 8, 1, 6]
        target = ['block', order, [0, 3, 6, 10]]
        for probes, count in (([], 331), ([0], 120), ([1], 211),
                              ([3, 6, 9], 28), ([0, 3, 6, 10], 1)):
            x = witnesses(order, probes)
            y = depart(target, x)
            model, stats = fit(x.tolist(), (-y).tolist())
            self.assertTrue(stats['complete'])
            self.assertEqual(stats['compatible'], count)
            self.assertEqual(stats['sign'], -1)
            self.assertEqual(stats['orders'], 1)
            expected = [['serial', order, []]]+[['block', order, list(m)] for m in combinations(range(11), 4)]
            exact = {json.dumps(s) for s in expected if np.array_equal(y, depart(s, x))}
            found = {json.dumps(s) for s in stats['survivors']}
            self.assertEqual(len(exact), count)
            self.assertTrue(found <= exact)
            if count <= 32:
                self.assertEqual(found, exact)
            if count == 1:
                self.assertEqual(model, target)

    def test_two_initial_lots(self):
        model, x = random_lots(43019, 'block', 2)
        y = depart(model, x)
        chosen, stats = fit(x, y)
        self.assertTrue(stats['complete'] and stats['closed'])
        self.assertEqual(stats['by_kind'], dict(serial=factorial(12), block=factorial(12)*330,
                                               join=factorial(12)//2))
        self.assertEqual(chosen, ['serial', list(range(12)), []])
        self.assertEqual(len(stats['survivors']), 32)
        self.assertAlmostEqual(sum(stats['represented'])/factorial(12), 5.)
        self.assertEqual(stats['sign'], 1)
        json.dumps(stats, allow_nan=False)

    def test_partial_class(self):
        # Any separated all-positive workload here excludes all serial classes.
        x = np.ones((1, 6, 13), int)
        x[:, :, 0] = 72
        model = ['join', list(range(12)), []]
        y = depart(model, x)
        chosen, stats = fit(x, y)
        self.assertEqual(stats['by_kind'], dict(serial=0, block=0, join=factorial(12)//2))
        self.assertEqual(chosen[0], 'join')

    def test_dense(self):
        for kind in ('serial', 'block', 'join'):
            for seed in (511, 1241, 9153):
                target, x = random_lots(seed, kind, 32)
                y = depart(target, x)
                for cap in (16, 32):
                    chosen, stats = fit(x[:cap], y[:cap])
                    self.assertTrue(stats['complete'])
                    self.assertGreater(stats['compatible'], 0)
                    self.assertEqual(chosen, stats['survivors'][0])
                    if stats['compatible'] <= 32:
                        self.assertIn(target, stats['survivors'])
                    for model in stats['survivors']:
                        self.assertTrue(np.array_equal(depart(model, x[:cap]), y[:cap]))
                self.assertEqual(fit(x, y, 10)[0], chosen)

    def test_cap_and_zero(self):
        x = np.ones((1, 6, 13), int)
        x[:, :, 0] = 0
        y = depart(['serial', list(range(12)), []], x)
        model, stats = fit(x, y)
        self.assertFalse(stats['complete'])
        self.assertIsNone(stats['compatible'])
        self.assertEqual(stats['costs'][0], 0)
        self.assertTrue(np.array_equal(depart(model, x), y))
        self.assertEqual(fit(0*x, 0*y)[1]['sign'], 1)

    def test_validation(self):
        target, x = random_lots(7136, 'join')
        y = depart(target, x)
        for a, b in [(x[0], y), (x, y[1:]), (x*1., y), (x, y.astype(bool)),
                     (x+1, y), (-x, y), (x, y*np.array([1, -1]*3))]:
            with self.assertRaises(ValueError):
                fit(a, b)
        for scale in (0, 11, 1., True):
            with self.assertRaises(ValueError):
                fit(x, y, scale)
