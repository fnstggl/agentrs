"""Off-panel synthetic checks for the conventional public prior."""
import json
from random import Random
import unittest
import numpy as np

if __package__:
    from .search import fit, support
else:
    from search import fit, support


def compute(tree, x):
    def value(t):
        if type(t) is int:
            return x[:, :, t]
        op, a, b = t
        return dict(min=np.minimum, max=np.maximum, add=np.add, sub=np.subtract)[op](value(a), value(b))
    if type(tree) is int:
        return value(tree)
    # Old readings include a third constant-zero slot at index -1.
    state = np.zeros((3, len(x)), dtype=np.int64)
    fields = [(value(test), compare, value(payload), fallback)
              for test, compare, payload, fallback in tree]
    trace = []
    for k in range(x.shape[1]):
        state[:2] = np.asarray([np.where(u[:, k] > state[v], w[:, k], state[z])
                                for u, v, w, z in fields])
        trace.append(state[:2].max(axis=0))
    return np.column_stack(trace)


def synthetic(seed, guard):
    rng = Random(seed)
    ops = ('min', 'max', 'add', 'sub')
    def branch():
        a, b, c = rng.sample(range(6), 3)
        if rng.choice([True, False]):
            return [rng.choice(ops), [rng.choice(ops), a, b], c]
        return [rng.choice(ops), a, [rng.choice(ops), b, c]]
    return [[branch(), 1-i if guard else -1, [rng.choice(ops), *rng.sample(range(6), 2)],
             i if guard else 1-i] for i in range(2)]


def inputs(seed, n):
    x = np.random.default_rng(seed).integers(-3, 4, (n, 8, 6))
    x[:2] = 0
    x[1, -1] = 3
    return x


TOTAL = (3840*120)**2


def common_signal_oracle(x, y):
    """All channels equal, so a 128 x 128 grid spans the entire ordered syntax."""
    assert np.all(x == x[:, :, :1])
    signal = x[:, :, 0]
    triggers, payloads = [], []
    ops = (np.add, np.subtract, np.minimum, np.maximum)
    for inner in ops:
        pair = inner(signal, signal)
        for outer in ops:
            for tri in (outer(pair, signal), outer(signal, pair)):
                for write in ops:
                    triggers.append(tri)
                    payloads.append(write(signal, signal))
    triggers, payloads = np.array(triggers), np.array(payloads)
    result = {'raw': [int(np.all(signal == s*y))*6 for s in (1, -1)]}
    for law in ('guard', 'copy'):
        valid = np.ones((2, 128, 128), dtype=bool)
        for lot in range(len(x)):
            left = right = np.zeros((128, 128), dtype=int)
            for k in range(8):
                trig, val = triggers[:, lot, k, None], payloads[:, lot, k, None]
                if law == 'guard':
                    left, right = np.where(trig > right, val, left), np.where(trig.T > left, val.T, right)
                else:
                    left, right = np.where(trig > 0, val, right), np.where(trig.T > 0, val.T, left)
                valid[0] &= np.maximum(left, right) == y[lot, k]
                valid[1] &= np.maximum(left, right) == -y[lot, k]
        # Each trigger has 6P3 bindings and each payload has 6P2.
        result[law] = [int(v.sum())*(120*30)**2 for v in valid]
    return result


class TestSearch(unittest.TestCase):
    def test_all_compatible(self):
        x = np.zeros((4, 8, 6), dtype=int)
        bank, stats = support(x, x[:, :, 0])
        self.assertIsNone(bank)
        self.assertTrue(stats['complete'] and stats['limited'] and stats['sign_tie'])
        self.assertFalse(stats['posterior_complete'] or stats['full_support'])
        self.assertEqual(stats['total_mass'], 5*TOTAL)
        self.assertEqual(stats['by_sign'], {'guard': [TOTAL, 0], 'copy': [TOTAL, 0], 'raw': [6, 0]})
        self.assertEqual(stats['canonical'], (1020*75)*(1020*75+1)+6)
        _, stats = fit(x, x[:, :, 0])
        self.assertEqual(stats['sampled_strata'], 2)
        self.assertEqual(set(stats['signs']), {1})
        self.assertAlmostEqual(sum(stats['represented']), 1.)
        self.assertFalse(stats['materialized'])

    def test_exact_counts(self):
        x = np.repeat(inputs(7283, 4)[:, :, :1], 6, axis=2)
        for guard in (True, False):
            y = -compute(synthetic(9271, guard), x)
            self.assertTrue(y.any())
            expected = common_signal_oracle(x, y)
            _, s = support(x, y)
            self.assertEqual(s['by_sign'], expected)
            self.assertEqual(s['total_mass'], sum(expected['guard']+expected['copy']) +
                             sum(expected['raw'])*(TOTAL//2))

    def test_reset_histogram(self):
        from itertools import permutations
        x = np.zeros((4, 8, 6), dtype=int)
        x[-1, -1] = [-3, 2, 0, 1, 3, -1]
        v = x[-1, -1]
        ops = (np.add, np.subtract, np.minimum, np.maximum)
        writes = sum(int(t > 0) for a, b, c in permutations(v, 3)
                     for f in ops for g in ops for t in (g(a, f(b, c)), g(f(a, b), c)))
        values = np.asarray([f(a, b) for f in ops for a, b in permutations(v, 2)])

        def cdf(t):
            return (writes*int((values <= t).sum()) + (3840-writes)*120*int(t >= 0))**2
        y = x[:, :, 4]
        expected = [cdf(t)-cdf(t-1) for t in (3, -3)]
        _, s = support(x, y)
        self.assertEqual(s['by_sign'], {'guard': expected, 'copy': expected, 'raw': [1, 1]})
        self.assertEqual(s['total_mass'], 2*sum(expected)+2*TOTAL+TOTAL//5)

    def test_cost_orientation_and_membership(self):
        for n in (4, 16, 32):
            x = inputs(12884, n)
            for guard in (True, False):
                y = -compute(synthetic(92154, guard), x)
                winner, fit_stats = fit(x.tolist(), y.tolist())
                bank, full = support(x, y, scale=10)
                self.assertEqual(fit_stats['by_sign'], full['by_sign'])
                self.assertEqual(fit_stats['canonical'], full['canonical'])
                self.assertEqual(winner, fit_stats['survivors'][0])
                self.assertEqual(fit_stats['costs'][0], 0)
                if bank is not None:
                    self.assertTrue(full['posterior_complete'])
                    self.assertEqual(len(bank), full['canonical'])
                    self.assertEqual(sum(full['masses']), full['total_mass'])
                    self.assertAlmostEqual(sum(full['weights']), 1.)
                    self.assertIn(winner, bank)
                    self.assertEqual(len(set(map(json.dumps, bank))), len(bank))
                    self.assertEqual(len(bank) <= 16, fit_stats['posterior_complete'])
                else:
                    self.assertTrue(full['limited'])
                    self.assertFalse(fit_stats['posterior_complete'])
                for tree, sign, cost in zip(fit_stats['survivors'], fit_stats['signs'],
                                            fit_stats['costs'], strict=True):
                    self.assertEqual(int(abs(sign*compute(tree, x)-y).sum()), cost)
                json.dumps(fit_stats, allow_nan=False)
        x = inputs(12884, 16)
        bank, stats = support(x, compute(synthetic(92154, True), x), limit=1)
        self.assertIsNone(bank)
        self.assertTrue(stats['limited'])

    def test_raw_and_empty(self):
        x = inputs(4927, 16)
        for i in (0, 5):
            tree, stats = fit(x, -x[:, :, i])
            self.assertEqual(tree, i)
            self.assertEqual(stats['signs'], [-1])
            self.assertEqual(stats['masses'], [TOTAL//5 if i else 2*TOTAL])
        x.fill(0)
        y = np.ones((16, 8), dtype=int)
        bank, stats = support(x, y)
        self.assertEqual(bank, [])
        self.assertEqual(stats['total_mass'], 0)
        _, s = fit(x, y)
        self.assertEqual(s['survivors'], list(range(6)))
        self.assertEqual(s['costs'], [128]*6)
        self.assertEqual(s['signs'], [1]*6)

    def test_validation(self):
        x = inputs(222, 4)
        y = x[:, :, 0]
        for badx, bady in ((x, y[:, :7]), (x, y*7), (x*2, y), (x, y.astype(bool)),
                           (x[:3], y[:3]), (x.astype(float), y)):
            with self.assertRaises(ValueError):
                fit(badx, bady)
        for k in (0, 65537, False, 1.5):
            with self.assertRaises(ValueError):
                support(x, y, limit=k)
            with self.assertRaises(ValueError):
                fit(x, y, scale=k)


if __name__ == '__main__':
    unittest.main()
