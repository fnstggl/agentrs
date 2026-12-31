"""Synthetic and adversarial examples independent of development instances."""
from random import Random
import json
import unittest
import numpy as np

if __package__:
    from .search import fit, support
else:
    from search import fit, support


def compute(tree, x):
    def expr(t):
        if type(t) is int:
            return x[..., t]
        op, left, right = t
        fn = dict(add=np.add, sub=np.subtract, min=np.minimum, max=np.maximum)[op]
        return fn(expr(left), expr(right))
    if type(tree) is int:
        return expr(tree)
    g, p, h, q = [expr(t).T for t in tree[:4]]
    r, s = tree[-2:]
    a = b = zero = np.zeros(len(x), dtype=np.int64)
    result = []
    for t in range(x.shape[1]):
        u = p[t]+np.where(g[t] > (a, b, zero)[r], 0, a)
        v = q[t]+np.where(h[t] > (a, b, u, zero)[s], 0, b)
        a, b = u, v
        result.append(a-b)
    return np.column_stack(result)


def synthetic(seed, cascade):
    rng = Random(seed)
    def expr():
        a, b, c = rng.sample(range(6), 3)
        op = ('min', 'max', 'sub', 'add')
        f, g = rng.choice(op), rng.choice(op)
        return [f, [g, a, b], c] if rng.randrange(2) else [f, a, [g, b, c]]
    return [expr(), expr(), expr(), expr(), *([-1, 2] if cascade else [1, 0])]


def inputs(seed, n):
    x = np.random.default_rng(seed).integers(-3, 4, (n, 8, 6))
    x[:2] = 0
    x[1, -1] = 3
    return x

TOTAL = 3840**4


def common_oracle(x, y):
    """All 32^4 term choices with identical channels, grouped by paid traces."""
    ops = (np.add, np.subtract, np.minimum, np.maximum)
    signal = x[:, :, 0]
    counts = {}
    for f in ops:
        pair = f(signal, signal)
        for g in ops:
            for value in (g(signal, pair), g(pair, signal)):
                key = tuple(value.flat)
                counts[key] = counts.get(key, 0)+120
    bank = np.asarray(list(counts))
    order = np.indices((len(counts),)*4).reshape(4, -1)
    mass = np.prod(np.array(list(counts.values()), dtype=np.int64)[order], axis=0)
    assert int(mass.sum()) == TOTAL
    stats = {}
    for cascade in (True, False):
        valid = np.ones((2, len(mass)), dtype=bool)
        for t, measured in enumerate(y.flat):
            if t % 8 == 0:
                a = b = np.zeros(len(mass), dtype=int)
            g, p, h, q = bank[order, t]
            if cascade:
                a = p+a*(g <= 0)
                b = q+b*(h <= a)
            else:
                a, b = p+a*(g <= b), q+b*(h <= a)
            valid[0] &= a-b == measured
            valid[1] &= b-a == measured
        stats['cascade' if cascade else 'feedback'] = [int(mass[v].sum()) for v in valid]
    stats['raw'] = [int(np.array_equal(signal, y*s))*6 for s in (1, -1)]
    return stats


class TestSearch(unittest.TestCase):
    def test_total_ambiguity(self):
        x = np.zeros((4, 8, 6), dtype=int)
        bank, s = support(x, x[:, :, 0])
        self.assertIsNone(bank)
        self.assertTrue(s['limited'] and s['complete'] and s['sign_tie'])
        self.assertFalse(s['full_support'] or s['posterior_complete'])
        self.assertEqual(s['by_sign'], dict(raw=[6, 0], cascade=[TOTAL, 0], feedback=[TOTAL, 0]))
        self.assertEqual(s['canonical'], 2*1020**4+6)
        self.assertEqual(s['total_mass'], 5*TOTAL)

    def test_first_effect(self):
        from itertools import permutations, product
        x = np.zeros((4, 8, 6), dtype=int)
        x[-1, -1] = (-3, 2, 0, 1, 3, -1)
        y = x[:, :, 4]
        ops = (np.add, np.subtract, np.minimum, np.maximum)
        terms = [int(z) for a, b, c in permutations(x[-1, -1], 3)
                 for f, g in product(ops, repeat=2) for z in (f(g(a, b), c), f(a, g(b, c)))]
        counts = np.bincount(np.asarray(terms)+9, minlength=19)
        expected = int(counts[:-3] @ counts[3:])*3840**2
        _, s = support(x, y)
        self.assertEqual(s['by_sign'], dict(raw=[1, 1], cascade=[expected]*2, feedback=[expected]*2))
        self.assertEqual(s['total_mass'], 4*expected+2*TOTAL+TOTAL//5)

    def test_all_boundaries(self):
        x = np.repeat(inputs(10832, 4)[:, :, :1], 6, axis=2)
        for cascade in (True, False):
            y = -compute(synthetic(83523, cascade), x)
            self.assertTrue(y.any())
            counts = common_oracle(x, y)
            _, s = support(x, y)
            self.assertEqual(s['by_sign'], counts)
            self.assertEqual(s['total_mass'], sum(counts['cascade']+counts['feedback']) +
                             sum(counts['raw'])*(TOTAL//2))

    def test_feedback_alias(self):
        x = inputs(652078, 16)
        tree = synthetic(542899, False)
        swap = tree[2:4]+tree[:2]+tree[4:]
        y = compute(swap, x)
        np.testing.assert_array_equal(y, -compute(tree, x))
        winner, s = fit(x.tolist(), y.tolist())
        self.assertEqual(s['signs'], [1])
        self.assertEqual(s['canonical'], 1)
        a, b = s['by_sign']['feedback']
        self.assertTrue(a == b > 0)
        self.assertEqual(s['masses'], [a+b])
        np.testing.assert_array_equal(compute(winner, x), y)

    def test_membership_and_limits(self):
        for n in (4, 16, 32):
            x = inputs(652078, n)
            for cascade in (True, False):
                y = -compute(synthetic(542899, cascade), x)
                winner, s = fit(x, y)
                bank, full = support(x, y, scale=10)
                self.assertTrue(winner == s['survivors'][0] and winner in bank)
                self.assertEqual(s['by_sign'], full['by_sign'])
                self.assertTrue(full['posterior_complete'])
                self.assertEqual(len(bank), full['canonical'])
                self.assertEqual(len(set(map(json.dumps, bank))), len(bank))
                self.assertEqual(sum(full['masses']), full['total_mass'])
                self.assertAlmostEqual(sum(full['weights']), 1.)
                self.assertEqual(len(bank) <= 16, s['full_support'])
                for t, sign in zip(bank, full['signs'], strict=True):
                    np.testing.assert_array_equal(sign*compute(t, x), y)
                json.dumps(s, allow_nan=False)
        x = inputs(652078, 4)
        bank, s = support(x, compute(synthetic(542899, True), x), limit=1)
        self.assertTrue(bank is None and s['complete'] and s['limited'])
        x = inputs(228189, 4)
        bank, s = support(x, np.zeros((4, 8), dtype=int))
        self.assertTrue(bank is None and s['capped'] and not s['complete'])
        self.assertIsNone(s['by_sign'])
        self.assertIsNone(s['total_mass'])
        self.assertIsNone(s['canonical'])

    def test_extrema_and_controls(self):
        pos, neg = ['add', ['add', 0, 1], 2], ['add', ['add', 3, 4], 5]
        tree = [neg, pos, neg, neg, -1, 2]
        x = np.broadcast_to(np.array([3, 3, 3, -3, -3, -3]), (4, 13, 6))
        y = compute(tree, x)
        self.assertEqual(int(y[0, -1]), 234)
        _, s = fit(x[:, :8], -y[:, :8])
        self.assertEqual(s['costs'][0], 0)
        x = inputs(5183, 16)
        for i in (0, 5):
            winner, s = fit(x, -x[:, :, i])
            self.assertEqual(winner, i)
            self.assertEqual(s['signs'], [-1])
            self.assertEqual(s['masses'], [TOTAL//5 if i else 2*TOTAL])
        x.fill(0)
        y = x[:, :, 0]+234
        self.assertEqual(support(x, y)[0], [])
        _, s = fit(x, y)
        self.assertEqual(s['survivors'], list(range(6)))
        self.assertEqual(s['signs'], [1]*6)
        self.assertEqual(s['costs'], [128*234]*6)

    def test_validation(self):
        x = inputs(71793, 4)
        y = x[:, :, 0]
        for u, v in ((x[:, :7], y), (x, y*235), (x, y.astype(bool)), (x.astype(float), y),
                     (x*3, y), (x[:3], y[:3])):
            with self.assertRaises(ValueError):
                fit(u, v)
        for v in (False, 1., 0, 65537):
            with self.assertRaises(ValueError):
                fit(x, y, scale=v)
            with self.assertRaises(ValueError):
                support(x, y, limit=v)


if __name__ == '__main__':
    unittest.main()
