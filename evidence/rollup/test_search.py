"""Fresh synthetic fixtures for the independent conventional solver."""
import json
from random import Random
import unittest
import numpy as np

if __package__:
    from .search import fit
else:
    from search import fit


def execute(tree, x):
    if type(tree) is int:
        return x[:, :, tree]
    op, *children = tree
    args = [execute(child, x) for child in children]
    if len(args) == 2:
        return dict(add=np.add, sub=np.subtract, min=np.minimum, max=np.maximum)[op](*args)
    value, = args
    if op in ('lag', 'delta'):
        prev = np.pad(value[:, :-1], ((0, 0), (1, 0)))
        return prev if op == 'lag' else value-prev
    reduce = dict(min3=np.min, max3=np.max, sum3=np.sum)[op]
    return np.column_stack([reduce(value[:, max(0, j-2):j+1], axis=1)
                            for j in range(value.shape[1])])


def sample(seed, n=16):
    rng = np.random.default_rng(seed)
    x = rng.integers(-3, 4, (n, 8, 6))
    x[:2] = 0
    if n >= 2:
        x[1, 0] = 3
    return x


def synthetic(seed, nested):
    # Split recursively at a random position, independent of any host code.
    r = Random(seed)
    channels = [*range(6), r.randrange(6)]
    r.shuffle(channels)

    def build(seq, mode):
        if len(seq) == 1:
            return seq[0]
        k = r.randrange(1, len(seq))
        u = build(seq[:k], False)
        v = build(seq[k:], False)
        return [r.choice(['add', 'sub', 'min', 'max']), u, v]

    root = build(channels, False)
    def paths(t, path=()):
        yield path
        if type(t) is list:
            yield from paths(t[1], path+(1,))
            yield from paths(t[2], path+(2,))
    def wrap(t, path):
        if not path:
            return [r.choice(['lag', 'delta', 'sum3', 'min3', 'max3']), t]
        j = path[0]
        t[j] = wrap(t[j], path[1:])
        return t

    choices = list(paths(root))
    a, b = r.choice([(a, b) for a in choices for b in choices if a < b and
                     (a == b[:len(a)]) == nested])
    return wrap(wrap(root, b), a)


def syntax(t):
    if type(t) is int:
        if t not in range(6):
            raise ValueError('channel index')
        return 1, 0
    op, *args = t
    if op in ('add', 'sub', 'min', 'max'):
        a, b = map(syntax, args)
        return a[0]+b[0], a[1]+b[1]
    if op not in ('lag', 'delta', 'sum3', 'min3', 'max3'):
        raise ValueError('unknown operation')
    child, = args
    l, u = syntax(child)
    return l, u+1


class SearchTests(unittest.TestCase):
    def checked(self, x, y, scale=1):
        result = fit(x, y, scale)
        answer, r = result
        self.assertEqual(answer, r['survivors'][0])
        self.assertLessEqual(len(r['survivors']), 16)
        self.assertEqual(r['costs'], sorted(r['costs']))
        self.assertEqual(r['attempts'], r['evaluations']+r['duplicates']+r['rejected'])
        self.assertEqual(r['attempts'], sum(r[k] for k in ('enumerated', 'merged', 'random',
                         'mutated', 'crossed', 'local', 'replaced')))
        self.assertTrue(r['node_rows'] > 0)
        self.assertFalse(r['complete'])
        self.assertEqual(json.loads(json.dumps(result)), [answer, r])
        for t, cost, sign in zip(r['survivors'], r['costs'], r['signs'], strict=True):
            leaves, windows = syntax(t)
            self.assertLessEqual(leaves, 7)
            self.assertLessEqual(windows, 2)
            forecast = execute(t, np.asarray(x))
            plus = np.abs(forecast-y).sum()
            minus = np.abs(-forecast-y).sum()
            self.assertEqual(cost, min(plus, minus))
            self.assertEqual(sign, 1 if plus <= minus else -1)
        return result

    def test_controls_and_ties(self):
        x = sample(288051, 16)
        for i, sign in ((0, 1), (0, -1), (4, 1), (5, -1)):
            t, data = self.checked(x.tolist(), (x[:, :, i]*sign).tolist())
            self.assertEqual(t, i)
            self.assertEqual(data['costs'][0], 0)
            self.assertEqual(data['signs'][0], sign)
        t, data = self.checked(x*0, x[:, :, 3]*0)
        self.assertEqual(t, 0)
        self.assertEqual(set(data['signs']), {1})

    def test_exact_short_primitives(self):
        x = sample(288052)
        expressions = [['lag', ['sub', 2, 4]], ['delta', ['max', 2, 5]],
                       ['max3', ['min3', 0]], ['min', ['sum3', 1], ['lag', 2]],
                       ['sum3', ['add', ['max', 2, 5], 3]]]
        for t in expressions:
            _, data = self.checked(x, -execute(t, x))
            self.assertEqual(data['costs'][0], 0)

    def test_replay_and_context_substitution(self):
        for n, nested in ((16, True), (32, False)):
            x = sample(288051+n, n)
            y = execute(synthetic(32063+n, nested), x)
            a = self.checked(x, y)
            self.assertGreater(a[1]['contexts'], 0)
            self.assertEqual(a, fit(x, y))
            b = self.checked(x, y, 2)
            self.assertLessEqual(b[1]['costs'][0], a[1]['costs'][0])

    def test_validation(self):
        x = sample(15)
        y = x[:, :, 0]
        for u, v in ((x[:0], y[:0]), (x[0], y), (x[1:], y), (x.astype(float), y),
                     (x, y.astype(bool)), (x*2, y), (x, y*64)):
            with self.assertRaises(ValueError):
                fit(u, v)
        for scale in (True, 1.5, 0, 11):
            with self.assertRaises(ValueError):
                fit(x, y, scale)
