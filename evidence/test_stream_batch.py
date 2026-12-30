import itertools
import unittest
from random import Random
from lab.stream_batch import solve, LIMIT


def trace(g, y, w):
    s, obs = 0, [y[0]]
    for a in w:
        s = g[s][a]
        obs.append(y[s])
    return obs


def inferred(g, data):
    labels = [None]*len(g)
    for w, y in data:
        s = 0
        for i, v in enumerate(y):
            if i:
                s = g[s][w[i-1]]
            if labels[s] not in (None, v):
                raise ValueError('inconsistent recovered states')
            labels[s] = v
    return labels


SINGLE = {'graph': [[0]*4], 'labels': [1]}


class Tests(unittest.TestCase):
    def test_common_suffix(self):
        g = [[1, 2, 0, 0], [0, 0, 3, 1], [0, 0, 1, 2], [0, 0, 0, 0]]
        labels = [0, 1, 1, 2]
        records = [(w, trace(g, labels, w)) for w in itertools.product(range(4), repeat=4)]
        h,b = solve(SINGLE, records, 6)
        self.assertEqual(len(h), 4)
        self.assertNotEqual(h[0][0], h[0][1])
        y = inferred(h, records)
        for w in itertools.product(range(4), repeat=6):
            self.assertEqual(trace(g, labels, w), trace(h, y, w))
        self.assertTrue(b['attempted'] <= LIMIT)

    def test_hold_and_relabel(self):
        base = {'graph': [[0, 1, 1, 0], [1, 0, 0, 1]], 'labels': [1, 2]}
        for labels in ([1, 2], [3, 0]):
            w = [0, 1, 1, 0, 2]
            h, b = solve(base, [(w, trace(base['graph'], labels, w))], 6)
            self.assertEqual(h, base['graph'])
            self.assertIsNot(h[0], base['graph'][0])
            self.assertEqual(b['attempted'], 0)

    def test_inconsistent(self):
        with self.assertRaises(ValueError):
            solve(SINGLE, [((0,), [1, 1]), ((0, 1), [1, 0, 0])], 7)

    def test_invariant(self):
        for k in range(7):
            r = Random(k+35553)
            g = [[r.randrange(7) for _ in range(4)] for _ in range(7)]
            y = [r.randrange(2) for _ in g]
            words = [[r.randrange(4) for _ in range(9)] for _ in range(16)]
            data = [(w, trace(g,y,w)) for w in words]
            h,b = solve(SINGLE, data, 1)
            self.assertEqual(h, solve(SINGLE, reversed(data), 101)[0])
            z = inferred(h, data)
            for w,l in data:
                self.assertEqual(trace(h,z,w), l)
            self.assertLessEqual(b['attempted'], LIMIT)
            self.assertEqual(b['trie_fallback'],0)
