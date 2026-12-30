from itertools import combinations, product
from random import Random
import unittest

import numpy as np

if __package__:
    from . import inverse as inv
    from .inverse_fixtures import create, score
else:
    import inverse as inv
    from inverse_fixtures import create, score


class Inversion(unittest.TestCase):
    def test_forced_matching_and_ties(self):
        graph = [[[i, i+1, 0] for i in range(0, 8, 2)]]
        masks = ([1 << i for i in range(8)]+[255-(1 << i) for i in range(8)]
                 +[3 << i for i in range(0, 8, 2)]
                 +[(1 << i)+(1 << j) for i, j in combinations(range(0, 8, 2), 2)])
        rows = []
        for m in masks:
            v = [(m >> i) & 1 for i in range(8)]
            rows.append([v, v, score(graph, v, v)])
        a, b = [0]*8, list(range(8))
        for suffix, counts in [([], (4096, 24576, 11)), ([[a, b, score(graph, a, b)]], (4096, 6144, 1))]:
            chosen, s = inv.solve(rows+suffix)
            self.assertTrue(s['complete'] and s['ranking_exact'])
            self.assertEqual((s['direct'], s['delayed'], s['classes']), counts)
            self.assertEqual((s['primary_classes'], s['agreement']), (1, 1))
            self.assertEqual(sum(s['weights']), 6*s['direct']+s['delayed'])
            self.assertIsNone(inv.separate(chosen, graph))

    def test_chronological_class_filtering(self):
        for kind, law in ((0, 'iid'), (1, 'ties')):
            g, r = create(0, kind, 32, law)
            initial, trace = inv.bank(r[:8])
            self.assertTrue(trace['complete'])
            self.assertEqual(trace['delayed'], 6*trace['direct'])
            self.assertIn(inv.signature(g), list(map(inv.signature, initial)))
            for n in (16, 32):
                ids = [i for i, h in enumerate(initial)
                       if all(score(h, a, b) == y for a, b, y in r[8:n])]
                current = [initial[i] for i in ids]
                mass = [trace['weights'][i] for i in ids]
                actual, s = inv.bank(r[:n])
                self.assertTrue(s['complete'])
                self.assertEqual(actual, current)
                self.assertEqual(mass, s['weights'])
                for name in ['direct_by_class', 'delayed_by_class']:
                    self.assertEqual([trace[name][i] for i in ids], s[name])
                self.assertEqual(inv.choose(current, mass), inv.choose(actual, s['weights']))

    def test_raw_witnesses(self):
        g, r = create(3, 1, 8)
        raw, info = inv.enumerate_codes(r)
        self.assertEqual(info['local_patterns'], 1680*28*122)
        self.assertEqual(len(raw), len(set(map(tuple, raw))))
        self.assertIn(g, [inv.decode(t) for t in raw])
        for code in raw:
            h = inv.decode(code)
            inv.valid(h)
            self.assertEqual(len(h), 4)
            self.assertIn(sum(t[2] for t in h[-1]), (0, 2))
            self.assertTrue(all(score(h, a, b) == y for a, b, y in r))

    def test_complete_separators(self):
        _, r = create(0, 1, 8)
        graphs, _ = inv.bank(r)
        for g, h in combinations(graphs, 2):
            a, b = inv.separate(g, h)
            self.assertTrue(set(a+b) <= {0, 1})
            self.assertNotEqual(score(g, a, b), score(h, a, b))
        for g in graphs:
            self.assertIsNone(inv.separate(g, g))

    def test_thresholds(self):
        rng = Random(2364831)
        for seed in range(6):
            graph = create(seed, seed % 2)[0]
            sig = inv.signature(graph)
            q = [[[rng.randrange(8) for _ in range(8)] for _ in range(2)] for _ in range(128)]
            expected = []
            for x, y in q:
                a, b = [[sum((v >= k) << i for i, v in enumerate(w)) for k in range(1, 8)]
                        for w in (x, y)]
                output = []
                for left, right, condition in sig:
                    state = right if any((condition >> m) & 1 for m in a) else left
                    output.append(sum((state >> m) & 1 for m in b))
                self.assertEqual(output, score(graph, x, y))
                expected.append(output)
            self.assertEqual(expected, inv.predict([graph], q)[0].tolist())

    def test_cartesian_ranking(self):
        rng = Random(763875)
        waves = [rng.sample(range(8), 8) for _ in range(14)]
        graphs = [create(k, k % 2)[0] for k in range(8)]
        graphs += [graphs[3], graphs[0]]
        weights = [k+2 for k in range(len(graphs))]
        hits, info = inv.exact_ranking(graphs, weights, np.asarray(waves, np.uint8))
        table = [tuple(tuple(score(g, a, b)) for a, b in product(waves, repeat=2)) for g in graphs]
        expected = [sum(w*sum(x == y for x, y in zip(row, other)) for w, other in zip(weights, table))
                    for row in table]
        self.assertEqual(expected, hits)
        self.assertEqual(len(set(table)), info['primary_classes'])
        _, a = inv.choose(graphs*7, weights*7)
        self.assertFalse(a['ranking_exact'])
        self.assertEqual(a['scores'][:10]*7, a['scores'])

    def test_empty_and_truncated(self):
        zero = [0]*8
        self.assertIsNone(inv.choose([], [])[0])
        g, s = inv.solve([[zero, zero, [2]*8]])
        self.assertIsNone(g)
        self.assertTrue(s['complete'])
        for key, limit, stop in [('supports', 3, 'support'), ('joins', 1, 'joins'),
                                 ('triples', 1, 'triples')]:
            graphs, info = inv.bank([[zero, zero, zero]], **{key: limit})
            self.assertFalse(info['complete'])
            self.assertEqual(info['stop'], stop)
            for g in graphs:
                self.assertEqual(score(g, zero, zero), zero)
        for bad in ([], [[zero, zero, [False]*8]], [[zero, zero, [0]*9]], [[zero, zero, [8]*8]]):
            with self.assertRaises(ValueError):
                inv.bank(bad)


if __name__ == '__main__':
    unittest.main()
