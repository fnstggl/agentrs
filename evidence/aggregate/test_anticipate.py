from unittest import TestCase
import numpy as np
from lab.indicator import ridge
from lab.anticipate import phases, marginal, loss, objective, edit
from lab.mixture import proxy, feature_ids, words


class Anticipation(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(782)
        self.rows = [((0,)*4, 0), ((4095,)*4, 8)]
        self.rows += [(w, int(self.rng.integers(9))) for w in words(87, 14, 4)]
        self.stages = phases(self.rows, self.rng.uniform(0, 8, 256), self.rng.uniform(0, 8, 16))
        self.f = proxy()[1]

    def test_explicit_ensemble(self):
        full = self.stages[1]
        x, y, t = full
        def score(ids):
            values = []
            for j in range(1, 17):
                for z in (-4, 4):
                    w = ridge(x[:, ids], y[:, 0]+z*y[:, j])
                    self.assertAlmostEqual(w.sum(), 8)
                    values.append(np.square(t[:, 0]+z*t[:, j]-self.f[:, ids]@w).sum())
            return np.mean(values)
        pool = self.rng.choice(self.f.shape[1], size=32, replace=False).tolist()
        ids = pool[:14]
        gain = marginal(full, self.f, ids)
        start = score(ids)
        pairs = []
        for j in range(14, 31):
            self.assertAlmostEqual(start-score(ids+[pool[j]]), gain[pool[j]], places=7)
            pairs.append(list(range(14))+[j, j+1])
        values = loss(full, self.f, pool, np.array(pairs))
        expected = [score([pool[q] for q in pair]) for pair in pairs]
        np.testing.assert_allclose(values, expected, rtol=0., atol=1.e-7)

    def test_choice(self):
        initial = list(range(16))
        for name in ('current', 'mean', 'full'):
            terms, edits = edit(initial, objective(self.stages, name))
            self.assertEqual(len(set(feature_ids(terms))), 16)
            self.assertEqual(initial, list(range(16)))
            self.assertTrue(all(s['before'] >= s['after'] for s in edits))
            np.testing.assert_allclose([s['after'] for s in edits[:-1]],
                                       [s['before'] for s in edits[1:]], rtol=0., atol=2.e-8)
        self.assertRaises(Exception, objective, self.stages[:1], 'mean')
