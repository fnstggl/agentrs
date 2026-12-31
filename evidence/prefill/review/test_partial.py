"""Synthetic checks and small exhaustive comparisons for open-reader optimization."""
import json
from random import Random
import unittest
import numpy as np

if __package__:
    from . import partial as p
else:
    import partial as p


def fixture(seed, mode, n, reverse):
    rng = Random(seed)
    w = list(range(7))+rng.choices(range(7), k=14)
    rng.shuffle(w)
    r = rng.sample(list(range(7))*3, 21)
    x, y = [[1], [1, 12]], [1, 1]
    for _ in range(n-2):
        k = rng.randrange(21)
        q = [rng.randrange(7)]+[rng.randrange(7, 154) for _ in range(3)]
        hits = [u%7 for u in q[1:] if w[u//7-1] == r[k]]
        supplied = (hits[-1] if mode == 'last' and hits else min(6, sum(hits)))
        y.append(supplied//2 if k%7 == 5 else 6-supplied if k%7 in (3, 6) else supplied)
        x.append([*q, p.prior.LINE[k%7], 154+k])
    return x, [6-a if reverse else a for a in y]


def brute(kinds, masks, weights, width, floor):
    kernel = p.native().partial_value
    values = {}
    for law in (0, 1):
        for trial in range(1 << width):
            v = sum(weight*kernel(law, k, trial.bit_count(), target.bit_count(),
                                  (trial & target).bit_count(), floor)
                    for k, target, weight in zip(kinds, masks, weights))
            values[law, trial] = v
    return values


class TestOpen(unittest.TestCase):
    def test_all_small_sets(self):
        rng = Random(522725)
        for width in (3, 6, 9):
            kinds = rng.choices([0, 1], k=18)
            masks = rng.sample(range(1 << (width+3)), len(kinds))
            weights = np.asarray(rng.choices(range(1, 40), k=len(kinds)), dtype=np.float64)
            weights /= weights.sum()
            result, metrics, work = p.solve(kinds, np.tile(masks, (21, 1)).T, weights,
                                            1024, allow=(1 << width)-1)
            self.assertEqual(work[:, -1].sum(), 0)
            for reader in (0, 5):
                all_masks = brute(kinds, masks, weights, width, int(reader == 5))
                self.assertAlmostEqual(all_masks[tuple(result[reader, :2])], max(all_masks.values()), 11)
                self.assertAlmostEqual(metrics[reader, 0], max(all_masks.values()), 11)

    def test_extended_table(self):
        # When the candidate uses every writer under Last, matching the final
        # entry of an independent uniform writer set occurs with known chance.
        for b in range(16):
            conditional = p.native().partial_value(0, 0, 21, b, b, 0)
            self.assertAlmostEqual(conditional, b/21+(1-b/21)/7, 12)
        for law in (0, 1):
            for a in range(16):
                self.assertAlmostEqual(p.native().partial_value(law, law, a, a, a, 1), 1., 12)
        for law in (1, 2):
            for a, b, c in ((0, 5, 0), (4, 12, 4), (15, 12, 8)):
                q = p.prior.native().prefill_agreement(law, 2, a, b, c, 0)
                self.assertAlmostEqual(p.native().partial_value(law-1, 1, a, b, c, 0), q, 12)

    def test_budget(self):
        result, values, work = p.solve([0], [[1]*21], [1.], 1)
        self.assertTrue((values[:, 0] > .99999).all())
        self.assertTrue((result[:, 1] == 1).all())
        _, values, work = p.solve([1, 0], [[15]*21, [16]*21], [.4, .6], 1)
        self.assertEqual(work[:, -1].sum(), 21)
        self.assertTrue((values[:, 2] > 0.).all())
        with self.assertRaises(ValueError):
            p.solve([0], [[p.FULL]*21], [1.], 1)

    def test_sign_repair_and_overwrite(self):
        repeated = [0, 13, 6, 154]
        x, y = [[1], [1, 12]]+[repeated]*4, [5, 5]+[0]*4
        choices = np.zeros((21, 4), dtype=np.int32)
        choices[0, 3] = 1
        scores = np.ones((21, 3))
        scores[:, 1] = .5
        used, _ = p._repair(x, y, True, choices, scores)
        self.assertEqual(used, [0])
        model = [0, [0]*21, [1]*21]
        self.assertEqual(p.score(model, [0, 13, 7, 6, 154]), 0)
        model[1][0] = 1
        self.assertEqual(p.score(model, [0, 13, 7, 6, 154]), 6)

    def test_paid_and_shift(self):
        for n, mode in ((16, 'last'), (32, 'total')):
            x, y = fixture(76211, mode, n, True)
            result, s = p.fit(x, y)
            self.assertTrue(s['flag'])
            self.assertEqual(s['errors'], p.errors(result, x, y))
            self.assertTrue(s['search_complete'])
            self.assertFalse(s['fallback'])
            json.dumps(s, allow_nan=False)
        for shift in range(7):
            x = [[1], [1, 12]]
            y = [1, [1, 5, 6, 0, 4, 3, 2][shift]]
            model, stats = p.fit(x, y)
            self.assertEqual(model, [shift, [0]*21, [0]*21])
            self.assertEqual(stats['cost'], 0)


if __name__ == '__main__':
    unittest.main()
