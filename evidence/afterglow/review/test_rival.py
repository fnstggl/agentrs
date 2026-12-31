"""Executable tests for the isolated-preset comparator."""
import json
import math
import random
import unittest

if __package__:
    from . import rival
    from .rival_fixtures import sample, predict, linearfit
else:
    import rival
    from rival_fixtures import sample, predict, linearfit


class Tests(unittest.TestCase):
    def test_mandatory(self):
        for m in range(4):
            model, _, _ = sample(8812, m)
            self.assertEqual(predict(model, rival.OPEN[0]), [0]*6)
            white = 40 if m < 2 else 2 * sum(model[1][0][5:])
            self.assertEqual(predict(model, rival.OPEN[1]), [0]*5+[white])

    def test_older_delay(self):
        row = list(range(5)) + [2]*5
        plain = [2, [row]*8, []]
        trail = [3, [row]*8, [4, 0, 1, 2, 3]]
        word = [33, 1, 2]
        self.assertEqual(predict(plain, word), [4, 2, 0])
        self.assertEqual(predict(trail, word), [4, 1, 1])
        self.assertEqual(predict(trail, [0, 0, 2]), [0, 0, 0])

    def test_unsuitable(self):
        x = rival.OPEN + [[k % 8 * 1024]*6 for k in range(14)]
        y = [[0.]*6 for _ in x]
        x[-1][-1] = 1024
        self.assertIsNone(rival.solve(x, y)[0])
        self.assertIsNone(rival.solve(rival.OPEN*8, y)[0])
        with self.assertRaises(ValueError):
            rival.solve(x, y[:-1])
        bad = [r[:] for r in y]
        bad[0][1] = math.nan
        with self.assertRaises(ValueError):
            rival.solve(x, bad)

    def test_control_replay(self):
        model, g, b = sample(17040, 1)
        seen = []

        def ask(w):
            seen.append(w)
            return [g*z+b for z in predict(model, w)]

        d = rival.buyer(ask)
        self.assertEqual(seen, d['x'])
        self.assertEqual(d, rival.buyer(ask))
        for cap in (16, 32):
            x, y = d['x'][:cap], d['y'][:cap]
            got, cost = rival.solve(x, y)
            self.assertEqual(got, model)
            self.assertAlmostEqual(cost['static_sse'], 0., places=6)
            self.assertEqual(cost['static_profiles'], 120)
        for i, u in enumerate(d['events']):
            self.assertEqual(u['before'], rival._hash([d['x'][:i], d['y'][:i], d['x'][i]]))
            self.assertEqual(len(u['forecast']), 6)

    def test_projection_sse(self):
        truth, gain, off = sample(16604, 3)
        noise = random.Random(3160000+16604)
        def ask(w):
            return [z*gain+off+noise.gauss(0, .8) for z in predict(truth, w)]
        d = rival.buyer(ask)
        x, y = d['x'], d['y']
        self.assertEqual(len(x), 32)
        self.assertTrue(all(len(set(v//1024 for v in w)) == 1 for w in x))
        model, log = rival.solve(x, y)
        self.assertEqual((model, log), rival.solve(x, y))
        json.dumps([d, model, log], allow_nan=False)
        self.assertEqual(log['joined_rows'], 1024*sum(log['widths']))
        self.assertGreaterEqual(log['refined'], log['medoid'])
        self.assertEqual(log['local_contexts'], 29160*5*8)
        self.assertEqual(log['trimmed_rows'], 29160*8-sum(log['widths']))
        a, b = linearfit(model, x, y)
        exact = sum((a*z+b-v)**2 for t, u in zip(x, y)
                    for z, v in zip(predict(model, t), u))
        self.assertAlmostEqual(log['output_sse'], exact, places=6)
        self.assertEqual(model, truth)
