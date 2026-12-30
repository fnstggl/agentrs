from itertools import product
import json
from random import Random
import unittest
import numpy as np

if __package__:
    from . import soft
    from .soft_fixtures import make
else:
    import soft
    from soft_fixtures import make


def checks():
    # Two three-column walks with the actual clipping multiplicities.
    walks = []
    for start, dx, dy in product(range(12), (-1, 0, 1), (-1, 0, 1)):
        middle = max(0, min(11, start+dx))
        walks.append((start, middle, max(0, min(11, middle+dy))))
    p = np.array(walks)
    miss = (np.abs(np.arange(12)-p[:, :, None]) > 1).reshape(len(p), -1)
    return (miss[:, None] & miss[None, :]).reshape(-1, 36).astype(float)


class Soft(unittest.TestCase):
    def test_exact_gaussian_inputs(self):
        data = checks()
        c = np.column_stack((1-data, np.zeros(len(data))))
        rng = Random(174801)
        rows = [[[192]*32, 0], [[0]*32, 0], [[35, 1, 2, 2, 35, 192, 4, 4]*4, 0]]
        rows += [[[rng.randrange(36) for j in range(32)], 0] for _ in range(4)]
        links, bias, w, _, _ = soft.atoms(rows)
        means, cov = soft.moments(links, soft.bridge(links), {})
        for mode in (0, 1):
            totals = []
            for q, _ in rows:
                x = c[:, [36 if t == 192 else t for t in q]]
                if mode:
                    x = x * (1-np.column_stack((np.zeros(len(c)), x[:, :-1])))
                totals.append(x.sum(1))
            truth = np.asarray(totals)
            np.testing.assert_allclose(bias[mode]+w[mode]@means, truth.mean(1), atol=1e-11)
            np.testing.assert_allclose(w[mode]@cov@w[mode].T, np.cov(truth, bias=True), atol=1e-10)

    def test_exact_tilted_moments(self):
        m = checks()
        field = np.zeros(192)
        field[:36] = np.linspace(-.43, .21, 36)
        w = np.exp(m@field[:36])
        w /= w.sum()
        mean, joint, entropy = soft.integrate(field)
        np.testing.assert_allclose(mean[:36], w@m, atol=2.e-12)
        np.testing.assert_allclose(joint[:36, :36], (m.T*w)@m, atol=2.e-12)
        np.testing.assert_allclose(joint.diagonal(), mean, atol=1.e-13)
        self.assertAlmostEqual(entropy, w@np.log(w*len(w)), places=11)
        self.assertAlmostEqual(soft.integrate(np.zeros(192))[2], 0., places=12)

    def test_d01_boundary_and_banks(self):
        rng = np.random.default_rng(3160)
        for n in ((193,), (193, 193)):
            x = rng.random(n)
            x[..., -1] = 0.
            x[..., 0] = 1.
            x[..., 1] = .5
            spec = soft.pack(x)
            p = soft.build(spec)
            vm = type(p).load(p.dump())
            self.assertEqual(vm.run([0]*64)[-1], 64)
            self.assertEqual(soft.predict(spec, [1]), 1)
            self.assertEqual(soft.predict(spec, [192]*32), 0)
            for q in [[64, 65, 129, 130, 191, 192, 0, 11]*4, rng.integers(193, size=48).tolist()]:
                expected = soft.batch(spec, [q[:j]+[192]*(len(q)-j)
                                              for j in range(1, len(q)+1)]).tolist()
                self.assertEqual(vm.run(q), expected)

    def test_normalized_fits(self):
        for mode in (0, 1):
            rows, tests, _ = make(1, 16, mode)
            spec, stats = soft.solve(rows)
            self.assertEqual(stats['mode'], mode)
            self.assertLessEqual(stats['iterations'], stats['limit'])
            self.assertEqual(stats['quantized_entries'], 193**(1+mode))
            self.assertEqual(json.loads(json.dumps([spec, stats], allow_nan=False)), [spec, stats])
            p = soft.build(spec)
            self.assertEqual(soft.batch(spec, tests[:8]).tolist(), [p.run(q)[-1] for q in tests[:8]])
            self.assertEqual(stats['paid_misses'], sum(soft.predict(spec, x) != y for x, y in rows))

    def test_ambiguity_and_validation(self):
        spec, stats = soft.solve([[[192]*32, 0]])
        self.assertAlmostEqual(*stats['scores'])
        self.assertEqual(stats['mode'], 1)
        for word in ([], [193], [-1], [4]*65):
            with self.assertRaises(ValueError):
                soft.predict(spec, word)
        for bad in ([], [[[192]*31, 0]], [[[192]*32, True]], [[[193]*32, 0]]):
            with self.assertRaises(ValueError):
                soft.solve(bad)
        with self.assertRaises(ValueError):
            soft.build(dict(spec, scale=300))


if __name__ == '__main__':
    unittest.main()
