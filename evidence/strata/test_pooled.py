"""Unrelated local fixtures for annealing and the analytic medoid calculation."""
from collections import Counter
import ctypes as ct
from random import Random
import unittest

if __package__:
    from . import pooled
else:
    import pooled


def _reading(spec, word):
    a, b, recovery = spec
    last = False
    y = 0
    for token in word:
        x, h = divmod(token, 12)
        hit = x < 16 and min(abs(a[x]-h), abs(b[x]-h)) <= 1
        y += int(hit and not (last and recovery))
        last = hit
    return y


def _synthetic(mode):
    rng = Random('own-bands/0')

    def walk():
        h = [rng.randrange(12)]
        for _ in range(15):
            h.append(max(0, min(11, h[-1] + rng.randrange(3) - 1)))
        return h

    spec = [walk(), walk(), mode]
    words = [[192]*32]
    for _ in range(7):
        words.append([t for _ in range(16) for t in (rng.randrange(192), 192)])
    words += [[rng.randrange(192) for _ in range(32)] for _ in range(24)]
    return [[w, _reading(spec, w)] for w in words]


def _integer_probability(p, q):
    """Count complete words by integer multiplicity, including run boundaries."""
    step = Counter((_reading(p, [t]), _reading(q, [t])) for t in range(192))
    mass = {(0, 0, 0): 1}
    for _ in range(48):
        nxt = Counter()
        for (a, b, d), c in mass.items():
            for (x, y), w in step.items():
                nxt[x, y, d + x*(1-a*p[2]) - y*(1-b*q[2])] += c*w
        mass = nxt
    return sum(c for (_, _, d), c in mass.items() if d == 0)/192**48


class TestPooled(unittest.TestCase):
    def check_bank(self, rows, fast=True):
        programs, weights, stats = pooled.bank(rows, fast)
        self.assertAlmostEqual(sum(weights), 1.)
        self.assertEqual(stats['retained'], len(programs))
        self.assertEqual(len(programs), len(weights))
        self.assertLessEqual(len(programs), 96 if fast else 256)
        self.assertEqual(stats['reach'] + stats['limits'], stats['populations'])
        self.assertEqual(stats['scored'], stats['particles'] + stats['changed'] + 2*stats['crossed'])
        self.assertEqual(stats['readings_scored'], 2*len(rows)*stats['scored'])
        self.assertEqual(stats['unresolved'], stats['minimum'] > 0)
        self.assertEqual(stats['unresolved'], stats['exact'] == 0)
        for p in programs:
            for path in p[:2]:
                self.assertEqual(len(path), 16)
                self.assertTrue(all(0 <= v < 12 for v in path))
                self.assertTrue(all(abs(a-b) <= 1 for a, b in zip(path, path[1:])))
            self.assertIn(p[2], (0, 1))
            self.assertEqual(sum((_reading(p, w)-y)**2 for w, y in rows), stats['minimum'])
        return programs, weights, stats

    def test_isolation(self):
        rows = _synthetic(0)[:8]
        self.assertEqual(rows, _synthetic(1)[:8])
        programs, weights, stats = self.check_bank(rows)
        self.assertAlmostEqual(stats['mode1_mass'], .5)
        for j in range(0, len(programs), 2):
            self.assertEqual(programs[j][:2], programs[j+1][:2])
            self.assertEqual([programs[j][2], programs[j+1][2]], [0, 1])
            self.assertEqual(weights[j], weights[j+1])
        self.assertEqual(pooled.bank(rows, True), (programs, weights, stats))

    def test_joint_fit(self):
        for mode in range(2):
            rows = _synthetic(mode)[:16]
            programs, _, stats = self.check_bank(rows)
            self.assertFalse(stats['unresolved'])
            result, selection = pooled.solve(rows, True)
            self.assertEqual(result, programs[selection['selected']])
            self.assertTrue(0 < selection['agreement'] <= 1 + 1e-12)
            self.assertEqual(selection['predictions'], len(programs)*(len(programs)-1)//2)
        full_rows = _synthetic(1)
        spec, full = pooled.solve(full_rows)
        self.assertTrue(all(_reading(spec, w) == y for w, y in full_rows))
        self.assertFalse(full['fast'])

    def test_repetitions_and_blanks(self):
        # This makes the response to a double pulse distinguish the modes.
        for y, mode in [(2, 0), (1, 1)]:
            rows = [[[0, 0]+[192]*30, y], [[0, 192, 0]+[192]*29, 2]]
            programs, _, stats = self.check_bank(rows)
            self.assertFalse(stats['unresolved'])
            self.assertTrue(all(p[2] == mode for p in programs))

    def test_no_exact_match(self):
        _, _, stats = self.check_bank([[[192]*32, 1]])
        self.assertEqual(stats['minimum'], 1)
        self.assertTrue(stats['unresolved'] and stats['capped'])

    def test_agreement(self):
        for m in range(2):
            for k in range(2):
                p = [[1]*16, [4]*16, m]
                for q in [[[7]*16, [10]*16, k], [[0]*16, [3]*16, k], [*p[:2], k]]:
                    raw = (ct.c_uint8*66)(*(v for a, b, mode in (p, q) for v in [*a, *b, mode]))
                    mass = (ct.c_double*2)(0., 1.)
                    score = (ct.c_double*2)()
                    signatures = ct.c_longlong()
                    pooled._native()[1](raw, mass, 2, score, ct.byref(signatures))
                    self.assertEqual(signatures.value, 1)
                    self.assertAlmostEqual(score[0], _integer_probability(p, q), 13)

    def test_shape(self):
        blank = [192]*32
        for rows in ([], [[blank, 33]], [[blank, False]], [[blank[:31], 0]],
                     [[[193]*32, 0]], [[[-1]*32, 0]], [[blank, 0]]*33):
            with self.assertRaises(ValueError):
                pooled.bank(rows, True)


if __name__ == '__main__':
    unittest.main()
