from unittest import TestCase
from itertools import combinations_with_replacement
import numpy as np
from lab.exchange import (joint_table, compile_edit, choose, effect, features,
                          continuous, MOVES, SCALE, CUT)
from lab.linkage import compile_match, evaluate, LEVELS, llr, signals
from .source import systems, goals, port


def rewire(spec, move):
    k, p, q = spec
    a, b, flags = MOVES[move]
    p, q = list(p), list(q)
    if flags & 1:
        p[a], p[b] = p[b], p[a]
    if flags & 2:
        q[a], q[b] = q[b], q[a]
    return k, p, q


class LocalEvidence(TestCase):
    def test_ratios_and_paid_scope(self):
        for case in systems(920052).values():
            spec = case[:3]
            rows, submit, tape = port(case, 920052)
            for j in range(32):
                submit(j)
            z, a, b = effect(spec, rows)
            np.testing.assert_allclose(z, llr(spec, rows), atol=1.e-10)
            f, r = features(spec, rows, tape[:16])
            def log_density(rule):
                s = llr(rule, rows)
                linked = [i for i, v in tape[2:16] if v != tape[1][1]]
                return s[linked].sum()+np.logaddexp(0., s[16:]).sum()
            value = log_density(spec)
            for ix in range(len(r)):
                rule = rewire(spec, ix)
                np.testing.assert_allclose(z+a[ix]+b[ix], llr(rule, rows), atol=1.e-10)
                self.assertAlmostEqual(r[ix], log_density(rule)-value, places=9)
            mirror = [(i, 1-v) for i, v in tape[:16]]
            np.testing.assert_array_equal(features(spec, rows, mirror)[0], f)

    def test_score_and_limits(self):
        for law, counts in LEVELS.items():
            z = np.log1p(24/np.array(counts))
            for order in combinations_with_replacement(range(5), 9):
                hist = np.bincount(order, minlength=5)[:4]
                self.assertEqual(hist@z >= 9*np.log(2.5), hist@np.rint(z*SCALE) >= CUT)
            spec = systems(920054)[law][:3]
            rows = np.asarray(goals((*spec, 0), 920054)[0])
            self.assertEqual(compile_edit(spec, []).dump(), compile_match(spec).dump())
            for bits in (1, 2, 3)[:3 if spec[2] else 1]:
                choices = [(MOVES.index((i, i+1, bits)), i+10) for i in (0, 2, 4, 6)]
                v = compile_edit(spec, choices)
                self.assertLessEqual(len(v.ops), 256)
                expected = continuous(spec, choices, rows)
                actual = evaluate(v.dump(), rows)
                # Four paired contributions and one solitary, each rounded once.
                self.assertTrue(np.all(np.abs(expected[actual != (expected >= 0)]) <= 3.01/SCALE))
                moved = rewire(spec, choices[0][0])
                single = compile_edit(spec, [(choices[0][0], 32)])
                np.testing.assert_allclose(continuous(spec, [(choices[0][0], 32)], rows),
                                           llr(moved, rows), atol=1.e-10)
                self.assertLessEqual(len(single.ops), 256)

    def test_conflict(self):
        pivot = systems(920027)['peak'][:3]
        with self.assertRaises(ValueError):
            compile_edit(pivot, [(0, 4), (1, 11)])
        self.assertEqual(choose(np.full(108, -10.)), [])
        seen = set()
        for ix, mass in choose(np.zeros(108)):
            self.assertEqual(mass, 16)
            self.assertFalse(seen.intersection(MOVES[ix][:2]))
            seen.update(MOVES[ix][:2])
        self.assertEqual(len(seen), 8)
