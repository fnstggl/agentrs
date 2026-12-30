"""Synthetic checks for conditional count synthesis."""
import json
from math import fsum, log2
import unittest

import numpy as np

if __package__:
    from . import probe, probe_fixtures
else:
    import probe
    import probe_fixtures


def flat(x, mode):
    return [[x]*16, [x]*16, mode]


def read(spec, word):
    a, b, recovery = spec
    total = 0
    prev = False
    for token in word:
        col, row = divmod(token, 12)
        hit = col < 16 and (abs(a[col]-row) <= 1 or abs(b[col]-row) <= 1)
        total += int(hit and not (recovery and prev))
        prev = hit
    return total


class ProbeTests(unittest.TestCase):
    def test_all_binary_traces(self):
        # Every bit trace designates one hit or miss per symbol. Keep the
        # exact number of prefixes corresponding to each sufficient state.
        states = {(0, 0, 0): 1}
        for _ in range(32):
            nxt = {}
            for (prev, points, runs), ways in states.items():
                for hit in range(2):
                    key = (hit, points+hit, runs+hit*(1-prev))
                    nxt[key] = nxt.get(key, 0)+ways
            states = nxt
        self.assertEqual(sum(states.values()), 1 << 32)
        self.assertEqual({dose for _,dose,_ in states}, set(range(33)))
        self.assertEqual({runs for _,_,runs in states}, set(range(17)))
        self.assertTrue(all(runs <= min(count, 33-count) for _,count,runs in states))
        self.assertEqual(read(flat(1, 0), [1]*32), 32)
        self.assertEqual(read(flat(1, 1), [1]*32), 1)
        self.assertEqual(read(flat(1, 1), [1,192]*16), 16)
        for spec, word, value in [(flat(1,0), [1]*32, 32),
                                  (flat(1,1), [1]*32, 1),
                                  (flat(1,1), [1,192]*16, 16)]:
            ans, st = probe.propose([spec], [3], [word])
            self.assertEqual(ans, word)
            self.assertEqual(st["expected"][value], 1.)

    def test_bounds(self):
        x, r = probe._upper([.01]*100, [0]*100)
        self.assertAlmostEqual(r, 0)
        self.assertAlmostEqual(x, -32*.03*log2(.03)-.04*log2(.04))
        x, r = probe._upper([1/34]*34, [1]*34)
        self.assertAlmostEqual(r, 1)
        self.assertAlmostEqual(x, log2(17))
        x, r = probe._upper([1/128]*128, [0]*16+[1]*112)
        self.assertAlmostEqual(r, .875)
        self.assertAlmostEqual(x, -.875*log2(.875/17)-.125*log2(.125/16))
        x, r = probe._upper([.5]+[1/128]*64, [1]*65)
        self.assertAlmostEqual(x, 3.)   # half in one bin, half spread over sixteen
        x, r = probe._upper([.5, .25, .25], [0,1,1])
        self.assertAlmostEqual(x, 1.5)

    def test_singleton_and_zero_weight(self):
        blank = [192]*32
        plan = [7]*32
        for offers, start in (([], blank), ([plan, blank], plan)):
            for weights in ([0,3,0], [0.,1.e-320,0.], [0,1.e308,1.e308]):
                word, st = probe.propose([flat(2,0), flat(7,1), flat(7,1)],
                                         weights, offers)
                self.assertEqual(word, start)
                self.assertEqual(st["atoms"], 1)
                self.assertEqual(st["entropy"], 0.)
                self.assertEqual(st["separation"], 0.)
                self.assertEqual(st["upper"], 0.)
                self.assertEqual(st["generated"], 0)
                self.assertEqual(st["expected"][int(bool(offers))], 1.)
                self.assertEqual(st["menu_pick"], 0 if offers else -1)
                json.dumps(st, allow_nan=False)

    def test_twins(self):
        bank = [flat(3,0), flat(3,1)]
        for offers in ([[]], [[192]*32], [[3,192]*16]):
            menu = [] if offers == [[]] else offers
            word, stats = probe.propose(bank, [1,2], menu)
            dose, recovery = [read(g, word) for g in bank]
            self.assertGreater(dose, recovery)
            self.assertAlmostEqual(stats["expected"][dose], 1/3)
            self.assertAlmostEqual(stats["expected"][recovery], 2/3)
            self.assertAlmostEqual(stats["entropy"], stats["upper"])
            self.assertEqual(stats["reached_upper"], 1)

    def test_aliases_and_roundoff(self):
        a, b = flat(3,0)[0], flat(5,0)[0]
        bank = [[a,b,0], [b,a,0], [b,a,1], flat(9,1)]
        m = [.1, .2, .4, .3]
        menu = [[192]*32]
        ans, st = probe.propose(bank, m, menu)
        self.assertEqual(st["atoms"], 3)
        self.assertAlmostEqual(fsum(st["expected"]), 1.)
        self.assertAlmostEqual(st["recovery_mass"], .7)
        self.assertAlmostEqual(st["entropy"], st["upper"])
        self.assertEqual((ans, st), probe.propose(bank[::-1], m[::-1], menu))
        self.assertEqual((ans, st), probe.propose(bank, m, menu))
        ans, st = probe.propose([bank[1]]*289+[bank[2]], [1]*289+[1.e-290], menu)
        self.assertEqual(st["atoms"], 2)
        self.assertAlmostEqual(fsum(st["expected"]), 1.)
        self.assertGreaterEqual(st["entropy"], 0.)
        json.dumps(st, allow_nan=False)

    def test_menu_comparison(self):
        for kind in ("mixed", "recovery", "weighted", "local"):
            bank, w, _, offers = probe_fixtures.make(kind, 27, 339)
            ans, st = probe.propose(bank, w, offers)
            self.assertEqual(len(ans), 32)
            self.assertTrue(all(type(t) is int and 0 <= t <= 192 for t in ans))
            self.assertEqual(st["menu"], 482)
            self.assertLessEqual(st["generated"], st["limit"])
            self.assertEqual(st["evaluated"], (st["generated"]+st["full_words"])*st["atoms"])
            scores = []
            for word in offers + [ans]:
                hist = np.bincount([read(g, word) for g in bank], weights=w, minlength=33)
                scores.append(-fsum(p*log2(p) for p in hist if p))
            self.assertAlmostEqual(max(scores[:-1]), st["menu_entropy"], places=10)
            self.assertAlmostEqual(scores[-1], st["entropy"], places=10)
            np.testing.assert_allclose(hist, st["expected"], atol=1e-13)
            self.assertGreater(scores[-1], max(scores[:-1])+1.e-6)
            if kind == "recovery":
                self.assertEqual(st["expected"][17:], [0.]*16)
                self.assertLessEqual(st["upper"], log2(17))

    def test_bad_input(self):
        g = flat(3,1)
        for args in (([], [], []), ([g], [], []), ([g], [0], []),
                     ([g], [-1], []), ([g], [float("nan")], []),
                     ([g], [1], [[0]*31]), ([g], [1], [[193]*32]),
                     ([g], [1], [[-1]*32]), ([g], [1], [[1.5]*32]),
                     ([flat(4,2)], [1], []), ([flat(12,0)], [1], []),
                     ([[[4]*15+[7], [0]*16, 0]], [1], [])):
            with self.assertRaises(ValueError):
                probe.propose(*args)


if __name__ == "__main__":
    unittest.main()
