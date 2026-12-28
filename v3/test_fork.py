"""Illustrative harness tests only. No research claims."""
import unittest
import fork


class Example:
    def start(self, xy, seed):
        return bytes([sum(y for _, y in xy)]), 8
    def predict(self, state, x):
        return state, 1
    def update(self, state, prediction, xy, allow_structure):
        assert prediction == state
        return bytes([state[0] + sum(y for _, y in xy)]), 7


class Tests(unittest.TestCase):
    def trial(self, learner, rows=None, cap=33):
        data = [(i, i, int(i >= 8)) for i in range(32)] if rows is None else rows
        return fork.run(learner, data, seed=9, query_ids=[99],
                        grade=lambda s: (24 - s[0], 1), cap=cap)

    def test_matched(self):
        a = self.trial(Example())
        self.assertEqual(a["active32"]["loss"], 0)
        self.assertEqual(a["replay32"]["loss"], 24)
        self.assertEqual(a["active32"]["start"], a["noedit32"]["start"])
        self.assertEqual(a["active32"]["cost"], a["replay32"]["cost"])
        self.assertEqual(a["replay32"]["distinct"], 8)
        self.assertEqual([r["distinct"] for r in a["active32"]["trace"]], [16, 24, 32])

    def test_future_permutation(self):
        a = self.trial(Example())
        b = self.trial(Example(), [(i, i, int(8 <= i < 24)) for i in range(32)])
        x, y = [p["active32"]["trace"] for p in (a, b)]
        self.assertEqual(x[:2], y[:2])
        self.assertEqual(x[2]["forecast"], y[2]["forecast"])
        self.assertNotEqual(x[2]["after"], y[2]["after"])

    def test_leak_and_budget(self):
        with self.assertRaises(ValueError):
            self.trial(Example(), [(i, i, 1) for i in range(68, 100)])
        with self.assertRaises(ValueError):
            self.trial(Example(), cap=32)

    def test_untracked_counter(self):
        class Bad(Example):
            count = 0
            def predict(self, state, x):
                self.count += 1
                return state, 1 + self.count
        with self.assertRaisesRegex(ValueError, "replay diverged"):
            self.trial(Bad(), cap=1000)
