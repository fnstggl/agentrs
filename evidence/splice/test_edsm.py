"""Independent brute-force comparisons on terminal labels only."""

import itertools
import json
import random
import unittest
from unittest.mock import patch

if __package__:
    from . import edsm
else:
    import edsm


def endpoint(table, alphabet, word):
    x = 0
    for symbol in word:
        x = table[x * alphabet + symbol]
    return x


def consistent(table, alphabet, rows):
    labels = {}
    for word, bit in rows:
        x = endpoint(table, alphabet, word)
        if labels.setdefault(x, bit) != bit:
            return False
    return True


def brute(alphabet, rows, limit):
    for k in range(1, limit + 1):
        for t in itertools.product(range(k), repeat=k * alphabet):
            if consistent(t, alphabet, rows):
                return k


class TestMerging(unittest.TestCase):
    def compare(self, rows, limit):
        k = brute(2, rows, limit)
        result = edsm.fit(2, rows, limit)
        table = result['table']
        s = result['stats']
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertFalse(s['work_capped'])
        self.assertEqual(s['states'], k)
        self.assertEqual(s['excluded_through'], limit if k is None else k - 1)
        if k is None:
            self.assertIsNone(table)
            self.assertEqual(s['status'], 'infeasible')
        else:
            self.assertEqual(len(table), 2 * k)
            self.assertTrue(all(type(t) is int and 0 <= t < k for t in table))
            self.assertTrue(consistent(table, 2, rows))

    def test_all_two_event_partial_observations(self):
        # All 3^6 partial bit observations on words of lengths 1 and 2.
        words = [(0,), (1,), *itertools.product(range(2), repeat=2)]
        for labels in itertools.product((-1, 0, 1), repeat=6):
            self.compare([(w, b) for w, b in zip(words, labels) if b >= 0], 2)

    def test_repeated_calls(self):
        # Mixed positive/negative labels, long shared tails, contradictions at small k.
        rng = random.Random(4116)
        for _ in range(48):
            words = {tuple(rng.randrange(2) for _ in range(rng.randint(1, 9))) for _ in range(11)}
            self.compare([(w, rng.randrange(2)) for w in sorted(words)], 3)
        self.compare([([0] * i, int(i % 3 == 0)) for i in range(1, 33)], 3)

    def test_unlabelled_internal(self):
        # Every observed terminal is at depth four. The first symbol distinguishes
        # two histories for the same three-symbol continuation.
        rows = [(w, w[0] ^ w[3]) for w in itertools.product(range(2), repeat=4)]
        self.compare(rows, 3)
        out = edsm.fit(2, rows)
        self.assertTrue(consistent(out['table'], 2, rows))
        self.assertEqual(out, edsm.fit(2, rows[::-1]))
        self.assertEqual(set(out), {'table', 'stats'})

    def test_caps(self):
        rows = [([0], 0), ([0, 0], 1)]
        with patch.object(edsm, '_ALLOW', 1):
            result = edsm.fit(1, rows)
            self.assertIsNone(result['table'])
            self.assertEqual(result['stats']['status'], 'capped')
        with patch.object(edsm, '_POOL', 1):
            result = edsm.fit(1, rows)
            self.assertTrue(result['stats']['pool_capped'])
            self.assertTrue(consistent(result['table'], 1, rows))

    def test_contradictions_and_bad_input(self):
        self.assertEqual(edsm.fit(2, [([0], 0), ([0], 1)])['stats']['status'], 'contradiction')
        for word, bit in [([], 0), ([0] * 33, 1), ([-1], 0), ([2], 0), ([0], 2)]:
            with self.assertRaises(ValueError):
                edsm.fit(2, [(word, bit)])


if __name__ == '__main__':
    unittest.main()
