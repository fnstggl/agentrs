"""Small independent witnesses for the relay synthesis and cold controls."""
import unittest
from collections import Counter
from itertools import product
from random import Random

from lab.relay import Bank, table
from lab.relay_control import library, universal
from lab.relay_grow import colorings, induced
from lab.worlds.relay import device, observe, portable, schedule


class RelaySynthesis(unittest.TestCase):
    def test_partitions_against_exhaustive(self):
        rng = Random(179)
        cases = [([], []), ([1], [1]), ([1, 2, 4], [2, 4, 1])]
        for _ in range(80):
            z, o = [0]*4, [0]*4
            for _ in range(rng.randrange(4, 19)):
                rng.choice([z, o])[rng.randrange(4)] |= 1 << rng.randrange(8)
            cases.append((z, o))
        for z, o in cases:
            # For a fixed outer context each color can imply only one output.
            expected = [m for m in range(0, 256, 2) if not any(
                (a & color) and (b & color)
                for a, b in zip(z, o) for color in (m, m ^ 255))]
            self.assertEqual(sorted(colorings(z, o)), expected, (z, o))

    def test_new_subgraphs_on_partial_observations(self):
        for i in range(3):
            for target in (portable(-47, i, False), device(-47, i, 'fork')):
                data = [(w, observe(target, w)) for w in schedule(-47, i)[:8]]
                found = induced(data, Counter())
                self.assertIn(target, found)
                for t, g in found.items():
                    self.assertEqual(table(g), t)
                    self.assertTrue(all(observe(t, w) == y for w, y in data))

    def test_frozen_erm(self):
        bank = Bank({0x96: 1})
        target = device(-48, 0, 'bridge')
        data = [(w, observe(target, w)) for w in schedule(-48, 0)]
        graph, info = library(bank, data)
        def error(g):
            truth = table(g)
            return sum(a != b for w, y in data for a, b in zip(observe(truth, w), y))
        losses = [error(bank.make(i, m)) for i in range(len(bank.triples))
                  for m in sorted(bank.frozen)]
        self.assertEqual(info['error'], min(losses))
        self.assertEqual(error(graph), min(losses))
        self.assertEqual(info['tied'], losses.count(min(losses)))

    def test_cold_decoder_on_complete_traces(self):
        for target in (device(-49, 0, 'fork'), device(-49, 1, 'bridge'),
                       portable(-49, 2, True)):
            data = [(w, observe(target, w)) for w in product(range(4), repeat=4)]
            g, info = universal(data)
            self.assertEqual(info['functions'], 1)
            self.assertEqual(table(g), target)
