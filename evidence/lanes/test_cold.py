"""Self-contained numerical fixtures for the threshold-set challenger."""
import unittest
from random import Random

from lab.graph import Program
from lanes.compile import encode

if __package__:
    from . import cold
else:
    import cold


def fixtures(index, memory, zero_before=False):
    """Draw an unrelated law and collect 32 synthetic paid replies."""
    rng = Random('lane-cold-fixture/' + str(index))
    stages = []
    for _ in range(4):
        p = rng.sample(range(8), 8)
        stages.append([[a, b, False] for a, b in zip(p[::2], p[1::2])])
    if memory:
        for i in rng.sample(range(4), 2):
            stages[-1][i][2] = True

    def run(waves):
        lag = {}
        for wave in waves:
            out = list(wave)
            for stage in stages:
                for a, b, delayed in stage:
                    flag = out[a] > out[b]
                    if delayed:
                        flag, lag[a] = lag.get(a, False), flag
                    if flag:
                        out[a], out[b] = out[b], out[a]
        return out

    rng = Random('lane-cold-inputs/' + str(index))
    rows = []
    for i in range(32):
        x, y = rng.sample(range(8), 8), rng.sample(range(8), 8)
        if i == 0:
            x = y = [0]*8
        elif i < 8:
            x = y[:]
        elif zero_before and i < 16:
            x = [0]*8
        rows.append([x, y, run([x, y])])
    return rows, run


class TestCompletion(unittest.TestCase):
    def test_functions(self):
        funcs, _, _, mates = cold._dictionary()
        self.assertEqual((len(funcs), len(mates)), (2876, 1052))
        # Three-way majority belongs to the completion class but
        # has no compatible partner in the local complexity relation.
        majority = cold._pack((cold.RANKS[:, :3] > 0).sum(axis=1) >= 2)
        self.assertIn(majority, funcs)
        self.assertNotIn(majority, mates)

    def test_static_and_delayed(self):
        for memory, zero_before, cap in [(False, False, 16), (True, False, 16), (True, True, 32)]:
            rows, law = fixtures(0, memory, zero_before)
            spec, stats = cold.solve(rows[:cap])
            self.assertFalse(stats['empty'] or stats['capped'] or stats['original'])
            self.assertEqual(stats['complexity'], 0)
            self.assertEqual(len(spec['lag']), 2*memory)
            graph = Program.load(cold.build(spec).dump())
            self.assertLessEqual(len(graph.ops), 183)
            self.assertLessEqual(len(graph.initial), 9)
            charge = len(graph.ops) + sum(len(op[2]) for op in graph.ops if op[0] == 'gather')
            self.assertLessEqual(charge, 15158)
            table = spec['table']
            for mask in range(256):
                self.assertEqual(table[mask].bit_count(), mask.bit_count())
                for i in range(8):
                    self.assertEqual(table[mask] & ~table[mask | 1 << i], 0)
            for previous, current, reply in rows[:cap]:
                self.assertEqual(cold.predict(spec, [previous, current]), reply)
                self.assertEqual(graph.run(encode([previous, current]))[-8:], reply)
            rng = Random('cold-test-ties')
            for n in (2, 3, 4):
                seq = [[rng.randrange(8) for _ in range(8)] for _ in range(n)]
                result = cold.predict(spec, seq)
                self.assertEqual(graph.run(encode(seq))[-8:], result)
                self.assertEqual(sorted(result), sorted(seq[-1]))
                if memory and zero_before:
                    self.assertEqual(result, law(seq))

    def test_strict_previous_comparison(self):
        spec = dict(table=list(range(256)), lag=[[0, 1], [6, 7]])
        graph = cold.build(spec)
        tie, descending = [0]*8, list(range(7, -1, -1))
        swapped = [6, 7, 5, 4, 3, 2, 0, 1]
        for seq, expected in [([descending, descending], swapped),
                              ([tie, descending], descending),
                              ([descending, tie, descending], descending),
                              ([descending, descending, tie, descending], descending)]:
            self.assertEqual(cold.predict(spec, seq), expected)
            self.assertEqual(graph.run(encode(seq))[-8:], expected)

    def test_repeat_ambiguity(self):
        rows, _ = fixtures(0, True)
        other, _ = fixtures(0, False)
        self.assertEqual(rows[:8], other[:8])
        spec, stats = cold.solve(rows[:8])
        self.assertTrue(stats['repeat_only'])
        self.assertEqual(spec['lag'], [])
        self.assertFalse(stats['empty'])
        self.assertTrue(all(cold.predict(spec, [p, c]) == y for p, c, y in rows[:8]))

    def test_fallback(self):
        zero, down = [0]*8, list(range(7, -1, -1))
        old = [6, 7, 4, 5, 2, 3, 0, 1]
        original, direct = cold.solve([[zero, down, old]])
        self.assertTrue(direct['original'])
        self.assertFalse(direct['empty'] or direct['capped'])
        inconsistent = [[down, down, old], [down, down, down]]
        fallback, stats = cold.solve(inconsistent)
        self.assertTrue(stats['empty'])
        self.assertFalse(stats['capped'])
        self.assertEqual(fallback, original)
        for invalid in [[], [[zero, down, zero]], [[zero, down, down]]*33,
                        [[[8]*8, down, down]], [[zero, down[:-1], old]]]:
            with self.assertRaises(ValueError):
                cold.solve(invalid)


if __name__ == '__main__':
    unittest.main()
