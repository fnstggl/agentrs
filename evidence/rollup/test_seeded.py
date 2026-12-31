"""Parity of the frozen search and audit of external proposal replacement."""
from pathlib import Path
import json
import unittest
import numpy as np

if __package__:
    from . import search, seeded
    from .test_search import sample, synthetic, execute
else:
    import search, seeded
    from test_search import sample, synthetic, execute


class SeededTests(unittest.TestCase):
    def test_controller_parity(self):
        root = Path(__file__).resolve().parent

        def loops(file):
            source = (root/file).read_text()
            start = source.index('    void evolve() {')
            stop = source.index('\n};\n}', start)
            return [s for s in source[start:stop].splitlines() if not s.endswith('// injection hook')]

        self.assertEqual(loops('search.cpp'), loops('seeded.cpp'))

    def test_empty_parity(self):
        for n, target in ((2, 0), (16, synthetic(318335, True)),
                          (32, synthetic(183294, False)), (7, 5)):
            x = sample(322095+n, n)
            y = execute(target, x)
            before = search.fit(x, y)
            chosen, info = seeded.fit(x, y, [])
            self.assertEqual(info.pop('injected'), 0)
            p = info.pop('provenance')
            self.assertFalse(p['final_is_seed'])
            self.assertEqual((chosen, info), before)

    def test_signed_costs_and_admission(self):
        x = sample(52853, 16)
        target = synthetic(183295, True)
        y = -execute(target, x)
        proposals = [target, target, 0, 1, ['lag', 2], ['max', ['delta', 2], ['min3', 3]],
                     ['sub', 2, ['sum3', 1]], synthetic(2340, False)]
        answer, info = seeded.fit(x.tolist(), y.tolist(), proposals)
        p = info['provenance']
        count = info['restarts']
        self.assertGreaterEqual(count, 2)
        self.assertEqual(info['attempts'], info['evaluations']+info['duplicates']+info['rejected'])
        sources = ['enumerated', 'merged', 'random', 'mutated', 'crossed', 'local', 'replaced', 'injected']
        self.assertEqual(info['attempts'], sum(info[k] for k in sources))
        self.assertEqual(info['injected'], len(proposals)*count)
        self.assertEqual(info['injected'], p['evaluations']+p['duplicates']+p['rejected'])
        self.assertEqual(p['admitted']+p['pruned'], p['new_scored'])
        self.assertGreaterEqual(p['duplicates'], count)
        self.assertEqual(p['exact'], [0])
        self.assertIn(0, p['exact_admitted'])
        self.assertIn(0, p['archive_indices'])
        self.assertEqual(p['winner_index'], proposals.index(answer) if answer in proposals else None)
        self.assertEqual(p['final_is_seed'], answer in proposals)
        for t, sign, cost in zip(proposals, p['signs'], p['costs'], strict=True):
            pred = execute(t, x)
            plus, minus = np.abs(y-pred).sum(), np.abs(y+pred).sum()
            self.assertEqual(cost, min(plus, minus))
            self.assertEqual(sign, 1 if plus <= minus else -1)
        self.assertEqual(info['costs'][0], 0)
        json.dumps(info, allow_nan=False)

    def test_full_list_and_no_restart(self):
        target = synthetic(183295, True)
        x = sample(839652, 9)
        proposals = [target]*1024
        _, info = seeded.fit(x, execute(target, x), proposals, 2)
        p = info['provenance']
        self.assertEqual(p['unique'], 1)
        self.assertEqual(p['duplicates'], 1023*info['restarts'])
        self.assertEqual(p['evaluations'], info['restarts'])
        chosen, info = seeded.fit(x, x[:, :, 4], [0, 4, 4, target])
        self.assertEqual((chosen, info['restarts'], info['injected']), (4, 0, 0))
        p = info['provenance']
        self.assertTrue(p['final_is_seed'])
        self.assertEqual(p['winner_index'], 1)
        self.assertEqual(p['admitted'], 0)
        self.assertIsNone(p['costs'][3])

    def test_validation(self):
        x = sample(822, 9)
        y = x[:, :, 0]
        many = 0
        for _ in range(7):
            many = ['add', 1, many]
        circular = ['min3']
        circular.append(circular)
        for invalid in (None, 'x', [0]*1025, [6], [-1], [True], [3.0], [many], [circular],
                        [['min3', ['min3', ['lag', 1]]]], [['add', 1]], [['sum3', 1, 2]],
                        [['unknown', 2]], [[]]):
            with self.assertRaises(ValueError):
                seeded.fit(x, y, invalid)
        with self.assertRaises(ValueError):
            seeded.fit(x, y, [], 11)
