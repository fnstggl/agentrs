import unittest
from itertools import product
from unittest.mock import patch

from lab.export import compile_table
from lab.stream_verify import audit, _fit, _score


class Audit(unittest.TestCase):
    def setUp(self):
        # Each symbol 3 toggles the state. Only the last 16 records show it.
        self.table = [[0, 0, 0, 1], [1, 1, 1, 0]]
        self.truth = dict(graph=self.table, labels=[1, 2])
        self.prefix = [(0,) * 6] * 8
        patcher = patch('lab.stream_verify._host', return_value=(self.prefix, self.truth))
        patcher.start()
        self.addCleanup(patcher.stop)
        early = [[[0] * n, [1] * (n + 1)] for n in [6] * 8 + [10] * 8]
        late = [[[3] * 12, [1, 2] * 6 + [1]] for _ in range(16)]
        self.row = dict(seed=0, kind='test', data=early + late,
            graphs=dict(live=self.table, restored=self.table,
                        cut=[[0, 0, 0, 0], [1, 1, 1, 0]]),
            edge=[0, 3, 1, 0], late=dict(cold=self.table),
            programs={'16': compile_table(self.table, [1, 0]).dump(),
                      '32': compile_table(self.table, [1, 2]).dump()})

    def test_clean_and_refit(self):
        score = audit(self.row)
        self.assertEqual(score, audit(self.row, clean=False))
        self.assertEqual(score['live']['32'], [1., True])
        self.assertEqual(score['restored'], score['live'])
        self.assertFalse(score['live']['16'][1])
        self.assertLess(score['cut']['32'][0], 1.)
        self.assertEqual(score['cold'], {'32': [1., True]})
        self.assertEqual(_fit(self.table, [([3], [0, 3]), ([3], [1, 1])]), [0, 1])

    def test_count_vs_enumeration(self):
        seq = product(range(4), repeat=5)
        correct = sum(w.count(3) % 2 == 0 for w in seq)
        self.assertEqual(_score([[0] * 4], [1], self.truth, 5), [correct / 1024, False])

    def test_terminal_is_not_equivalence(self):
        even = dict(graph=[[1] * 4, [0] * 4], labels=[0, 1])
        self.assertEqual(_score([[0] * 4], [0], even), [1., False])

    def test_reject_bad_trace(self):
        self.row['data'][31][1][2] = 3
        self.assertRaises(ValueError, audit, self.row, False)

    def test_reject_spurious_cut(self):
        self.row['graphs']['cut'][1][2] = 0
        self.assertRaises(ValueError, audit, self.row, False)

    def test_reject_stale_readout(self):
        self.row['programs']['32'] = self.row['programs']['16']
        self.assertRaises(ValueError, audit, self.row, False)

    def test_reject_changed_unvisited_edge(self):
        self.row['programs']['16'] = compile_table([[0, 0, 0, 1], [1, 0, 1, 0]], [1, 0]).dump()
        self.assertRaises(ValueError, audit, self.row, False)

    def test_reject_overwritten_arm(self):
        self.row['late']['live'] = self.table
        self.assertRaises(ValueError, audit, self.row, False)


class StreamFixture(unittest.TestCase):
    def test_real_host(self):
        from lab.worlds.stream_edit import device, commissioning
        from random import Random
        seed = 27
        rng = Random(seed)
        initial = list(map(list, commissioning(seed)))
        words = initial + [[rng.randrange(4) for _ in range(m)] for m in [10] * 8 + [12] * 16]
        for kind in ('keep', 'relabel', 'escape', 'nest'):
            source, target = device(seed, kind)
            table = source['graph']
            run = compile_table(target['graph'], target['labels']).run
            data = [[w, run(w + [0])] for w in words]
            row = dict(seed=seed, kind=kind, data=data,
                       graphs=dict(live=table, cut=table, restored=table), edge=None,
                       programs={str(n): compile_table(table, _fit(table, data[:n])).dump()
                                 for n in (16, 32)})
            results = audit(row, clean=False)
            self.assertEqual(results['live']['16'][1], kind in ('keep', 'relabel'))
