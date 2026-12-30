import json
import unittest

from lab.relay_verify import fit, truth, verify


def fixture():
    # The previous symbol's high bit XOR both bits of the current symbol.
    lut = [int((before >= 2) ^ (now in (1, 2)))
           for before in range(4) for now in range(4)]
    return json.dumps(dict(initial=[0], out=4, nodes=[
        ['read', 0], ['input'], ['affine', 0, 4, 0], ['combine', 2, 1],
        ['gather', 3, lut], ['write', 0, 1]]))


class IndependentRelay(unittest.TestCase):
    graph = [0x96, 3, 1, 0]
    data = [([3, 0, 1, 2, 3, 2], [0, 1, 1, 1, 1, 0]), ([0], [0])]

    def test_tables(self):
        self.assertEqual(truth(0), int('aa' * 32, 16))
        self.assertEqual(truth([240, 7, 6, 5]), ((1 << 128) - 1) << 128)
        self.assertEqual(truth([204, 7, 6, 5]), truth(6))
        self.assertEqual(truth([170, 7, 6, 5]), truth(5))
        self.assertEqual(truth([128, [240, 4, 0, 2], 6, 2]), truth(4) & truth(6) & truth(2))

    def test_fit(self):
        self.assertEqual(fit(self.graph, self.data), [0, 1])
        self.assertEqual(fit(0, [([1, 1], [0, 1])]), [0, 0])
        self.assertEqual(fit(0, [([1, 1, 1], [0, 1, 1])]), [0, 1])
        self.assertEqual(fit(2, [([1], [1]), ([0], [1])]), [1, 0])

    def test_fresh(self):
        mask = truth(self.graph)
        self.assertEqual(verify(self.graph, self.data, fixture(), mask), 1.)
        self.assertEqual(verify(self.graph, self.data, fixture(), mask ^ 1, clean=True), 255/256)
        # Disagree at a transition never visited during fitting.
        wrong = json.loads(fixture())
        wrong['nodes'][4][2][15] ^= 1
        with self.assertRaisesRegex(ValueError, "export mismatch"):
            verify(self.graph, self.data, json.dumps(wrong), mask)
        with self.assertRaisesRegex(ValueError, "export mismatch"):
            verify(self.graph, self.data, fixture().replace('[0]', '[3]'), mask)

    def test_invalid(self):
        for invalid in (-1, 8, True, [512, 0, 1, 2], [7, 0, 1], [7, 0, 1, -1]):
            with self.assertRaises(ValueError):
                truth(invalid)
        for data in [([0], []), ([1], [2]), ([-1], [0]), ([4], [0])]:
            with self.assertRaises(ValueError):
                fit(0, [data])

    def test_audit(self):
        from copy import deepcopy
        from lab.relay_verify import audit
        data = self.data * 16
        graph = [0x96, [240, 3, 5, 1], 1, 0]
        row = dict(data=data, events=[dict(word=w) for w, _ in data[8:16]],
                   truth=hex(truth(graph)), graph=graph, cut=self.graph,
                   restored=graph, scores={}, arms={}, programs={})
        for k in ('16', '32'):
            row['programs'][k] = fixture()
            row['arms'][k] = dict(live=graph, cut=self.graph, restore=graph, cold=0)
            row['scores'][k] = dict(live=1., cut=1., restore=1., cold=.5)
        self.assertTrue(audit(row))
        self.assertTrue(audit(dict(row, early=None)))
        for path, value in [
            (('cut',), graph), (('restored',), self.graph),
            (('scores', '32', 'cold'), .75),
            (('arms', '32', 'live'), self.graph),
            (('events', 4, 'word'), [0, 0]),
            (('data', 0), ([0], [1])),
            (('programs', '16'), fixture().replace('[0]', '[3]'))]:
            bad = deepcopy(row)
            obj = bad
            for name in path[:-1]:
                obj = obj[name]
            obj[path[-1]] = value
            with self.assertRaises(ValueError, msg=path):
                audit(bad)

    def test_unseen_and_alternate_buyers(self):
        from copy import deepcopy
        from lab.relay_verify import audit
        # Only symbol 3 lights up. Context 2 appears only after budget 16.
        data = [([0], [0])] * 4 + [([3], [1])] * 12 + [([2], [0])] * 16
        constant = [0, 0, 0, 0]
        row = dict(data=data, events=[dict(word=w) for w, _ in data[8:16]],
                   truth=hex(int('8' * 64, 16)), graph=0, cut=0, restored=0,
                   count=253, scores={}, arms={}, programs={}, unseen={},
                   cross=dict(early_fit_late=1 - 63/253, late_fit_early=1 - 190/253,
                              reverse=constant),
                   early=dict(arms={'test': constant}, scores={'test': .75},
                              unseen={'test': 1 - 63/253}),
                   alternatives={'other': dict(graph=constant, quality=.75, late=.75,
                                                data=[([0], [0])] * 8)})
        for k in ('16', '32'):
            row['programs'][k] = json.dumps(dict(initial=[], out=1, nodes=[
                ['input'], ['gather', 0, [0, 1, 0, 1]]]))
            row['arms'][k] = dict(live=0, cut=0, restore=0)
            row['scores'][k] = dict.fromkeys(row['arms'][k], .75)
            row['unseen'][k] = dict.fromkeys(row['arms'][k], 1 - 64/253)
        self.assertTrue(audit(row))
        for path, value in [
            (('count',), 254),
            (('cross', 'early_fit_late'), .75),
            (('cross', 'late_fit_early'), .25),
            (('unseen', '16', 'live'), 1 - 64/254),
            (('unseen', '32', 'cut'), .75),
            (('early', 'scores', 'test'), .25),
            (('early', 'unseen', 'test'), 1 - 63/254),
            (('alternatives', 'other', 'data'), data[8:16]),
            (('alternatives', 'other', 'data', 0), ([0], [1])),
            (('alternatives', 'other', 'late'), .25)]:
            bad = deepcopy(row)
            obj = bad
            for name in path[:-1]:
                obj = obj[name]
            obj[path[-1]] = value
            with self.assertRaises(ValueError, msg=path):
                audit(bad)
