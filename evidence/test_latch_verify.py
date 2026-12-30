from copy import deepcopy
from itertools import product
import json
import unittest

from lab.latch_verify import audit, _fit, _trace, _transition


def program(on):
    # Toggle memory on command bit 1. Read after the toggle.
    return json.dumps(dict(initial=[0], out=7, nodes=[
        ['input'], ['gather', 0, [0, 0, 1, 1] * 4],
        ['read', 0], ['affine', 2, 2, 0], ['combine', 1, 3],
        ['gather', 4, [0, 1, 1, 0]], ['write', 0, 5],
        ['gather', 5, [0, on]]]))


def fixture():
    # The first 16 labels fit one state only. The other output must default to 0.
    graph = [204, 0, 1, 2, 3, 90]
    return dict(
        data=[([x, x], 0) for x in range(16)] + [([x, x ^ 2], 1) for x in range(16)],
        questions=[([x, y], ((x ^ y) >> 1) & 1) for x,y in product(range(16), repeat=2)],
        arms=dict(live=graph, restore=graph, cut=[240, 0, 1, 2, 3, 90], cold=None),
        scores={'16': dict(live=.5, restore=.5, cut=.5, cold=.5),
                '32': dict(live=1., restore=1., cut=.5, cold=.5)},
        programs={'16': program(0), '32': program(1)})


class LatchChecks(unittest.TestCase):
    def test_refit_and_export(self):
        self.assertTrue(audit(fixture(), clean=True))
        self.assertEqual(_fit([0, 0], [0, 1]), [0, 0])
        self.assertEqual(_fit([1, 1, 1], [1, 0, 1]), [0, 1])

    def test_state_and_pin_order(self):
        self.assertEqual(_trace(_transition(None), [14, 3, 8, 7]), [0, 1, 0, 1])
        for mask, pin in [(240, 3), (204, 0), (170, 1)]:
            t = _transition([mask, 3, 0, 1, 2, 240])
            self.assertEqual(_trace(t, range(16)), [(n >> pin) & 1 for n in range(16)])
        t = _transition([0, 3, 0, 1, 2, 204])
        self.assertEqual(_trace(t, range(16)), [(n >> 2) & 1 for n in range(16)])

    def test_reject(self):
        original = fixture()
        for key, sub, value in [
            ('programs', '16', program(1)),
            ('programs', '32', program(0)),
            ('arms', 'restore', None),
            ('arms', 'cut', original['arms']['live']),
            ('arms', 'cold', [0, 4, 0, 1, 2, 0]),
            ('arms', 'cold', [256, 3, 0, 1, 2, 0]),
            ('scores', '32', dict(original['scores']['32'], cold=.75)),
            ('scores', '16', {'live': .5}),
            ('data', 0, ([16], 0)),
            ('questions', 5, ([0], 2)),
        ]:
            row = deepcopy(original)
            row[key][sub] = value
            with self.assertRaises(ValueError, msg=(key, sub)):
                audit(row)

    def test_intermediate_outputs(self):
        # A constant output would match *every terminal* below, but it misses
        # the positive intermediate state. The auditor must reject this export.
        row = fixture()
        row['questions'] = [([2, 2], 0)] * 256
        for k in ('16', '32'):
            row['scores'][k] = dict.fromkeys(row['arms'], 1.)
        self.assertTrue(audit(row))
        row['programs']['32'] = program(0)
        with self.assertRaisesRegex(ValueError, 'export diverged'):
            audit(row)
