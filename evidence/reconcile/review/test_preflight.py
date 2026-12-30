"""Fail-closed controls for the published preflight reader."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import unittest
if __package__:
    from .preflight import Replay, generate, grade, totals_dict, digest
else:
    from preflight import Replay, generate, grade, totals_dict, digest


class Falsify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path('reconcile/.cache')
        cls.tape, _ = json.loads((path/'base/0-range-blind.json').read_bytes())
        cls.score, _ = json.loads((path/'scores/0-range-blind.json').read_bytes())
        _, cls.spec, rows, _, cls.goals = next(e for e in generate(0) if e[0] == 'range')
        cls.replay = Replay(rows)

    def test_selection(self):
        paid, events = self.tape['paid'], deepcopy(self.tape['events'])
        self.replay.ask(paid, 'blind', events, Counter())
        details = events[2]['details']
        details['forecast'][42] += 1.e-4
        events[2]['before'] = digest([paid[:2], paid[2][0], details])
        with self.assertRaises(ValueError):
            self.replay.ask(paid, 'blind', events, Counter())

    def test_em(self):
        prefix = self.tape['paid'][:16]
        lock = deepcopy(self.tape['locks']['16'])
        self.replay.infer(prefix, lock, Counter())
        lock['inference']['stats']['range']['trials'][2][0][2] += .1
        with self.assertRaises(ValueError):
            self.replay.infer(prefix, lock, Counter())

    def test_grade(self):
        def check(j):
            grade(self.goals, self.spec, self.tape, j, Counter(), totals_dict())
        check(self.score)
        for key in ('regret', 'decisions', 'flip', 'lock'):
            modified = deepcopy(self.score)
            report = modified['scores']['em-16-32']
            report[key] = report[key]+1 if key in ('regret', 'flip') else report[key][::-1]
            with self.assertRaises(ValueError):
                check(modified)


    def test_convolution(self):
        if __package__:
            from .population import success
        else:
            from population import success
        limits = json.loads(Path('reconcile/limits.json').read_bytes())
        for law, ref in limits['laws'].items():
            exact = success(law, (), ())
            self.assertEqual(str(exact), ref['full']['best'])
            if law != 'direct':
                first = success(law, (0, 1), (1, 0))
                self.assertEqual(first, success(law, (1, 0), (0, 1)))
                self.assertLess(first, exact)
