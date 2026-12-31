"""Counterexamples for the arbitration service receipt and incremental logic."""
from collections import Counter
from copy import deepcopy
import unittest
import numpy as np
if __package__:
    from . import service_read as a
else:
    import service_read as a


class Service(unittest.TestCase):
    def test_arbitrary_batches(self):
        words=a.s.OPEN+[[4,0,8,0,4,0,8,0,4],[8,0,4,0,8,0,4,0,8],
                       [3,4,5]*3,[3]*9,[0]*9,[0,0,3]*3]
        replies=a.s.noisy(375504,'Appeal',words)
        state=([1,1],np.zeros((2,25,25,6)))
        j=0
        for n in (2,5,6,8):
            flip=a.score(words[:2],replies[:2])['flip']
            inc=a.increment(words[j:n],replies[j:n],flip,state)
            self.assertTrue(np.array_equal(inc,a.late.occupied(words[:n],replies[:n])))
            j=n

    def test_payload(self):
        self.assertEqual(a.payload([]),0)
        self.assertEqual(a.payload([[list(a.s.ROLES)]*3]*4),1200)
        with self.assertRaises(ValueError):
            a.payload([[list(a.s.ROLES)]*3]*5)
        with self.assertRaises(ValueError):
            a.payload([[[0]*25]*3])

    def test_accounting(self):
        loaded=[dict(learned={'cpu':1.6},ordinary={'cpu':.2})]
        rows={k:{('single',m,32):({'cpu':.1 if m=='retain' else .11,
                     'kib':16,'wall':.2},10,.8,'x') for m in a.METHODS} for k in a.s.KEYS}
        report=a.summary(rows,'single','cache',loaded)
        self.assertAlmostEqual(report['service_cpu'],6.)
        self.assertAlmostEqual(sum(report['group_cpu']),6.)
        self.assertEqual(report['retain_ten_pct_groups'],0)
        self.assertEqual(report['retain_faster_groups'],8)
        self.assertTrue(report['meets_each'])
        self.assertAlmostEqual(a.summary(rows,'single','score',loaded)['setup_cpu'],0.)

    def test_controls(self):
        first=next(iter(a.s.read(a.ROOT,'service').values()))
        jobs=first['runs']
        a.same_work(jobs)
        for mode,kind,n in [('sequence','cache','8'),('single','statistics','32'),
                            ('sequence','projection','32')]:
            bad=deepcopy(jobs)
            bad[mode][kind][n]['raw']+=' '
            with self.assertRaises(ValueError):
                a.same_work(bad)

    def test_chosen_prefix(self):
        first=next(iter(a.s.read(a.ROOT,'tapes-two').values()))
        a.verify_tape(first)
        first['log'][9]['work']['chosen']=(first['log'][9]['work']['chosen']+1)%6
        with self.assertRaises(ValueError):
            a.verify_tape(first)
