"""Synthetic protocol and reproducibility checks for the conventional rivals."""
import json
import math
import unittest

if __package__:
    from . import rival,stable
else:
    import rival,stable

OPEN=[[0]*8,[65535,0]*4]
REPLY=[[0]*8,[1]*8]


class TestRival(unittest.TestCase):
    def test_bounds(self):
        for wrong in ([1]*7,[65536]*8,[-1]*8,[False]*8):
            with self.assertRaises(ValueError):rival.solve(OPEN+[wrong],REPLY+REPLY[:1])
        with self.assertRaises(ValueError):rival.buy(OPEN*16,REPLY*16)
        with self.assertRaises(ValueError):stable.solve(OPEN,REPLY+REPLY)
        with self.assertRaises(ValueError):rival.solve(OPEN,[[0]*8,[2]*8])

    def test_predict(self):
        self.assertEqual(rival.setup(),stable.setup())
        # The mandatory probes are clean constants for every legal graph.
        first=rival.buy_report(OPEN,REPLY)
        second=rival.buy_report(OPEN,REPLY)
        self.assertEqual(first,second)
        frame,report=first
        self.assertTrue(len(frame)==8 and all(type(w)==int and 0<=w<65536 for w in frame))
        self.assertTrue(len(report['p'])==8 and all(.019<=p<=.981 for p in report['p']))
        self.assertEqual(report['map'],[False,[3]])
        for got,expected in zip(report['mode_mass'],[.4,.2,.2,.2]):
            self.assertAlmostEqual(got,expected,places=11)
        for n,a,b in zip(report['proposals'],report['accepted'],report['rejected']):
            self.assertEqual(n,a+b)
        self.assertEqual(report['particle_events'],
                         (report['frame_candidates']-report['quota_exclusions'])*report['bank'])
        self.assertTrue(all(math.isfinite(t) for t in report['joint_entropy']))
        json.dumps(report,allow_nan=False)

    def test_agreement(self):
        for mod in (rival,stable):
            fit,stats=mod.solve_report(OPEN,REPLY)
            estimate,baseline=mod.map_report(OPEN,REPLY)
            self.assertEqual(list(estimate),stats['map'])
            self.assertEqual(baseline['map'],[False,[3]])
            self.assertLessEqual(stats['distance'],stats['map_distance']+1.e-13)
            self.assertTrue(type(fit[0])==bool and 1<=len(fit[1])<=32)
            self.assertEqual(fit[1],sorted(set(fit[1])))
            self.assertTrue(all(0<e<65536 and e.bit_count()==2 for e in fit[1]))


if __name__=='__main__':
    unittest.main()
