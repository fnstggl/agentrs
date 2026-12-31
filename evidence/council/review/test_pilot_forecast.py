"""Adversarial checks of the selected-probe statistics."""
from collections import Counter
import math
import unittest

if __package__:
    from . import pilot_forecast as f
else:
    import pilot_forecast as f


class Forecast(unittest.TestCase):
    def test_orientation(self):
        y = [0]*8+[1]+[0]*7
        for bits,pred in ((y,True),([1-i for i in y],False)):
            row = [[int(pred),int(not pred),1,192]]
            w = dict(forecasts=row,bank=192,forecast_replays=192)
            p,h = f.vector(w,bits)
            c = f.s.calibration(y,bits)
            self.assertAlmostEqual(p[0],float(c[1]))
            self.assertAlmostEqual(p[7],float(c[0]))
            self.assertAlmostEqual(h,-8*(.08*math.log(.08)+.92*math.log(.92)))

    def test_multiplicity(self):
        w = dict(bank=192,forecast_replays=192)
        for rows in ([[0,0,3,191]],[[0,0,0,1],[0,0,0,191]],[[1,0,0,192]],
                     [[0,0,256,192]],[[0,0,7,0],[0,0,9,192]]):
            with self.assertRaises(ValueError):
                f.vector(dict(w,forecasts=rows),[0]*16)

    def test_neutral_evidence(self):
        x,y = f.s.OPEN,[0]*8+[1]+[0]*7
        h = f.likelihood(f.counts(x,y,f.NATURAL))
        natural = [list(f.s.ROLES)]
        controls = [f.NATURAL,f.NATURAL,[False,natural*3],[True,natural*3]]
        w = dict(centers=controls,best_ll=[h]*4,family_log_evidence=[h]*4,
                 conditional_family=0,log_evidence=h,family_mass=[.4,.2,.2,.2],
                 map=f.NATURAL,joint_point=f.NATURAL)
        self.assertEqual(f.chooser(x,y,w,Counter()),(0,0))
        with self.assertRaises(ValueError):
            f.chooser(x,y,dict(w,map=controls[-1]),Counter())

    def test_quota(self):
        c = (8,0,0,8)
        self.assertEqual(f.quota(c,0),0)
        self.assertEqual(f.quota(c,1),8)


if __name__=='__main__':
    unittest.main()
