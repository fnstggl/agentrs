"""Synthetic checks on exact transitions, calibration and decision bounds."""
import unittest
from fractions import Fraction
if __package__:
    from . import ident as i
else:
    import ident as i


class Gauge(unittest.TestCase):
    def test_finite(self):
        d=i.finite()
        self.assertEqual(d['r'][3]['joint'],[10,0,-10])
        self.assertEqual(d['r'][4]['joint'],[0,0,0])
        self.assertEqual(i.nearest(-7,2),-4)

    def test_calibration(self):
        self.assertEqual(i.head([0]*8,[1,0]*4),(Fraction(1,2),0))
        z=([26]+[30]*7)+([-26]+[-30]*7)
        y=[1]*8+[0]*8
        a,b=i.head(z,y)
        self.assertEqual(a,Fraction(1,2))
        self.assertTrue(0<b<Fraction(17,50))
        self.assertEqual(i.head(z,y[::-1]),(a,-b))
        # Opposite first replies can give the wrong sign under the legal head.
        self.assertNotEqual(i.head(z*2,y*2),(a,b))

    def test_exact_one_step(self):
        g=i.b.testing([(640,800),(960,1120)])
        next(g)
        risk=next(g)[i.b.K//2]/i.b.S
        self.assertTrue(.45-1e-8 < risk <= .45)
        self.assertEqual(i.limits('cc',3)['no_format']['mean'],0.)

    def test_pair(self):
        self.assertEqual(i.late('cc',3,0)['floor'],0)
        self.assertGreater(i.late('cx',4)['floor'],.078)
        self.assertLess(i.recovery(31)['mae_bound'],.009)


if __name__=='__main__':
    unittest.main()
