import unittest
from fractions import Fraction
import numpy as np
if __package__:
    from . import late_read as r
else:
    import late_read as r


class Check(unittest.TestCase):
    def test_branches(self):
        self.assertEqual(r.orders(False)['late'][:24],r.orders(False)['replay'][:24])
        self.assertEqual(r.orders(True)['withhold'][:24],r.orders(True)['actual'][:24])
        self.assertEqual(r.bills(False)['late32']['used']['actions'],240)
        self.assertEqual(r.bills(True)['withhold32']['replay']['replies'],64)
        self.assertEqual(r.bills(False)['replay32']['replay']['orders'],16)
        self.assertEqual(r.bills(False)['neutral32']['used']['orders'],16)

    def test_twins(self):
        x = r.a.OPEN*12+[[0]*8,[1]*8]*4
        aa,ab,az = r.generated(41000,'Filter',x,(3,False))
        ba,bb,bz = r.generated(41000,'Filter',x,(3,True))
        ca,cb,cz = r.generated(41000,'Flux',x,(3,False))
        self.assertEqual(aa,ca)
        self.assertNotEqual(ab,cb)
        self.assertEqual(aa[:24],ba[:24])
        self.assertTrue(np.array_equal(az,cz))
        self.assertEqual(az[24,0],-bz[24,0])
        self.assertGreater(r.floor(np.array(ab['z']),np.array(bb['z']),True),0)
        with self.assertRaises(ValueError):
            r.generated(41000,'Filter',x[:24]+[[2]*8]*8,(3,False))

    def test_affine(self):
        x = np.array([10,-13,0,-32,19,28])
        y = np.array([-5,7,9,-32,5,7])
        def value(v):
            z = sorted(b-v*a for a,b in zip(x.tolist(),y.tolist()))
            return sum(abs(t-z[3]) for t in z)
        brute = min(value(v) for v in r.slopes())
        self.assertEqual(r.affine_minimum(x,y),brute)
        self.assertEqual(r.affine_minimum(-x,x),Fraction(0))
        self.assertEqual(r.affine_minimum(x,x*0+4),Fraction(0))
        self.assertGreater(r.floor(x,-x),0)
        self.assertEqual(r.floor(x,-x,True),0)
        self.assertGreaterEqual(r.floor(x,y),r.floor(x,y,True))

    def test_exact_support(self):
        y = np.array([[1,0,1,0,0,1,0,0]])
        z = np.array([[1,2,5,-31,9,4,6,0]])
        _,s = r.support(z,y)
        self.assertEqual(s,r.support(-z,y)[1])
        self.assertEqual(s,r.support(z[:,::-1],y[:,::-1])[1])

    def test_bad_fees(self):
        with self.assertRaises(ValueError):
            r.total(dict(cpu=-1,wall=.2,kib=1))


if __name__=='__main__':
    unittest.main()
