import unittest
from fractions import Fraction as F
from itertools import product
import numpy as np
if __package__:
    from . import observable as o
else:
    import observable as o


class Feasibility(unittest.TestCase):
    def test_windows(self):
        windows=list(o.windows())
        self.assertEqual(len(windows),22)
        for a,b in product(o.MAG,repeat=2):
            if a<=b:
                self.assertEqual(9*b*b<=11*a*a,any(a in w and b in w for w in windows))

    def test_direct_and_pack(self):
        z=np.asarray([[8,9,-10,25],[13,-30,22,-31],[31,16,15,-18]],dtype='i4').T
        for w in (o.FIRST,*o.menu()):
            self.assertTrue(0<len(w)<=10)
            for vec,val in zip(z.T,o.key(z,w)):
                weights=vec.tolist()+[8]*12
                for law in o.DYNAMIC:
                    word=o.pack(w,range(4),law)
                    target=F(o.energy(law,weights,word),weights[0]**2)
                    self.assertEqual(int(val),(target.numerator<<11)+target.denominator)

    def test_maximal_menu(self):
        proof=o.certify((14,15))
        self.assertEqual(proof['menu_needed'],139)
        self.assertEqual(proof['directions'],249936)

    def test_identical_readings(self):
        words=[[],[0],[0,18,33],[32,16,16,0],[17,25,62,48,58,60,1,2,25,5]]
        for law,w in product(o.DYNAMIC,words):
            self.assertEqual(o.energy(law,[30]*16,w),F(900,961)*o.energy(law,[31]*16,w))
            self.assertEqual(o.energy(law,[30]*16,w),o.energy(law,[-30]*16,w))

    def test_sign_and_order(self):
        z=o.collisions()
        self.assertEqual(z['Bridge']['delay'],[1,45])
        self.assertEqual(z['Follow']['delay'],[1,5])
        for law in o.DYNAMIC:
            self.assertEqual(o.energy(law,[32]*16,o.pack([1,-1]*8,[0],law)),62464)

    def test_clean_cases(self):
        self.assertEqual(o.synthetic('Bridge',[-29]+list(range(8,23)),F(11,10),-1),[173,365])
        self.assertEqual(o.synthetic('Follow',[30]*16,F(1),1),[173,365])
        self.assertEqual(o.synthetic('Rotate',[24]*8+[8]*8,F(9,10),-1),[170,362])

    def test_limits(self):
        self.assertLess(o.noise_limits()['exact_upper_16'],.706)
        self.assertGreater(o.noise_limits()['two_site_error_lower'][1],.2469)


if __name__=='__main__':
    unittest.main()
