"""Adverse fixtures for exact path weights and paired exception histories."""
from fractions import Fraction
from random import Random
import unittest
import numpy as np
from council.review import practice_read as p
if __package__:
    from . import exception_read as pair,smoothing_paths as seq,smooth_rounding as integer
else:
    import exception_read as pair,smoothing_paths as seq,smooth_rounding as integer


class Review(unittest.TestCase):
    def test_orders(self):
        # Check the bitset tournament with a separate ballot and reversal rule.
        for i in range(24):
            seed,permit,orientation,prices,a,b,level,count=pair.rules(8,i)
            g=Random(seed)
            vote=[0]+g.sample(range(1,13),12)
            self.assertEqual(permit,g.getrandbits(1))
            h=Random(seed+800000)
            self.assertEqual(level,round(100*h.choice((0.,.08,.16,.24))))
            flips=0
            for low in range(13):
                for high in range(low+1,13):
                    toggle=low>0 and h.random()<level/100
                    self.assertEqual(bool(b[low]&(1<<high)),(vote[low]>vote[high])^toggle)
                    self.assertNotEqual(bool(b[low]&(1<<high)),bool(b[high]&(1<<low)))
                    flips+=toggle
            self.assertEqual(flips,count)
            ordered,_,_=pair.regenerate(8,i)
            self.assertEqual(ordered,p.generated(8,i)[0])

    def test_paths(self):
        x=p.START+[[1,0,1,0,2,0,1,0,2],[0,3,3,3,0,2,1,1,3]]
        y=[[0]*8,[1]+[0]*7,[1,0,1,1,0,0,0,1],[1,1,0,1,1,0,1,0]]
        raw,prob=seq.observations([x],[y],4)
        exact=integer.exact(x,y)
        for pos in np.ndindex((4,4,6)):
            self.assertAlmostEqual(raw[0,0][pos],float(exact.get(pos,0)),places=12)
        self.assertGreaterEqual(prob[0,0],0.)
        self.assertLessEqual(prob[0,0],1.)
        self.assertEqual(integer.checked(Fraction(1,8)),np.float32(.125))

    def test_same_opponent(self):
        # Alternating active opponents on the first challenge compare once.
        x=np.asarray([[1,2,0,0,0,0,0,0,0],[1,0,1,0,1,0,1,0,1]])
        y=np.zeros((2,8),dtype=int)
        mass,visits=seq.paths(x,y)
        self.assertAlmostEqual(mass[0,0],.5*(137/150)**7)
        self.assertAlmostEqual(mass[1,0],mass[0,0])
        self.assertAlmostEqual(mass[1,1],(137/150)**8)
        for j in range(8):
            a,b=seq.OFFSET[j:j+2]
            self.assertLess(np.max(abs(visits[:,:,a:b].sum(axis=2)-1)),1.e-12)

    def test_prefix_isolation(self):
        _,(x,y),_=pair.regenerate(8,42)
        cap=12
        a,pa=seq.observations([x],[y],13,(cap,))
        changed=([x[:cap]+[[12]*9]*20],[y[:cap]+[[1]*8]*20])
        b,pb=seq.observations(*changed,13,(cap,))
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(pa,pb)
        c,pc=seq.observations([x],1-np.array([y]),13,(cap,))
        np.testing.assert_array_equal(a,c)
        np.testing.assert_array_equal(pa,pc)
        swap=np.array([0]+list(range(12,0,-1)))
        other,_=seq.observations([swap[x]],[y],13,(cap,))
        np.testing.assert_allclose(a,other[:,:,swap][:,:,:,swap],rtol=0,atol=1.e-12)

    def test_wrong_inputs(self):
        self.assertRaises(ValueError,seq.observations,[[[0]*9]],[[[0]*8]])
        self.assertRaises(ValueError,seq.observations,[p.START],[[[2]*8]*2])
        self.assertRaises(ValueError,seq.observations,[p.START],[[[1]*8]*2],25,(3,))


if __name__=='__main__':
    unittest.main()
