"""Small, separate checks of geometric bounds and feedback computation."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from itertools import product
import unittest
import numpy as np
if __package__:
    from . import limits,restricted,order_read
else:
    import limits,restricted,order_read


def brute(sticky,mode):
    # Two bipolar coordinates, length three. Sum over all 4^3 frame strings.
    u,v=(8,8),(8,-7)
    rows=defaultdict(Counter)
    for w in product(range(1,5),repeat=3):
        wt=F(1,4)
        for a,b in zip(w,w[1:]):
            wt*=F(16*(a==b)+12*(5-a==b)+3,40) if sticky else F(1,4)
        for i,pair in enumerate(limits.features(w,u,v,1,2,mode)):
            seen=tuple(min(q,5-q) for q in w[:i+1]) if mode else w[i]
            rows[i,seen][sum(pair)]+=wt
    best=F(0)
    for counts in rows.values():
        best+=max(sum(v for y,v in counts.items() if z<=y<=z+320) for z in counts)
    return best/3


class Limits(unittest.TestCase):
    def test_small_distribution(self):
        h=limits.spectrum([8,8],[8,-7])
        for regime in (False,True):
            self.assertEqual(restricted.current(h,1,2,[1,1],regime,3),brute(regime,False))
            self.assertLessEqual(brute(regime,True),limits.motion(h,1,2,regime,3,[1,1]))

    def test_current(self):
        for sticky in (False,True):
            p=limits.spectrum(limits.U,limits.V)
            self.assertEqual(limits.window(p,1,2,sticky),
                             restricted.current(p,1,2,[1,1],sticky))

    def test_witness(self):
        for w in limits.witnesses():
            for q,r in zip(*w['true_paths']):
                self.assertIn(abs(sum(q)-sum(r)),(0,1024))
        caps=limits.weak_twins()['identification']
        self.assertTrue(.5<caps['16']<caps['32']<.6)

    def test_jacobian(self):
        rng=np.random.default_rng(5991)
        x=rng.integers(0,4097,size=(2,8))
        x[:,0]=0
        p=order_read.matrices(x,order_read.FAMILY)
        u=rng.normal(size=(19,2,12))
        d=rng.normal(size=u.shape)
        value,derivative=order_read.forward(p,u,True)
        slope=(order_read.forward(p,u+d)-order_read.forward(p,u-d))/2
        np.testing.assert_allclose(slope,(derivative@d.reshape(19,24,1))[...,0],atol=1e-11)
        self.assertTrue(np.all(value[:,::8]==0))

    def test_wrong_commit(self):
        x=[[0]*8,[0]*7+[4096]]+[[1]*8 for _ in range(30)]
        y=[[0.]*8 for _ in x]
        with self.assertRaisesRegex(ValueError,'chronology'):
            order_read.chronology('pulse',x,y,['bad']*32)


if __name__=='__main__':
    unittest.main()
