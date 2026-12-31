"""Analytic checks on acquisition features and paired regression."""
from itertools import product
import unittest
import numpy as np
if __package__:
    from . import value_check as v
else:
    import value_check as v
a=v.a


def full_paths(p,word,r,redraw=False):
    result=np.zeros(8)
    for policy,prob in ((0,1-r),(1,r)):
        if redraw:
            if policy:
                break
            prob=1.
        for events in product((0,1),repeat=8):
            leader=word[0]
            mass=prob
            for step,accepted in enumerate(events):
                prev,c=word[step:step+2]
                q=p[c,leader]
                if c!=leader and prev!=leader:
                    q+=(1-q)*p[c,prev]*(r if redraw else policy)
                mass*=q if accepted else 1-q
                if accepted:
                    leader=c
            result+=mass*np.array(events)
    return a.RATE+(1-2*a.RATE)*result


class Check(unittest.TestCase):
    def test_all_paths(self):
        p=np.array([[0,0,0,0],[1,0,.8,.3],[1,.2,0,.9],[1,.7,.1,0]])
        w=[1,0,2,3,3,2,0,1,3]
        forecast=a.advance((p[None],np.array([.3]),None),[[w]])[0][0,0]
        np.testing.assert_allclose(forecast,full_paths(p,w,.3),atol=1.e-14,rtol=0)
        self.assertGreater(max(abs(forecast-full_paths(p,w,.3,True))),.001)

    def test_sort(self):
        f=np.arange(13)[None]
        words=[list(range(1,10)),[1,8,2,5,6,3,4,7,9],list(range(9,0,-1))]
        z,_=a.encode([words],f,[2])
        self.assertTrue(np.array_equal(z[0,0],z[0,1]))
        self.assertFalse(np.array_equal(z[0,0],z[0,2]))
        self.assertTrue(np.array_equal(z[0,0,:8],z[0,2,:8]))

    def test_regularization(self):
        x=np.array([[[1.,0.,0.],[1.,1.,1.]],[[1.,1.,1.],[1.,0.,0.]]])
        beta,_,_=v.solve_ridge(x,[1.,-1.])
        # Two identical useful columns, observation standard deviation 1/2.
        np.testing.assert_allclose(beta,[0.,8/16.01,8/16.01],atol=1.e-13)
        t=v.solve_ridge(x[:,::-1],[-1.,1.])[0]
        np.testing.assert_allclose(beta,t,atol=1.e-13)

    def test_seed_ranges(self):
        starts=sorted(7100000+20000*h+200000*t for h in range(8) for t in range(5))
        self.assertTrue(all(u+10256<=w for u,w in zip(starts,starts[1:])))
        self.assertLess(starts[-1]+10256,8100000)

    def test_prices(self):
        self.assertEqual(v.p.prices(3*(14+14))['actions'],924)
        self.assertEqual(v.p.prices(2*(2+14))['replies'],256)
