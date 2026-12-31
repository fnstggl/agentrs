"""Synthetic checks of conditional normalization and product degeneracy."""
import unittest
import numpy as np
if __package__:
    from . import read_condition as c
else:
    import read_condition as c


class Balance(unittest.TestCase):
    def test_batch_matches_separate(self):
        g=np.random.default_rng(112472)
        w=g.normal(0,.05,216)
        inputs=g.integers(8,size=(4,6,111))
        y=g.multinomial(4,[.125]*8,size=(4,6))
        q,z=c.correct(w,inputs,y/4.,4)
        self.assertEqual(len(z),4)
        for i in range(4):
            pad=lambda x:np.vstack([x[:2],x])
            ref,_=c.p.distribution(pad(y[i]/4.*6),pad(inputs[i]),np.ones(111,bool),w,False)
            np.testing.assert_allclose(q[i],ref,rtol=1e-12,atol=1e-14)

    def test_impossible_pair(self):
        t=np.zeros((4,2),int)
        y=np.zeros((4,8),int)
        y[:,0]=6
        y[2:,0]=1
        y[2:,1]=5
        initial=np.zeros((12,128,8),int)
        menus,log,pair,raw=c.reassignment(y,t,np.ones(2,bool),np.zeros(216),'local',initial)
        self.assertEqual(log['overdraw'],128)
        self.assertTrue(np.all(raw[:,2:,0]==-1))
        self.assertTrue(np.all(raw[:,2:,1]==5))
        self.assertEqual(log['conditional'],c.p.sig(np.full((128,512),1/512.)))
        np.testing.assert_array_equal(menus[[0,1,*range(6,12)]],0)
        self.assertTrue(menus[2:6].any())
        self.assertFalse(pair.any())

    def test_product_identity(self):
        # Two distinct six-position profiles with identical bin totals
        # differ only by a 2x2 exchange of response patterns.
        w=np.random.default_rng(665211).normal(size=216)*.13
        t=np.array([[[0,0,1,1],[0,1,0,1]]])
        y=np.array([[[4,2,0,0,0,0,0,0],[2,4,0,0,0,0,0,0]]])
        q,_=c.correct(w,t,y/6,4)
        p=q[0]
        self.assertAlmostEqual(p[0]*p[3],p[1]*p[2],places=14)

    def test_clock(self):
        part=dict(cpu=1,wall=1,kib=12)
        r=dict(cost=dict(cpu=2.,wall=4.,kib=20),work=dict(shared=part,proposal=part,selection=part))
        with self.assertRaises(ValueError):
            c.bill(r,part,part)


if __name__=='__main__':
    unittest.main()
