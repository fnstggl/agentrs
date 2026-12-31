"""Independent counterexamples and metamorphic checks of the teaching reader."""
import unittest
import numpy as np
import torch
if __package__:
    from . import read_choice as r
else:
    import read_choice as r


class ChoiceTest(unittest.TestCase):
    def test_target_exhaustive(self):
        for old in (4,8):
            for a in range(9):
                for b in range(9):
                    new=a if a in (4,8) else old
                    def gain(x):
                        return 1-min(abs(b-x)/4,1)
                    want=[gain(new)-gain(old),gain(4)-gain(8)]
                    for sign in (-1,1):
                        obs=np.array([[sign*a,sign*b]])
                        self.assertEqual(r.targets(np.array([[old]]),obs)[0,0].tolist(),want)
        self.assertEqual(r.analytic()['8/4'],[.781875,-.86875])

    def test_anchors_and_withholding(self):
        val=np.zeros((2,12))
        val[:,0]=-1
        g=r.subset(val,np.array([False,True]))
        self.assertEqual(np.flatnonzero(g[0]).tolist(),[0,1,2])
        self.assertFalse(g[1].any())

    def test_public_features(self):
        d,_=r.draw(85,7)
        n,_,_,_,x,y,offers,_=d
        q=np.arange(r.B*n,dtype=float).reshape(r.B,n)/1000
        mask=q<.1
        live,blind=r.predictors(q,x,y,mask)
        flip,b0=r.predictors(q,x,-y,mask)
        changed,b1=r.predictors(-q,x,np.zeros_like(y),mask)
        np.testing.assert_array_equal(live,flip)
        np.testing.assert_array_equal(blind,b0)
        np.testing.assert_array_equal(blind,b1)
        self.assertFalse(np.array_equal(live,changed))
        self.assertFalse(blind[:,:,4:].any())
        self.assertTrue(blind[:,:,1].any())
        for i in range(r.B):
            for u in offers[i]:
                self.assertEqual(live[i,u,0],int(u in x[i,3:11,1]//4))
                self.assertEqual(live[i,u,1],mask[i,u])

    def test_measure_once(self):
        data,measure=r.draw(86,0)
        raw,diag=measure()
        with self.assertRaises(ValueError):
            measure()
        self.assertEqual(data[-1].shape,(r.B,16,8))
        self.assertEqual(raw.shape,(r.B,16))
        np.testing.assert_array_equal(data[-1][:,:8,1]//4,data[-2])
        np.testing.assert_array_equal(data[-1][:,8:,0]//4,data[-2])
        expected,shared,donor,receiver=diag
        np.testing.assert_array_equal(donor[shared],receiver[shared])
        self.assertTrue(np.all(np.isin(expected,[4,8])))

    def test_wrong_credit(self):
        state=r.initialize(125)
        pred=torch.zeros((3,r.B,8,2))
        with self.assertRaisesRegex(ValueError,'target stack'):
            r.optimization(0,1,state,pred,np.zeros((r.B,8,2),'f'),{'targets':'00'*32})
