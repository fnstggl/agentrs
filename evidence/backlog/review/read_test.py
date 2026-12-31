"""Synthetic adverse tests for the independent backlog readers."""
import unittest
import numpy as np
if __package__:
    from . import read_math as m,read_fit as f,read_active as a,read_deploy as d
else:
    import read_math as m,read_fit as f,read_active as a,read_deploy as d


class ReaderTests(unittest.TestCase):
    def test_history(self):
        x=np.array([[3,2,1,3]])
        y=np.array([[1,1,-1,1]])
        for rule,last in ((m.HOLD,-2),(m.UNDO,4)):
            z=[-1,[0,2]+[0]*12,rule,m.READ]
            pred=m.trajectory(z,x,y)
            self.assertEqual(pred.tolist(),[[0,-4,-2,last]])
            self.assertEqual(f.design(x,y,rule,m.READ).tolist()[0],[0]*14)
            self.assertEqual((f.design(x,y,rule,m.READ)@z[1]).tolist(),pred.ravel().tolist())
            # An accepted zero still shifts the surviving older contributions.
            y2=np.ones_like(y)
            self.assertEqual(m.trajectory(z,x,y2).tolist(),[[0,-4,-2,0]])
            self.assertEqual(m.scalar(z,x[0],y2[0]),[0,-4,-2,0])
            for t in range(x.shape[1]):
                alt=y.copy()
                alt[:,t:]*=-1
                np.testing.assert_equal(pred[:,:t+1],m.trajectory(z,x,alt)[:,:t+1])

    def test_impulses(self):
        q=[-1,[0,2]+[1]*12,m.HOLD,m.READ]
        neg=[-1,[0,-2]+[-1]*12,m.HOLD,m.READ]
        self.assertEqual(m.signature(q,1),m.signature(neg,-1))
        bad=[-1,q[1],m.UNDO,m.READ]
        self.assertNotEqual(m.signature(q,1),m.signature(bad,1))
        with self.assertRaises(ValueError):
            m.valid([-1,q[1],m.HOLD,[3,1,1]])

    def test_utility_carryover(self):
        W=np.full((1,10),.1)
        old,clean=a.estimate(W)
        np.testing.assert_allclose(old[0],clean[0])
        self.assertLess(old[1:,:,0].max(),0.)
        self.assertGreater(clean[1:,:,0].min(),0.)
        np.testing.assert_equal(old[:,:,1:],clean[:,:,1:])

    def test_prior(self):
        x=np.array(m.OPEN)
        y=np.ones_like(x)
        modes,mix=a.posterior(a.sufficient(x,y),2)
        # Both structural models predict 1/2 on every compulsory request.
        u=(.75**12)
        np.testing.assert_allclose(modes,[1/(2+3*u)]*2)
        self.assertEqual(mix[0,1],0)
        self.assertEqual(mix[0,2],0)
        self.assertAlmostEqual(mix[1,0],modes[0]/4)

    def test_signed_head_and_mutations(self):
        x=np.ones((1,12),int)
        y=x.copy()
        pred=np.array([[8,-3,-3,-3]+[0]*8])
        self.assertLess(int((pred*y).sum()),0)
        pos,neg=m.products(pred,y)
        self.assertGreater(pos,neg)
        self.assertEqual(m.products(np.array([8,-8]),1),(36,36))
        fee=dict(cpu=.02,wall=.03,kib=10)
        t=dict(ok=True,x=x.tolist(),y=y.tolist())
        v=dict(sha='example',cost=fee)
        truth=-pred
        row=d.summary(pred,1,truth)
        s=dict(row,artifact=v['sha'],prefix=m.sig([t['x'],t['y']]),fee=fee,
               execution=fee,ok=True,head=1,q=1-row['ae']/192)
        d.grade(t,v,1,pred,pred,truth,s,d.Counter())
        for wrong in [dict(prefix='other'),dict(error='00'),dict(head=-1),dict(fee=dict(fee,cpu=5)),
                      dict(exact=1),dict(q=1.)]:
            with self.assertRaises(ValueError):
                d.grade(t,v,1,pred,pred,truth,{**s,**wrong},d.Counter())

    def test_calibration_and_cross_type(self):
        # The binary response has expectation level/10.
        for q in range(-8,9):
            p=(q+10)/20
            self.assertAlmostEqual(10*(p-(1-p)),q)
        X=np.array([[1,1,2],[2,-1,0],[1,2,0]],int)
        y=np.array([-1,1,1])
        d=np.array([40,25,40])
        x=f.rational(X,y,d,10)
        np.testing.assert_allclose((X.T@X+np.diag(d))@x,10*X.T@y)


if __name__=='__main__':
    unittest.main()
