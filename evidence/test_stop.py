"""Behavioral tests for a stopping policy inside the actual graph path."""
import unittest
import torch
import numpy as np

from probe_study import B
from stop_traces import A,C,CV,host,r,episode,make,law,switched,Recorder


class StopTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(477)
        self.x,self.y,_=make(724,law(rng,0),switched(rng,False),'compose')
        self.ops=(A.Bank(torch.tensor([[0.,1.,-1.,1.,0.,0.,0.,0.]]),torch.tensor([True])),
                  B.Piece(torch.tensor([[0.,1.,0.,0.,1.,1.,0.,1.,-1.]]),72.))

    def trace(self,h,t):
        c=Recorder(lambda s:s[0]>=t)
        policy=CV.conventions(self.ops,C.Search(controller=c))
        p,tr,s=r.E.research_episode(self.ops,h,8,None,policy=policy)
        self.assertEqual(len(h.y),8+t)
        self.assertEqual(len(tr),t)
        self.assertEqual(s['fits'],(1+t)*8800)
        return p,c.rows,tr

    def test_no_purchase(self):
        h=host(self.x,self.y)
        def forbidden(i):
            raise AssertionError('attempted purchase after stopping')
        h.reveal=forbidden
        p,s,t=self.trace(h,0)
        self.assertEqual(len(s),1)
        self.assertEqual(len(s[0]),14)

    def test_before_purchase(self):
        h=host(self.x,self.y)
        _,f,t=self.trace(h,2)
        alt=self.y.clone()
        alt[8:]+=10
        _,g,u=self.trace(host(self.x,alt),2)
        self.assertEqual(f[0],g[0])
        self.assertEqual(t[0]['row'],u[0]['row'])
        self.assertNotEqual(f[1],g[1])

    def test_prefix_and_query_isolation(self):
        h=host(self.x,self.y)
        p,s,t=self.trace(h,3)
        xp,yp=self.x.clone(),self.y.clone()
        xp[56:]*=-4
        yp[56:]-=7
        allowed={v['row'] for v in t}
        for i in range(48):
            if i not in allowed:
                yp[i+8]*=-1
        q,f,u=self.trace(host(xp,yp),3)
        self.assertEqual(p.tree,q.tree)
        self.assertEqual(s,f)
        whole=episode(self.x,self.y,self.ops)
        short=episode(self.x,self.y,self.ops,lambda sig:sig[0]>=3)
        self.assertEqual(whole['loss'][:4],short['loss'])
        self.assertEqual(whole['ids'][:3],short['ids'])


if __name__=='__main__':
    unittest.main()
