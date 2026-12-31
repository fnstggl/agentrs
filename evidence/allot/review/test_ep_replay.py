"""Analytic edge cases on the independent replay, including a neutral block."""
import math
import unittest

import numpy as np
import torch

if __package__:
    from . import ep_equations as eq
    from . import ep_replay as rp
else:
    import ep_equations as eq
    import ep_replay as rp


class TestMoments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rp.configure()
        cls.z=torch.tensor(np.where((np.arange(16)&4)>0,1.,-1.),dtype=torch.float64)
        cls.data=cls.z.expand(1,1,3,16).clone()
        cls.uniform=torch.full((1,1,8),1/8,dtype=torch.float64)
        cls.one=cls.uniform.clone()
        cls.one[:,:,:4]=0
        cls.one[:,:,4:]=.25
        cls.p=rp.initial()
        with torch.no_grad():
            cls.p['transform.2.weight'].copy_(torch.linspace(-.1,.1,40).view(2,20))

    def test_neutral(self):
        for learned in (True,False):
            path,cov,(tau,eta)=rp.regress(self.p,self.data,self.uniform,6,learned)
            for item in (path,tau,eta):
                self.assertEqual(float(item.detach().abs().max()),0.)
            self.assertTrue(torch.equal(cov[0],torch.eye(16,dtype=cov.dtype)))
            test_logits=rp.logits_of((path,cov,None),self.z.view(1,1,-1))
            self.assertEqual(float(test_logits.detach().item()),0.)

    def test_single(self):
        # One positive observation of a unit normal, damped by one half.
        mu,cov,(tau,eta)=rp.regress(self.p,self.data,self.one,1,False)
        d=math.sqrt(2/math.pi)
        t=d*d/(1-d*d)/2
        h=d/(1-d*d)/2
        self.assertAlmostEqual(float(tau[0,0]),t,places=13)
        self.assertAlmostEqual(float(eta[0,0]),h,places=13)
        self.assertAlmostEqual(float((self.z/4)@mu[0,0]),h/(1+t),places=13)
        self.assertAlmostEqual(float((self.z/4)@cov[0]@(self.z/4)),1/(1+t),places=13)
        for v in (tau,eta):
            self.assertEqual(float(v[0,1:].abs().max()),0.)

    def test_neutral_damping(self):
        # A warm inactive site phases out over the subsequent iterations.
        tau=torch.tensor([[1.,0.,0.]],dtype=torch.float64)
        eta=torch.tensor([[.7,0.,0.]],dtype=torch.float64)
        for learned in (True,False):
            mu,cov,(end_t,end_e)=rp.regress(self.p,self.data,self.uniform,4,learned,(tau,eta))
            self.assertLess(float((end_t.detach()-tau/16).abs().max()),2.e-13)
            self.assertLess(float((end_e.detach()-eta/16).abs().max()),2.e-13)

    def test_widening(self):
        # At a=1, biased sign masses need not retain the unit variance.
        # Calibrate a posterior with a small opposite-sign preference.
        a=np.ones((1,1,3))
        p=np.ones((1,1,8))
        p[:,:,:4]=1.9
        tau,eta,_,_,_,frac=eq.scalar_statistics(a,a,p)
        self.assertGreater(frac[0,0,0],1.)
        self.assertEqual(tau[0,0,0],0.)
        self.assertLess(eta[0,0,0],0.)

    def test_padding(self):
        both=self.data.expand(1,2,3,16)
        prob=torch.cat((self.one,self.uniform),1)
        for learned in (True,False):
            a,c,_=rp.regress(self.p,self.data,self.one,6,learned)
            b,g,s=rp.regress(self.p,both,prob,6,learned)
            self.assertLess(float((a-b).detach().abs().max()),1.e-11)
            self.assertLess(float((c-g).detach().abs().max()),1.e-11)
            self.assertLess(max(float(t[:,1:].detach().abs().max()) for t in s),1.e-11)

    def test_sign_reversal(self):
        test=self.data.expand(1,2,3,16)
        prob=torch.cat((self.one,self.uniform),1)
        a,c,s=rp.regress(self.p,test,prob)
        b,g,r=rp.regress(self.p,test,prob.flip(-1))
        for m,n in [(a,-b),(c,g),(s[0],r[0]),(s[1],-r[1])]:
            self.assertLess(float((m-n).detach().abs().max()),1.e-11)

    def test_balanced_correlated_price(self):
        # One homogeneous-request run, opposite slots 0, 1, 3 at multiplicities
        # 1, 2 and 3. A price centered at count three supports either 110 or 001.
        codes=np.array([[[255,511,1023]]])
        sites=torch.tensor(np.where(codes[...,None]&(1<<np.arange(16)),1.,-1.))
        counts=eq.FLAGS@np.array([1,2,3])
        prices=np.exp(np.maximum(-48.,-.5*((counts-3)*2.5/.28)**2))
        likelihood=torch.tensor(prices/prices.sum())[None,None]
        x=sites[0,0].numpy()/4
        c=x@x.T
        # P(sign1=sign2!=sign3) under a Gaussian prior, by the arcsine sign law.
        mass=.25+(math.asin(c[0,1])-math.asin(c[0,2])-math.asin(c[1,2]))/(2*math.pi)
        self.assertTrue(.11<mass<.12)
        post=mass/(mass+(1-mass)*prices[counts!=3].max())
        self.assertGreater(post,1-1.e-14)
        for rounds,learn in ((6,False),(48,False),(6,True)):
            m,v,(t,h)=rp.regress(self.p,sites,likelihood,rounds,learn)
            self.assertLess(float(m.detach().abs().max()),1.e-13)
            self.assertLess(float((v[0]-torch.eye(16)).detach().abs().max()),1.e-13)

    def test_double_identity(self):
        p=rp.initial()
        before=rp.token(p),rp.exact(p.values())
        with torch.no_grad():
            p['transform.0.weight'][0,0]+=1.e-15
        self.assertEqual(before[0],rp.token(p))
        self.assertNotEqual(before[1],rp.exact(p.values()))


if __name__=='__main__':
    unittest.main()
