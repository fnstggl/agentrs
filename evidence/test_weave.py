import unittest
from weave_trial import *
from swm2.v3gpu.weave import catalogue,evaluate,trees


class TestRouting(unittest.TestCase):
    def setUp(self):
        g=torch.Generator().manual_seed(334)
        self.x=torch.randn(152,5,generator=g)
        self.y=torch.randn(152,generator=g)
        self.bank=(A.Bank(torch.randn(1,8,generator=g),torch.tensor([True])),
                   F.E.B.Piece(torch.randn(1,9,generator=g),50))
        self.axis=torch.tensor([.8,.6])

    def test_programs(self):
        cat=catalogue(5,(2,3,4))
        self.assertEqual([len(list(trees(tuple(range(i))))) for i in [2,3,4]],[2,8,40])
        self.assertEqual(len(set(cat[1])),5320)
        screen,emit,bias=Routing.empty().prepare(self.bank,5)
        self.assertFalse(bias.any())
        x=self.x[:11]
        val=evaluate(self.bank,x,F.E.universal()[:1],cat)[0]
        for j in range(0,len(val),101):
            p=emit(j)
            torch.testing.assert_close(F.C.evaluate(p,x),val[j],atol=2.e-6,rtol=2.e-5)
        rank,n=screen(x,self.y[:11])
        self.assertEqual(n,61600)
        self.assertEqual(len(rank),21280)
        self.assertTrue((rank<=A.fit(val,self.y[:11],.03)[0]).all())

    def test_side(self):
        # Generate a clean demonstration directly using known executable weights.
        m=Routing.empty()
        x=self.x
        _,emit,_=m.prepare(self.bank,5)
        cat=catalogue(5,(2,3,4))
        for side,t in enumerate([(0,(1,0,1),2),(0,2,(1,0,1))]):
            y=F.C.evaluate(emit(cat[1].index(t)),x)
            revised,k=m.observe(self.bank,x,y)
            self.assertEqual(k,13440)
            self.assertGreater(float(revised.counts[0,1,side]),.99)
        self.assertEqual(float(m.counts.sum()),0)

    def test_blindness(self):
        a=trial(self.bank,self.axis,Routing.empty(),self.x,self.y)
        ids=a['ids']
        self.y[[j for j in range(8,152) if j-8 not in ids]]=1.e3
        self.x[56:]=-500
        b=trial(self.bank,self.axis,Routing.empty(),self.x,self.y)
        for k in ('ids','trees','trace'):
            self.assertEqual(a[k],b[k])
        c=trial(self.bank,self.axis,Routing.empty(),self.x,self.y,restart=ids)
        self.assertEqual(c['fits'],143180)
        self.assertEqual(c['trace'],[])
