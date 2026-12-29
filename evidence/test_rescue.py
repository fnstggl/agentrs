import unittest
from weave_trial import *
from swm2.v3gpu.rescue import rescue


class TestRetention(unittest.TestCase):
    def test_response(self):
        order=list(range(8))
        prior=list(range(8,16))
        weights=torch.ones(16)/16
        pred=torch.arange(8).repeat_interleave(2).float()
        for j in (1,4,7):
            out=rescue(order,prior,weights,pred,torch.tensor(float(j)),.005,8)
            self.assertEqual(set(out),set(range(6))|{8,8+j})
        self.assertEqual(order,list(range(8)))

    def test_repeated_refresh(self):
        g=torch.Generator().manual_seed(83)
        x=torch.randn(152,5,generator=g)
        y=torch.randn(152,generator=g)
        ops=(A.Bank(torch.randn(1,8,generator=g),torch.tensor([False])),
             F.E.B.Piece(torch.randn(1,9,generator=g),42))
        def go():
            h=host(x,y)
            p=F.Explore(torch.tensor([.6,.8]),routing=Routing.empty(),retain=rescue,
                        refresh=2,inquire=Ask('product'),exporter=Quantiles())
            a,t,c=r.E.research_episode(ops,h,4,None,policy=p)
            self.assertEqual(c['fits'],3*61600+5*4000)
            return [v['row'] for v in t],r.E.deploy(a,h,None,None,x[56:])
        ids,out=go()
        y[[i for i in range(8,152) if i-8 not in ids]]=2000
        ids2,out2=go()
        self.assertEqual(ids,ids2)
        self.assertTrue(torch.equal(out,out2))
