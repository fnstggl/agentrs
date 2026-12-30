import unittest
import torch
import numpy as np
from lab.pair_credit import PairValue,pack
from . import host,local,pair,sim


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h=4624231
        w,c=host.draw(h)
        cls.w=w
        ask=host.instrument(c['lag'][0],w,c['lag'][1],host.noise(h,True))
        cls.rows=[[x,ask(x)] for x in host.stream(h,'fixture',32)]
        cls.g=np.array(c['mix'][0])
        cls.s=pair.propose(cls.rows[:16],w,True,cls.g)
        cls.y,cls.bill=pair.resolve(cls.s,cls.rows[16:],w,True)
        torch.manual_seed(188)
        _,meta,_,link=cls.s.context
        cls.net=PairValue(meta.shape[1],link.shape[1])

    def test_blind(self):
        self.assertEqual(self.s.spent['proposals'],673)
        self.assertEqual(self.bill['branches'],481)
        self.assertEqual(self.bill['purchases'],16)
        data=self.rows[:16]+self.rows[:16]
        copy=pair.propose(data[:16],self.w,True,self.g)
        for a,b in zip(copy.context,self.s.context):
            np.testing.assert_equal(a,b)
        alternative,_=pair.resolve(copy,data[16:],self.w,True)
        self.assertFalse(np.array_equal(alternative[-1],self.y[-1]))
        # Tie every target back to a separately generated graph.
        trial=sim.Trial(self.rows[:16],self.w,True)
        _,log=local.slate(trial,self.g)
        self.assertEqual(log['options'],self.s.tokens.reshape(8,4).tolist())
        opp=local.opportunity(sim.Trial(self.rows[16:],self.w,True),self.g,log)
        norm=max(1.,-opp['old'])
        np.testing.assert_allclose(self.y[-1],np.array(opp['gain'])/norm,atol=2e-7)
        np.testing.assert_allclose(self.y[1],np.array(opp['interaction'])/norm,atol=2e-7)

    def test_invariance(self):
        x,meta,p,l=self.s.context
        rng=np.random.default_rng(5)
        order=rng.permutation(len(x))
        permuted=(x[order],meta[order],np.argsort(order)[p[:,::-1]],l)
        with torch.no_grad():
            raw=self.net(*pack([self.s.context]))
            combined=self.net(*pack([permuted,self.s.context]))
            for a,b in zip(raw,combined):
                torch.testing.assert_close(a[0],b[1])
            torch.testing.assert_close(raw[-1][0],combined[-1][0])
        # The interaction estimate is removed, no new weights or measurements.
        with torch.no_grad():
            no=self.net(*pack([self.s.context]),interaction=False)
            torch.testing.assert_close(raw[-1]-raw[1],no[-1])

    def test_clean_losses(self):
        x=pair.propose(self.rows[:8],self.w,False,self.g)
        self.assertFalse(np.any(np.all(sim.FEED[x.tokens]==self.g[sim.DEST[x.tokens]],1)))

    def test_gradient(self):
        x=pack([self.s.context])
        y=pack([self.y])
        self.net.zero_grad()
        t=self.net.loss(x,y)
        t.backward()
        for module in (self.net.fold,self.net.update,self.net.joint):
            self.assertGreater(sum(float(k.grad.abs().sum()) for k in module.parameters()),1.e-8)
        change=self.net.joint[-1].bias
        with torch.no_grad():
            eps=.001
            change.add_(eps)
            a=self.net.loss(x,y)
            change.sub_(2*eps)
            b=self.net.loss(x,y)
            change.add_(eps)
            self.assertAlmostEqual(float((a-b)/(2*eps)),float(change.grad[0]),delta=.001)


if __name__=='__main__':
    unittest.main()
