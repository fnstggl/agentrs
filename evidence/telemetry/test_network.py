"""Synthetic fixtures only. No access to practice, donor or receiver records."""
import unittest
from random import Random

import torch

from .interface import OPEN
from .network import public, losses, Propose, restore, serialize
from .train import ready


class Update(unittest.TestCase):
    def setUp(self):
        ready()
        torch.manual_seed(901)
        r = Random(83041)
        x = [list(map(list,OPEN))+[[r.randrange(65536) for _ in range(8)]
                               for _ in range(14)] for _ in range(4)]
        y = [[[0]*8,[1]*8]+[[r.randrange(2) for _ in range(8)] for _ in range(14)] for _ in x]
        self.a,self.b = public(x,y)
        self.net = Propose()

    def test_equivariance(self):
        order = torch.randperm(120)
        a,b = self.net(self.a,self.b)
        x,y = self.net(self.a[:1,:,:,order],self.b[:1])
        torch.testing.assert_close(a[:1,:,order],x)
        torch.testing.assert_close(b[:1],y)

    def test_future_block(self):
        k = torch.full((4,),8)
        early = self.net(self.a,self.b,keep=k)
        altered = self.a.clone()
        altered[:,:,48:,:] = 1-altered[:,:,48:,:]
        late = self.b.clone()
        late[:,48:] = 1-late[:,48:]
        before = self.net(altered,late,keep=k)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,early)))
        self.assertFalse(torch.equal(self.net(altered,late)[0],self.net(self.a,self.b)[0]))
        self.assertTrue(torch.equal(restore(serialize(self.net))(self.a,self.b)[0],
                                    self.net(self.a,self.b)[0]))

    def test_direction(self):
        net = self.net.double()
        u,v = self.a.double(),self.b.double()
        lab = torch.rand((4,120),dtype=torch.double)
        clock = torch.rand((4,),dtype=torch.double)
        def loss():
            edge,mode = losses(*net(u,v),lab,clock)
            return edge+.2*mode
        loss().backward()
        pars = list(net.parameters())
        dirs = [torch.randn_like(p) for p in pars]
        predicted = sum((p.grad*d).sum().item() for p,d in zip(pars,dirs))
        with torch.no_grad():
            def shift(delta):
                for p,d in zip(pars,dirs):
                    p.add_(delta*d)
                return float(loss())
            actual = (shift(1.e-6)-shift(-2.e-6))/2.e-6
        self.assertGreater(abs(predicted),1.e-5)
        self.assertLess(abs(predicted-actual),1.e-8)
