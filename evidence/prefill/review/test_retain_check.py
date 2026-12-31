"""Adverse and analytic fixtures on the delayed policy."""
import unittest
from math import log
import torch
if __package__:
    from . import retain_check as t
else:
    import retain_check as t


class Delayed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_repeat_derivative(self):
        link=torch.tensor([[[log(3.)]]],dtype=torch.float64,requires_grad=True)
        update=torch.tensor([[0.]],dtype=torch.float64,requires_grad=True)
        idx=torch.zeros((1,1,3),dtype=torch.int64)
        weights=t.distribution((link,update),idx)
        torch.testing.assert_close(weights.flatten(),torch.tensor([.125,0,0,.375]*2,dtype=torch.double))
        reward=torch.zeros_like(weights)
        reward[...,7]=1
        live,p=t.objective(weights,reward,'live')
        self.assertAlmostEqual(p.item(),.375)
        self.assertAlmostEqual(live.item(),.625-.15*log(.375))
        dx,dy=torch.autograd.grad(live,(link,update))
        self.assertAlmostEqual(dx.item(),-(1+.15/.375)*.5*.75*.25)
        self.assertAlmostEqual(dy.item(),-(1+.15/.375)*.75*.25)

    def test_independent_bits(self):
        e=torch.tensor([[[0.],[log(3.)]]],dtype=torch.float64)
        update=torch.zeros((1,1),dtype=torch.float64)
        idx=torch.tensor([[[0,1,0]]])
        p=t.distribution((e,update),idx)
        torch.testing.assert_close(p.flatten(),torch.tensor([.0625,.1875,.0625,.1875]*2,dtype=torch.double))
        torch.testing.assert_close(p,t.enumeration((e,update),idx))
        reward=torch.zeros_like(p)
        reward[...,6]=1
        self.assertAlmostEqual(t.objective(p,reward,'predictive')[0].item(),-log(.0625))

    def test_incompatible_shift(self):
        idx=torch.zeros((20,1,3),dtype=torch.int64)
        x=torch.zeros((20,1,1),requires_grad=True)
        y=torch.zeros((20,1,8))
        y[10:,:,1]=1
        y[:10,:,0]=1
        _,_,rotated=t.rotated((x,idx,y))
        self.assertEqual(t.reward_support(idx,rotated)['no_success'],10)
        weights=t.distribution((x,x[:,:,0]),idx)
        loss,_=t.objective(weights[:10],rotated[:10],'shuffled')
        self.assertEqual(torch.autograd.grad(loss,x)[0].abs().max().item(),0.)

    def test_blindness(self):
        p=t.init()
        x=torch.zeros((1,9,9,14))
        y=x.clone()
        y[...,0]=1.
        for a,b in zip(t.outputs(p,'blind',x),t.outputs(p,'blind',y),strict=True):
            torch.testing.assert_close(a,b,rtol=0.,atol=0.)


if __name__=='__main__':
    unittest.main()
