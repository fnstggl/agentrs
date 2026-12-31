import unittest
import torch
from lab.select_writes import initialize,policy,loss
from .options import lesson
from .retain import batch


class Policy(unittest.TestCase):
    def test_mass(self):
        net = initialize()
        x,idx,y = batch([lesson(3),lesson(4)],'live')
        p = policy(*net(x),idx)
        same = idx[:,:,0]==idx[:,:,1]
        self.assertTrue(torch.all(p[same][:,[1,2,5,6]]==0))
        torch.testing.assert_close(p.sum(-1),torch.ones_like(p[:,:,0]))
        self.assertTrue(((p*y).sum(-1)>0).all())
        loss(net,x,idx,y).backward()
        self.assertGreater(float(net.temporal[0].weight.grad.abs().sum()),0.)
        self.assertGreater(float(net.edges.embed[0].weight.grad.abs().sum()),0.)

    def test_joint(self):
        p = policy(torch.zeros((1,9,9)),torch.zeros((1,9)),torch.tensor([[[2,2,1],[2,4,3]]]))
        self.assertEqual(p[0,0].tolist(),[.25,0,0,.25,.25,0,0,.25])
        self.assertEqual(p[0,1].tolist(),[.125]*8)

    def test_held(self):
        rows = [lesson(i) for i in range(40,60)]
        x,idx,a = batch(rows,'live')
        other,i,b = batch(rows,'shuffled')
        self.assertTrue(torch.equal(x,other) and torch.equal(i,idx))
        self.assertTrue(torch.equal(a.roll(10,0),b) and not torch.equal(a,b))
        rows[0]['forecast'][0][0] ^= 1
        with self.assertRaises(ValueError):
            batch(rows,'live')
