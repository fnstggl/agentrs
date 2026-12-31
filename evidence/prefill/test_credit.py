import unittest
import torch
from lab.link_credit import conditional,initialize,loss,features,scores
from .small import investigate
from .lessons import lesson
from .learn import batch


class TestEffects(unittest.TestCase):
    def test_scope(self):
        port = investigate(0)
        port([1])
        port([1,12])
        with self.assertRaises(Exception):
            port([0,70])

    def test_effects(self):
        rows = [lesson(i) for i in range(20)]
        x,w,r,y = batch(rows,'live')
        a,b,c,z = batch(rows,'shuffled')
        self.assertTrue(torch.equal(x,a) and torch.equal(w,b) and torch.equal(r,c))
        self.assertTrue(torch.equal(y.roll(10,0),z) and not torch.equal(y,z))
        rows[0]['y'][4] ^= 1
        with self.assertRaises(Exception):
            batch(rows,'live')

    def test_mask(self):
        score = torch.randn(2,4,4,requires_grad=True)
        y = torch.tensor([[[1,0,0,1],[0,0,0,0]],[[0,1,1,0],[0,0,1,0]]]).float()
        terms = [torch.nn.functional.softplus(score[b,j,k]*(1-2*e[k]))
                 for b,m in enumerate(y) for e in m for j in range(4) if e[j]
                 for k in range(4) if k!=j]
        obj = conditional(score,y)
        torch.testing.assert_close(obj,torch.stack(terms).mean())
        obj.backward()
        self.assertEqual(float(score.grad.diagonal(dim1=1,dim2=2).abs().sum()),0.)

    def test_symmetry(self):
        x,w,r,y = batch([lesson(0),lesson(1)],'live')
        net = initialize()
        e,a,b = net(x)
        p,q = torch.randperm(9),torch.randperm(9)
        d,f,g = net(x[:,p][:,:,q])
        torch.testing.assert_close(e[:,p][:,:,q],d)
        torch.testing.assert_close(a[:,p][:,:,p],f)
        torch.testing.assert_close(b[:,q][:,:,q],g)
        torch.testing.assert_close(e[:1],net(x[:1])[0])
        obj = loss(net,x,w,r,y)
        obj.backward()
        self.assertGreater(float(net.readers.message.weight.grad.abs().sum()),0.)

    def test_control(self):
        x,w,r,y = batch([lesson(21)],'live')
        net = initialize('individual')
        other = x.clone()
        other[0,0,0] += 1
        self.assertTrue(torch.equal(net(x)[0][:,1:],net(other)[0][:,1:]))
        other = x.clone()
        other[:,:,:,2] += 1
        blind = initialize('blind')
        self.assertTrue(torch.equal(blind(x)[0],blind(other)[0]))

    def test_sizes(self):
        for i in (0,20,40):
            a = lesson(i)
            n = 3*a['slots']
            self.assertEqual(features(a['x'],a['y'],a['slots']).shape,(n,n,14))
            self.assertEqual(scores(initialize(),a['x'],a['y'])[0][0].shape,(21,21))
