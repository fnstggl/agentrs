import unittest
import numpy as np
import torch
from lab.induce import initialize,schema,describe,loss
from lab.context_credit import trace,ACTIONS,observations


class Training(unittest.TestCase):
    def setUp(self):
        self.x = np.array([observations(j)[:16] for j in (77230,77231)])
        self.z = torch.tensor(self.x,dtype=torch.float32).permute(0,3,1,2)
        self.y = self.z[:,1]+self.z[:,4]

    def test_features(self):
        a,r,p = describe(self.z,self.y)
        self.assertEqual(a.shape,(2,135,58))
        for j,t in enumerate(ACTIONS):
            for i in range(2):
                np.testing.assert_array_equal(p[i,j].numpy(),trace(t,self.x[i]))
        b,s,_ = describe(self.z,-self.y)
        torch.testing.assert_close(a,b,rtol=0.,atol=0.)
        self.assertEqual(r.shape,(135,6))
        net = initialize('live')
        torch.testing.assert_close(net(a,r)[:1],net(b[:1],s),atol=1.e-6,rtol=0.)

    def test_permutation(self):
        permutation = [5,0,3,2,4,1]
        a,r,_ = describe(self.z,self.y)
        b,s,_ = describe(self.z[:,permutation],self.y)
        net = initialize('live')
        score = net(a,r)
        permuted = net(b,s)
        ops,i,j,_ = schema(6)
        keys = list(zip(ops.tolist(),i.tolist(),j.tolist()))
        for k,(op,x,y) in enumerate(keys):
            u,v = permutation[x],permutation[y]
            if op >= 6 and op!=7 and u>v:
                u,v = v,u
            torch.testing.assert_close(score[:,keys.index((op,u,v))],permuted[:,k],atol=2.e-6,rtol=0.)

    def test_gradient(self):
        net = initialize('live').double()
        a,r,_ = describe(self.z,self.y)
        reward = torch.arange(135).expand(2,-1).double()
        def obj():
            return loss(net,a.double(),r.double(),reward)
        obj().backward()
        p = net.update.weight_ih
        self.assertGreater(p.grad.abs().max().item(),1.e-6)
        j = int(p.grad.abs().argmax())
        eps = 1.e-5
        with torch.no_grad():
            v = p.view(-1)
            v[j] += eps
            pos = obj().item()
            v[j] -= 2*eps
            neg = obj().item()
        self.assertAlmostEqual(p.grad.flatten()[j].item(),(pos-neg)/(2*eps),places=8)
