"""Key invariances, disturbance, transfer and resumed updates."""
import unittest
import numpy as np
import torch
from . import train,network,practice,host,search,causal,reuse,choice,classroom,tutor


class Provenance(unittest.TestCase):
    def test_public(self):
        net=train.blank(20)[0]
        (n,x,y,ids,w),validate=practice.draw(999820,4)
        perm=np.random.default_rng(616).permutation(n)
        u=perm[x//4]*4+x%4
        with torch.no_grad():
            e,c=net(n,network.incidence(n,x,y))
            f,d=net(n,network.incidence(n,u,-y))
            torch.testing.assert_close(e,f[:,perm][:,:,perm],atol=1e-6,rtol=0)
            torch.testing.assert_close(c,d,atol=1e-6,rtol=0)
            r,_=net(n,network.incidence(n,x[:1],y[:1]))
            torch.testing.assert_close(e[:1],r,atol=1e-6,rtol=0)
            e0=choice.inputs(e.numpy()[:,0],x,y,np.ones((len(x),n),bool),True)
            self.assertTrue(torch.all(e0[:,:,4:]==0))
        validate()
        with self.assertRaises(ValueError):
            validate()

    def test_gradient(self):
        net,_,_=train.blank(341)
        (n,x,y,ids,w),validate=practice.draw(999821,4)
        v=network.incidence(n,x,y)
        target=torch.tensor(practice.gains(validate()))
        def loss():
            return (network.sample(net(n,v),ids)-target).square().mean()
        loss().backward()
        p=net.feature[0].weight
        q=p.grad.abs().argmax().item()
        actual=p.grad.view(-1)[q].item()
        self.assertGreater(abs(actual),1e-5)
        with torch.no_grad():
            t=p.view(-1)
            t[q]+=.002
            high=loss().item()
            t[q]-=.004
            low=loss().item()
        self.assertAlmostEqual((high-low)/.004,actual,delta=.0001)

    def test_packet(self):
        for k in ('Issue','Extend'):
            s,_=host.device(7542,k)
            payload=reuse.pack(s)
            self.assertEqual(len(payload),6)
            self.assertEqual(reuse.unpack(payload,list(range(24))),s[2][0])
            self.assertNotEqual(reuse.unpack(payload,list(range(24)),True),s[2][0])
        for a in (b'bad',bytes(6),bytes(range(1,7)),bytes([0,1,2,3,4,24])):
            with self.assertRaises(ValueError):
                reuse.unpack(a,list(range(24)))

    def test_edit(self):
        s,_=host.device(987,'Issue')
        q=search.pack(s)
        rng=np.random.default_rng(64)
        a=rng.integers(-2000,2000,(24,24),dtype=np.int16)
        w=a+a.T
        np.fill_diagonal(w,0)
        picks=causal.pick(s,dict(value=w.tobytes().hex()))
        def score(s):
            return sum(int(w[a,b])for g in s[2]for a in g for b in g if a<b)
        delta=[score(s)-score(search.unpack(z))for z in search.neighbors(q)[:-1]]
        self.assertEqual(picks['cut'][-1],max(delta))
        for i,j,d in picks.values():
            t=causal.swap(s,i,j)
            self.assertEqual(score(s)-score(t),d)
            self.assertEqual(causal.swap(t,i,j),s)

    def test_later_trials(self):
        obs,ask=classroom.setup(400,15,4)
        self.assertEqual(obs[-1].shape,(4,16,8))
        res=classroom.reward(np.full((4,8),4),ask())
        self.assertTrue(np.all(abs(res)<=1))
        with self.assertRaises(ValueError):
            ask()

    def test_step(self):
        net,ma,sq=train.blank(548)
        x=train.update(net,ma,sq,548,False,1)
        target=train.update(net,ma,sq,548,False,2)
        fresh,_,_=train.blank(548)
        self.assertEqual(x,train.update(fresh,*train.blank(548)[1:],548,False,1))
        self.assertNotEqual(x['after'],target['after'])
