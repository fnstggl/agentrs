"""Independent direct concatenation, finite differences and branch isolation."""
from pathlib import Path
import unittest

import numpy as np
import torch

from aliases.review.test_training_audit import numpy_forward

if __package__:
    from . import preference_audit as p
else:
    import preference_audit as p

c=p.c
a=p.a


def explicit(row,w,k):
    x,y=row
    future=list(range(22,30))
    def risk(extra):
        # Append the actual observed positions, including the same companion
        # on both sides. Use only the last eight slots to assess either path.
        indices=list(range(k))+extra+future
        paid=([x[j] for j in indices],y[:2]+[y[j+2] for j in indices])
        q,_=numpy_forward([paid],k+len(extra),w)
        flags=np.array([[1 if x[j]>>i&1 else -1 for i in range(12)] for j in future])
        z=q[0,0]+flags@q[0,1:13]
        for coeff,(i,j) in zip(q[0,13:],a.PAIRS):
            z+=coeff*flags[:,i]*flags[:,j]
        return np.mean((1/16+(7/8)/(1+np.exp(-z))-np.array(y[-8:]))**2)
    baseline=risk([])
    post=[risk([k+i]) for i in range(10)]
    result=[]
    for i in range(10):
        later=[post[j]-risk([k+j,k+i]) for j in ((i+9)%10,(i+5)%10)]
        result.append([baseline-post[i],sum(later)/2])
    return np.array(result)


def score_loss(weights,x,y):
    z=x
    for j in (0,2,4):
        z=z@weights[f'mlp.{j}.weight'].T+weights[f'mlp.{j}.bias']
        if j!=4:
            z=z/(1+np.exp(-z))
    z=z[:,:,0]
    return np.mean((z-z.mean(axis=1,keepdims=True)-y)**2)


class TestCredit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c.configure()
        cls.rows=a.unpack(Path('aliases'),'practice')[0][:18]
        cls.x=a.design()[torch.tensor([m for m,y in cls.rows])]
        cls.y=torch.tensor([y[2:] for m,y in cls.rows],dtype=torch.float32)
        cls.writer=a.initial()

    def test_direct(self):
        w={k:v.detach().numpy().astype(float) for k,v in self.writer.items()}
        for i,k in ((1,4),(7,8),(13,12)):
            actual=c.branches(self.writer,self.x[i:i+1],self.y[i:i+1],k)
            np.testing.assert_allclose(actual['advantages'][0].numpy(),
                                       explicit(self.rows[i],w,k),atol=5.e-7,rtol=0.)

    def test_denial(self):
        x,y=self.x,self.y
        baseline=c.branches(self.writer,x,y,8)
        altered=y.clone()
        altered[:,8:]=1-y[:,8:]
        scrambled=c.branches(self.writer,x,altered,8)
        for name in ('v','pred'):
            self.assertTrue(torch.equal(scrambled[name],baseline[name]))
        self.assertFalse(torch.equal(scrambled['advantages'],baseline['advantages']))
        gap=y.clone()
        gap[:,18:22]=1-gap[:,18:22]
        omitted=c.branches(self.writer,x,gap,8)
        self.assertTrue(all(torch.equal(omitted[k],v) for k,v in baseline.items()))
        # One changed answer must influence only its own immediate credit,
        # and only the two branches that buy it as companion plus its own.
        single=y.clone()
        single[:,10]=1-single[:,10]
        changed=c.branches(self.writer,x,single,8)
        affected=(changed['advantages']!=baseline['advantages']).any(0)
        self.assertEqual(torch.where(affected[:,0])[0].tolist(),[2])
        self.assertEqual(torch.where(affected[:,1])[0].tolist(),[2,3,7])

    def test_policy(self):
        data=c.branches(self.writer,self.x,self.y,8)
        inp=(data['v'],data['advantages'])
        _,_,x,y,_=p.examples('delayed',inp,inp)
        _,_,blind,_,_=p.examples('blind',inp,inp)
        self.assertTrue(torch.equal(blind[:,:,0],x[:,:,0]))
        self.assertEqual(torch.count_nonzero(blind[:,:,1:]),0)
        _,_,_,rotated,_=p.examples('rotated',inp,inp)
        self.assertTrue(torch.equal(torch.roll(y,3,1),rotated))
        model=p.init()
        loss=(p.center(p.logits(model,x))-y).square().mean()
        gradient=torch.autograd.grad(loss,list(model.values()))
        w={k:v.detach().numpy().astype(float) for k,v in model.items()}
        xx=x.numpy().astype(float)
        yy=y.numpy().astype(float)
        self.assertAlmostEqual(float(loss.detach()),score_loss(w,xx,yy),delta=1.e-6)
        rng=np.random.default_rng(179)
        for _ in range(3):
            d={k:rng.standard_normal(v.shape) for k,v in w.items()}
            expected=sum(np.sum(d[name]*g.numpy()) for name,g in zip(w,gradient))
            def evaluate(step):
                return score_loss({k:u+step*d[k] for k,u in w.items()},xx,yy)
            numeric=(evaluate(1.e-5)-evaluate(-1.e-5))/2.e-5
            self.assertAlmostEqual(expected,numeric,delta=2.e-6)


if __name__=='__main__':
    unittest.main()
