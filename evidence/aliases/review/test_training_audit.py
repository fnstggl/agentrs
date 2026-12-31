"""Checks from already paid masks, with a separate NumPy calculation."""
from pathlib import Path
import unittest
import numpy as np
import torch

if __package__:
    from . import training_audit as a
else:
    import training_audit as a


def numpy_forward(rows,k,params):
    # Explicit pair-indexed means and character products in float64.
    words=np.array([r[0] for r in rows],dtype=int)
    truth=np.array([r[1][2:] for r in rows])
    flags=np.stack([np.where(words&(1<<j),1.,-1.) for j in range(12)],axis=2)
    pairs=np.stack([flags[:,:,i]*flags[:,:,j] for i,j in a.PAIRS],axis=2)
    basis=np.concatenate([np.ones((*words.shape,1)),flags,pairs],axis=2)
    s=basis[:,:k]
    moments=np.stack((s.sum(1),np.einsum('ijk,ij->ik',s,2*truth[:,:k]-1)),axis=-1)/np.sqrt(k)
    def linear(tag,z):
        return z@params[tag+'.weight'].T+params[tag+'.bias']
    def block(tag,*v):
        z=np.concatenate(v,axis=2)
        for key in ('0','2'):
            m=linear(tag+'.'+key,z)
            z=m/(1+np.exp(-m))
        return z
    prefix=moments[:,:1]
    nodes=moments[:,1:13]
    i,j=zip(*a.PAIRS)
    edges=block('pair',moments[:,13:],nodes[:,i]+nodes[:,j],
                abs(nodes[:,i]-nodes[:,j]),np.repeat(prefix,66,axis=1))
    near=np.stack([edges[:,[t for t,v in enumerate(a.PAIRS) if r in v]].mean(1)
                   for r in range(12)],axis=1)
    single=block('node',nodes,np.repeat(prefix,12,axis=1),near)
    pooled=block('center',prefix,edges.mean(1,keepdims=True),single.mean(1,keepdims=True))
    edges=block('cross',edges,single[:,i]+single[:,j],np.repeat(pooled,66,axis=1))
    nodes=block('single',single,np.repeat(pooled,12,axis=1))
    coef=np.concatenate((linear('offset',pooled),linear('node_out',nodes),
                        linear('edge_out',edges)),axis=1)[:,:,0]
    coef=np.tanh(coef/2.5)*2.5
    energy=np.einsum('bmc,bc->bm',basis[:,k:],coef)
    p=.0625+.875/(1+np.exp(-energy))
    loss=-np.mean(np.log(np.where(truth[:,k:],p,1-p)))
    return coef,loss


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows=a.unpack(Path('aliases'),'practice')[0][:8]
        cls.x=a.design()[torch.tensor([w for w,v in cls.rows])]
        cls.y=torch.tensor([v[2:] for w,v in cls.rows],dtype=torch.float32)

    def test_observations(self):
        for i,(w,v) in enumerate(self.rows):
            a.paid(i,[w,v])
            altered=v.copy()
            altered[-1]^=1
            with self.assertRaises(ValueError):
                a.paid(i,[w,altered])
            other=w.copy()
            other[3]^=1
            with self.assertRaises(ValueError):
                a.paid(i,[other,v])

    def test_loss_and_gradient(self):
        p=a.initial()
        loss,coef=a.criterion(p,self.x,self.y,14)
        grad=torch.autograd.grad(loss,list(p.values()))
        base={k:v.detach().numpy().astype(float) for k,v in p.items()}
        expected,nll=numpy_forward(self.rows,14,base)
        np.testing.assert_allclose(coef.detach().numpy(),expected,atol=2e-6,rtol=0)
        self.assertAlmostEqual(float(loss.detach()),nll,places=6)
        r=np.random.default_rng(93)
        for _ in range(3):
            d={k:r.normal(size=v.shape) for k,v in base.items()}
            directional=sum(np.sum(d[k]*g.detach().numpy()) for k,g in zip(p,grad))
            def value(t):
                return numpy_forward(self.rows,14,{k:v+t*d[k] for k,v in base.items()})[1]
            finite=(value(1.e-5)-value(-1.e-5))/2.e-5
            self.assertAlmostEqual(directional,finite,delta=2.e-6)

    def test_equivariance(self):
        p=a.initial()
        order=[8,3,7,1,4,5,11,2,6,10,0,9]
        perm=[0]+[1+i for i in order]+[13+a.PAIRS.index(tuple(sorted((order[u],order[v]))))
                                      for u,v in a.PAIRS]
        moments=a.statistics(self.x,self.y,14)
        plain=a.forward(p,moments)
        relabeled=a.forward(p,moments[:,perm])
        torch.testing.assert_close(plain[:,perm],relabeled,atol=2.e-6,rtol=0.)

    def test_support_only(self):
        px=self.x.clone()
        y=self.y.clone()
        px[:,14:]=0
        y[:,14:]=1-y[:,14:]
        self.assertTrue(torch.equal(a.statistics(self.x,self.y,14),a.statistics(px,y,14)))
        _,_,ix,label=a.draw(601,'shuffle')
        self.assertFalse(np.any(ix==label))
        self.assertTrue(np.array_equal(label,(ix+5000)%10000))


if __name__=='__main__':
    unittest.main()
