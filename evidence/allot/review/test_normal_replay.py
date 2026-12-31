"""Separate arithmetic and finite differences on small public practice records."""
from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from . import normal_inputs as a, normal_replay as b
else:
    import normal_inputs as a, normal_replay as b


def numpy_recurrence(parameters,arrays,steps):
    ids,probability,questions,answers=arrays
    def signs(items):
        return 2*np.unpackbits(items.astype('<u2').view('u1'),axis=-1,bitorder='little').reshape(
            (*items.shape,16)).astype(float)-1
    x=signs(ids)
    query=signs(questions)
    binary=a.FLAGS
    p=probability.astype(float)
    fixed=2*(p@binary)-1
    v=np.zeros((len(ids),16))
    hidden=np.zeros((*ids.shape,16))
    def linear(value,name,bias):
        return value@parameters[name].T+parameters[bias]
    def sigmoid(logits):
        return 1/(1+np.exp(-logits))
    path=[]
    for step in range(steps):
        projection=np.einsum('bnka,ba->bnk',x,v)
        evidence=np.maximum(p,1.e-20)*np.exp((projection*1.8)@binary.T)
        evidence/=evidence.sum(axis=-1,keepdims=True)
        implied=2*(evidence@binary)-1
        direct=np.tanh(.9*projection)
        delta=implied-direct
        g=np.stack([fixed,np.abs(fixed),projection,direct,implied,delta,
                    np.abs(delta),fixed*projection,np.full_like(fixed,step/3)],-1)
        i_r,i_z,i_n=np.split(linear(g,'cell.weight_ih','cell.bias_ih'),3,axis=-1)
        h_r,h_z,h_n=np.split(linear(hidden,'cell.weight_hh','cell.bias_hh'),3,axis=-1)
        reset=sigmoid(i_r+h_r)
        keep=sigmoid(i_z+h_z)
        proposal=np.tanh(i_n+reset*h_n)
        hidden=keep*hidden+(1-keep)*proposal
        msg=delta+linear(hidden,'update.weight','update.bias')[...,0]
        move=np.einsum('bnka,bnk->ba',x,msg)/np.sqrt(ids.shape[1]*ids.shape[2])
        v=move+2*parameters['strength']*v
        v/=np.maximum(1.e-6,np.linalg.norm(v,axis=-1,keepdims=True))
        path.append(np.einsum('bqa,ba->bq',query,v))
    scores=np.stack(path)*np.clip(np.exp(parameters['temperature']),.1,10.)
    return scores,np.logaddexp(0.,scores*(1-2*answers)).mean()


class TestNormal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        b.configure()
        cls.rows=[a.recorded(i)[0] for i in range(1,20) if i%10]
        cls.arrays=a.encode(cls.rows)[0]

    def test_masks(self):
        self.assertEqual(a.verify_rules(Path('allot')),224)
        z,p,q,y=b.prepare(self.arrays)
        for i,(mode,x,prices) in enumerate(self.rows):
            for j,word in enumerate(x[24:]):
                req,slot=word[0][0],word[1][0]
                r=[1-2*(req>>k&1) for k in range(8)]
                s=[2*(slot>>k&1)-1 for k in range(8)]
                self.assertEqual(q[i,j].tolist(),r+s)
            self.assertTrue(torch.equal(z[i,0,0],z[i,0,2]))
            self.assertTrue(torch.equal(p[i,0].reshape(2,4)[:,0],p[i,0].reshape(2,4)[:,3]))

    def test_prefix(self):
        other=deepcopy(self.rows)
        for _,x,y in other:
            y[24:]=[0.]*8
        arrays=a.encode(other)[0]
        for expected,actual in zip(self.arrays[:3],arrays[:3]):
            np.testing.assert_array_equal(expected,actual)
        self.assertFalse(np.array_equal(self.arrays[3],arrays[3]))
        aligned=b.prepare(self.arrays)
        rotated=b.prepare(self.arrays,True)
        for v,w in zip(aligned[:3],rotated[:3]):
            self.assertTrue(torch.equal(v,w))
        self.assertTrue(torch.equal(aligned[3].roll(1,0),rotated[3]))

    def test_gradient(self):
        z,p,q,y=b.prepare(self.arrays)
        model=b.parameters()
        trainable={k:v for k,v in model.items() if v.requires_grad}
        base={k:v.detach().numpy().astype(float) for k,v in trainable.items()}
        rng=np.random.default_rng(914085)
        for steps in (1,4):
            scores=b.forward(model,z,p,q,steps)
            loss=F.binary_cross_entropy_with_logits(scores,y.unsqueeze(0).expand_as(scores))
            derivatives=torch.autograd.grad(loss,list(trainable.values()))
            reference,value=numpy_recurrence(base,self.arrays,steps)
            np.testing.assert_allclose(reference,scores.detach().numpy(),atol=5.e-6,rtol=1.e-6)
            self.assertAlmostEqual(value,float(loss.detach()),delta=1.e-6)
            for _ in range(3):
                direction={k:rng.normal(size=v.shape) for k,v in base.items()}
                def evaluate(h):
                    trial={k:v+h*direction[k] for k,v in base.items()}
                    return numpy_recurrence(trial,self.arrays,steps)[1]
                estimate=(evaluate(1.e-5)-evaluate(-1.e-5))/2.e-5
                true=sum(np.sum(direction[k]*g.numpy()) for k,g in zip(base,derivatives))
                self.assertAlmostEqual(estimate,true,delta=2.e-5)


if __name__=='__main__':
    unittest.main()
