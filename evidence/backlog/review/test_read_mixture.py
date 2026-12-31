"""Small information and intervention checks for the full-sequence learner."""
import os
from fractions import Fraction
from itertools import product
import unittest
import numpy as np
if __package__:
    from . import read_mixture as reader
else:
    import read_mixture as reader


class Mixture(unittest.TestCase):
    def test_conditioning(self):
        y=np.array([1,1,-1,-1]+[1]*8)
        a=np.zeros((12,13),dtype=int)
        a[1,1]=2
        a[2:5,1:3]=[1,2]
        a[5,2]=1
        def likelihood(u,v):
            return Fraction((10+2*u)*(10-2*v-u)**2*(10+2*v+u)*(10+v),10**5)
        labels=(-2,-1,1,2)
        actual=sum(likelihood(u,v) for u,v in product(labels,repeat=2))/16
        first=sum(likelihood(u,0) for u in labels)/4
        second=sum(likelihood(0,v) for v in labels)/4
        corrected=reader.rational(np.zeros(33),a,y)
        self.assertEqual(first*second,corrected)
        self.assertNotEqual(actual,corrected)
        a[:,2]=0
        self.assertEqual(reader.rational(np.zeros(33),a,y),first)

    def test_one_latent_path(self):
        prior=np.log([[.5,.5]])
        word1=np.log([[1.5,.5]])
        word2=np.log([[.5,1.5]])
        joint=reader.joint_value(prior,word1+word2)
        redrawn=reader.joint_value(prior,word1)+reader.joint_value(prior,word2)
        self.assertAlmostEqual(float(np.exp(joint[0])),.75)
        self.assertAlmostEqual(float(np.exp(redrawn[0])),1.)

    def test_gradient(self):
        r=np.random.default_rng(1216424)
        x=r.normal(size=(20,6,44))
        base=r.normal(size=(20,6))
        total=r.normal(size=(20,6))*5
        w=reader.state(27)[0,0]
        pred,_=reader.infer(w,(x,base))
        np.testing.assert_array_equal(pred,reader.normalize(base))
        w[45]=r.normal(size=48)*.1
        self.assertLess(reader.derivative_check(w,(x,base),total),1e-8)
        _,grad=reader.objective(w,(x,base),np.ones((20,6)))
        self.assertLess(float(abs(grad).max()),1.e-13)

    @unittest.skipUnless(os.environ.get('MIX_READ'),'compiled reader required')
    def test_replay(self):
        lib=reader.library(os.environ['MIX_READ'])
        rng=reader.rb.inputs(4986,0)
        x,y=next(rng)
        rows,loads,scores,_=reader.estimate(lib,2,x,y)
        full,blind=(reader.transform(rows,scores,v) for v in (0,1))
        altered=rows.copy()
        altered[...,:27]+=1.
        check=reader.transform(altered,scores+1.,True)
        for left,right in zip(blind,check):
            np.testing.assert_array_equal(left,right)
        u,v=next(rng)
        a=reader.rb.matrix(lib,u,v)
        response=(a@loads[:,:,1:,None])[...,0]
        r=np.log1p(response*v.reshape(100,1,96)/10.).sum(-1)
        mutated=v.copy()
        mutated[:,:,7:]*=-1
        b=reader.rb.matrix(lib,u,mutated)
        np.testing.assert_array_equal(a.reshape(100,6,8,12,13)[:,:,:,:8],
                                      b.reshape(100,6,8,12,13)[:,:,:,:8])
        data=(full,blind,r)
        s=reader.state(0)
        reader.cycle(0,0,s,data,data)
        saved=s.tobytes()
        expected=reader.cycle(0,1,s,data,data)
        resumed=np.frombuffer(saved,np.float64).copy().reshape(s.shape)
        self.assertEqual(reader.cycle(0,1,resumed,data,data),expected)
        self.assertEqual(s.tobytes(),resumed.tobytes())


if __name__=='__main__':
    unittest.main()
