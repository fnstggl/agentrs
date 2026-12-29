import unittest
import numpy as np
from belief import Session, prior, catalogue, identify, fit
from effect import initialize, loss_grad, relations, Network
from study import generate

class Learning(unittest.TestCase):
    def setUp(self):
        self.x,self.y=generate('practice',768,5)
    def test_derivative(self):
        p=initialize(901,9,3,'d')
        d=relations(self.x[:,:6]).astype(float)
        y=self.y[:,:6]
        val,g=loss_grad(p,d,y,4)
        for seed in range(6):
            rng=np.random.default_rng(seed)
            v=[rng.normal(size=t.shape) for t in p]
            calc=lambda e:loss_grad([a+e*b for a,b in zip(p,v)],d,y,4)[0]
            self.assertAlmostEqual((calc(1e-6)-calc(-1e-6))/2e-6,sum((a*b).sum() for a,b in zip(g,v)),places=6)
    def test_class_equivariance(self):
        perm=np.array([2,1,3,0])
        p=initialize(54)
        a,b=Network(p,self.x),Network(p,self.x)
        for i in range(4):
            a.see(np.full(5,i),self.y[:,i])
            b.see(np.full(5,i),perm[self.y[:,i]])
        np.testing.assert_allclose(a.forecast(),b.forecast()[:,:,perm],atol=1e-6)
        x,y=self.x[0],self.y[0]
        A,B=[identify(x,z,range(4),prior()) for z in (y,perm[y])]
        A.positive=A.positive.astype(float)
        B.positive=B.positive.astype(float)
        np.testing.assert_allclose(A.forecast(),B.forecast()[:,perm],atol=1e-6)
    def test_branches(self):
        p=initialize(54)
        a=Network(p,self.x)
        T=np.arange(20,32)
        a.see(np.zeros(5,int),self.y[:,0])
        b=a.branches(np.tile([5,6],(5,1)),T)
        a.see(np.full(5,6),np.full(5,3))
        np.testing.assert_allclose(a.forecast()[:,20:],b[:,1,3],atol=1e-6)
    def test_information(self):
        x,y=self.x[0],self.y[0]
        s=identify(x,y,range(5),prior())
        p=s.forecast()
        ent=lambda a:-(a*np.log(a)).sum(-1).mean()
        exp=ent(p[20:])
        for j in range(4):
            t=identify(x,y,range(5),prior())
            t.see(7,j)
            exp-=p[7,j]*ent(t.forecast()[20:])
        self.assertAlmostEqual(s.utility([7],range(20,32))[0],exp,places=5)
    def test_fit(self):
        m=fit(self.x,self.y)
        expected=sum(identify(x,y,range(16),prior()).counts() for x,y in zip(self.x,self.y))
        np.testing.assert_allclose(m.mass,expected,atol=1e-7)
        self.assertAlmostEqual(m.weights().sum(),1.)
        self.assertEqual(np.unique(np.packbits(catalogue()[0].astype('B'),axis=0),axis=1).shape[1],len(prior()))

if __name__=='__main__':unittest.main()
