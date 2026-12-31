import numpy as np
import unittest
from . import axis,learn,practice
from .port import refit
from .inverse import ATOM


class Training(unittest.TestCase):
    def test_local_gradient(self):
        x,y=practice.buy(501,12,3)
        f,t,r=axis.practice(x,y)
        p=learn.init(9)
        cost,grad=learn.gradients(f,t,p)
        rng=np.random.default_rng(915)
        for _ in range(5):
            d=[rng.normal(size=v.shape) for v in p]
            def check(k):
                return learn.gradients(f,t,[w+k*s for w,s in zip(p,d)])[0]
            actual=(check(1.e-6)-check(-1.e-6))/2.e-6
            self.assertAlmostEqual(actual,sum((a*b).sum() for a,b in zip(grad,d)),places=7)

    def test_consequences(self):
        x,y=practice.buy(632,6,4)
        f,t,r=axis.practice(x,y)
        p,(f2,r2,b,a)=axis.propose(x[:,:16],y[:,:16])
        np.testing.assert_array_equal(f,f2)
        for i,(m,k) in enumerate(ATOM):
            for j in (0,9,32):
                v=x[0]@p[0,i,j]
                z=np.zeros_like(v)
                if k:
                    z[:,k:]=v[:,:-k]
                val=(v*v,v*v+z*z,(v-z)**2,(v+z)**2)[m]
                mat=np.column_stack((np.ones(128),val[:16].ravel()))
                head=np.linalg.lstsq(mat,y[0,:16].ravel(),rcond=None)[0]
                h,e=head
                # Rank-deficient constant hypotheses are scored with zero slope.
                pred=h+val*e
                self.assertAlmostEqual(np.mean(((y[0,:16]-pred[:16])/160)**2),r[0,i,j])
                if np.ptp(val[:16])>0:
                    self.assertAlmostEqual(np.log1p(np.mean(((y[0,16:]-pred[16:])/160)**2)),t[0,i,j])
        y[:,16:]+=2000
        alt,u,_=axis.practice(x,y)
        np.testing.assert_array_equal(f,alt)
        self.assertFalse(np.allclose(t,u))

    def test_equivariance(self):
        x,y=practice.buy(121,6,3)
        p,(f,*_)=axis.propose(x[:,:16],y[:,:16])
        pp,(ff,*_)=axis.propose(x[::-1,:16],y[::-1,:16])
        np.testing.assert_array_equal(p,pp[::-1])
        np.testing.assert_allclose(f,ff[::-1],atol=1e-12)
        # Resolve the eigenvector sign and reorder the +/- coordinate offers.
        perm=np.random.default_rng(1).permutation(12)
        u,(desc,*_)=axis.propose(x[:,:16,:,perm],y[:,:16])
        for a,b in zip(f.reshape(-1,33,18),desc.reshape(-1,33,18)):
            np.testing.assert_allclose(np.sort(a,0),np.sort(b,0),rtol=1e-6,atol=1e-6)
