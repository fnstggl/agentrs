"""Independent analytic and finite-difference checks for the one-axis reader."""
import unittest
import numpy as np
if __package__:
    from . import training_read as q
else:
    import training_read as q


def objective(features,target,theta):
    mat=features.reshape(len(features),-1,18)
    noise=np.exp(-4*mat[:,:,1])
    p=.15/noise.shape[1]+.85*(noise/noise.sum(1,keepdims=True))
    w,b,v=theta
    prediction=np.einsum('ijk,k->ij',np.tanh(mat@w+b),v[:,0])
    diff=prediction-target.reshape(prediction.shape)
    # Direct enumeration of pairwise squared prediction differences.
    pairwise=diff[:,:,None]-diff[:,None,:]
    weights=p[:,:,None]*p[:,None,:]
    return np.sum(pairwise**2*weights)/(2*len(features))


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x,cls.y=[w[:3] for w in q.generate(611300,0)]
        cls.p,cls.g,cls.b,cls.f,cls.r=q.prefix(cls.x[:,:16],cls.y[:,:16])
        cls.t=q.outcomes(cls.x[:,16:],cls.y[:,16:],cls.p,cls.g,cls.b)

    def test_all_factors(self):
        for i in range(len(self.x)):
            for k in range(13):
                lag=(k-1)%4+1 if k else 0
                for j,v in enumerate(self.p[i,k]):
                    u=self.x[i]@v
                    z=np.zeros_like(u)
                    if k:
                        z[:,lag:]=u[:,:-lag]
                    signal=u*u+z*z
                    if k>=5:
                        signal=(u-z)**2 if k<=8 else (u+z)**2
                    vectors=np.column_stack([np.ones(256),signal.ravel()])
                    y=self.y[i].ravel()
                    if np.ptp(signal[:16])==0:
                        coeff=[y[:128].mean(),0]
                    else:
                        coeff=np.linalg.lstsq(vectors[:128],y[:128],rcond=None)[0]
                    errors=((vectors@coeff-y)/160)**2
                    self.assertAlmostEqual(errors[:128].mean(),self.r[i,k,j],places=9)
                    self.assertAlmostEqual(np.log1p(errors[128:].mean()),self.t[i,k,j],places=9)

    def test_reward_and_sign(self):
        y=self.y.copy()
        y[:,16:]+=12345
        f,t,r=q.batch(self.x,y)
        self.assertTrue(np.array_equal(f,self.f) and np.array_equal(r,self.r))
        self.assertFalse(np.allclose(t,self.t))
        f,t,r=q.batch(self.x,-self.y)
        np.testing.assert_allclose(f,self.f,atol=1e-11)
        np.testing.assert_allclose(t,self.t,atol=1e-11)
        np.testing.assert_allclose(r,self.r,atol=1e-11)

    def test_permutation(self):
        perm=np.random.default_rng(84205).permutation(12)
        p,g,b,f,r=q.prefix(self.x[:,:16,:,perm],self.y[:,:16])
        t=q.outcomes(self.x[:,16:,:,perm],self.y[:,16:],p,g,b)
        for i,k in np.ndindex(self.f.shape[:2]):
            sign=1 if np.array_equal(p[i,k,:9],self.p[i,k,:9][:,perm]) else -1
            loc=np.r_[np.arange(9),perm+(9 if sign==1 else 21),perm+(21 if sign==1 else 9)]
            np.testing.assert_array_equal(p[i,k],self.p[i,k,loc][:,perm]*sign)
            for left,right in [(f,self.f),(r,self.r),(t,self.t)]:
                np.testing.assert_allclose(left[i,k],right[i,k,loc],rtol=1e-7,atol=1e-7)
        f,t,r=q.batch(self.x[::-1],self.y[::-1])
        np.testing.assert_array_equal(f[::-1],self.f)
        np.testing.assert_array_equal(t[::-1],self.t)

    def test_gradient(self):
        p=q.initial(611300)[0]
        loss,g=q.rank_grad(self.f,self.t,p)
        self.assertAlmostEqual(loss,objective(self.f,self.t,p),places=12)
        rng=np.random.default_rng(13269)
        for _ in range(5):
            v=[rng.standard_normal(t.shape) for t in p]
            def evaluate(k):
                return objective(self.f,self.t,[t+k*u for t,u in zip(p,v)])
            numeric=(evaluate(1e-6)-evaluate(-1e-6))/2e-6
            expected=sum(np.sum(u*z) for u,z in zip(g,v))
            self.assertAlmostEqual(numeric,expected,places=7)
        adjust=self.t+np.arange(len(self.t))[:,None,None]
        alt,gr=q.rank_grad(self.f,adjust,p)
        self.assertAlmostEqual(alt,loss,places=13)
        for a,b in zip(g,gr):
            np.testing.assert_allclose(a,b,atol=1e-13)


if __name__=='__main__':
    unittest.main()
