"""Non-development fixtures for both exact additive assignment models."""
from itertools import permutations
from math import exp,factorial,fsum,log
import unittest

import numpy as np
if __package__:
    from . import assign
else:
    import assign


def brute(table):
    n=len(table)
    choices=list(permutations(range(n)))
    records=[]
    for p in choices:
        for q in choices if table.ndim==3 else [()]:
            cells=tuple(zip(range(n),p,q)) if q else tuple(zip(range(n),p))
            score=fsum(float(table[cell]) for cell in cells)
            if np.isfinite(score):
                records.append((score,p,q,cells))
    top=max(record[0] for record in records)
    # Resolve equal scores by the first interleaved sequence of column choices.
    _,p,q,_=min((record for record in records if record[0]==top),key=lambda r:r[3])
    mass=fsum(exp(record[0]-top) for record in records)
    posterior=np.zeros_like(table,dtype=float)
    for value,_,_,cells in records:
        weight=exp(value-top)/mass
        for cell in cells:
            posterior[cell]+=weight
    return list(p),list(q),top,top+log(mass),posterior


class Assign(unittest.TestCase):
    def check_reference(self,table):
        p,q,s,z,m=assign.fit(table,True)
        a,b,u,v,w=brute(table)
        self.assertEqual((p,q),(a,b))
        self.assertAlmostEqual(s,u,places=11)
        self.assertAlmostEqual(z,v,places=11)
        np.testing.assert_allclose(m,w,rtol=1e-11,atol=1e-13)
        self.assertEqual((p,q,s,None,None),assign.fit(table))

    def test_exhaustive(self):
        r=np.random.default_rng(78154420)
        for dim,n in ((2,1),(3,1),(2,7),(3,4),(3,5)):
            # Multiple maxima, exclusions and non-contiguous inputs.
            w=r.integers(-4,4,size=(n,)*dim).astype(float)
            w[r.random(w.shape)<.2]=-np.inf
            for j in range(n):w[(j,)*dim]=0
            self.check_reference(w.T)
            self.check_reference(r.normal(size=w.shape))

    def test_full_uniform(self):
        for d in (2,3):
            table=np.zeros((9,)*d)
            p,q,m,z,r=assign.fit(table,True)
            self.assertEqual(p,list(range(9)))
            self.assertEqual(q,list(range(9)) if d==3 else [])
            self.assertEqual(m,0.)
            self.assertAlmostEqual(z,(d-1)*log(factorial(9)),places=12)
            np.testing.assert_allclose(r,9.**(1-d),rtol=1e-14,atol=0)
            counts=assign.work(9,d,True)
            self.assertEqual(counts["states"],512 if d==2 else 48620)
            self.assertEqual(counts["transitions"],2304 if d==2 else 1042470)

    def test_full_product(self):
        # Two independent bipartite tables have an exact product posterior.
        rng=np.random.default_rng(78154421)
        x,y=rng.normal(size=(2,9,9))*3
        p,_,sx,zx,mx=assign.fit(x,True)
        q,_,sy,zy,my=assign.fit(y,True)
        table=x[:,:,None]+y[:,None,:]
        a,b,s,z,m=assign.fit(table,True)
        self.assertEqual((p,q),(a,b))
        self.assertAlmostEqual(s,sx+sy,places=11)
        self.assertAlmostEqual(z,zx+zy,places=11)
        np.testing.assert_allclose(m,mx[:,:,None]*my[:,None,:],rtol=1e-10,atol=1e-13)

    def test_full_invariants(self):
        rng=np.random.default_rng(78154422)
        w=rng.normal(size=(9,9,9))
        p,q,s,z,m=assign.fit(w,True)
        self.assertTrue((m>=0).all())
        for axes in ((0,1),(1,2),(0,2)):
            np.testing.assert_allclose(m.sum(axis=axes),1,atol=1e-12,rtol=0)
        self.assertAlmostEqual(s,fsum(w[j,p[j],q[j]] for j in range(9)),places=12)
        # Any additive row, first-column and second-column biases cancel.
        a,b,c=rng.integers(-20000,20000,size=(3,9))
        delta=int(a.sum()+b.sum()+c.sum())
        h,k,u,v,t=assign.fit(w+a[:,None,None]+b[None,:,None]+c[None,None,:],True)
        self.assertEqual((h,k),(p,q))
        self.assertAlmostEqual(s+delta,u,places=9)
        self.assertAlmostEqual(z+delta,v,places=9)
        np.testing.assert_allclose(t,m,rtol=1e-10,atol=1e-12)
        # Each log partition derivative is the corresponding edge probability.
        h=1.e-5
        for index in ((3,p[3],q[3]),(8,0,5)):
            e=np.zeros_like(w)
            e[index]=h
            dz=(assign.fit(w+e,True)[3]-assign.fit(w-e,True)[3])/(2*h)
            self.assertAlmostEqual(dz,m[index],places=8)

    def test_strong_signal(self):
        for dim in (2,3):
            w=np.full((9,)*dim,-20000.)
            target=np.zeros_like(w)
            for j in range(9):
                w[(j,)*dim]=20000.
                target[(j,)*dim]=1.
            p,q,s,z,m=assign.fit(w,True)
            self.assertEqual((s,z),(180000.,180000.))
            np.testing.assert_array_equal(m,target)

    def test_rejection(self):
        for invalid in (np.zeros(4),np.zeros((2,3)),np.empty((0,0)),np.zeros((10,10)),
                        np.array([[np.nan]]),np.array([[np.inf]]),np.array([[-np.inf]])):
            with self.assertRaises(ValueError):
                assign.fit(invalid)
        bad=np.zeros((4,4,4))
        bad[:2,:,1:]=-np.inf  # both first rows require the same second-column ID
        with self.assertRaises(ValueError):
            assign.fit(bad,True)


if __name__=="__main__":
    unittest.main()
