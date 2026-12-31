"""Exact small-law, gain and geometry checks."""
from collections import defaultdict
from fractions import Fraction
from itertools import permutations,product
import unittest
import numpy as np
if __package__:
    from . import geometry as G,reduced as R
else:
    import geometry as G,reduced as R


def direct(h,c,credit,word):
    previous=0
    ans=[]
    for q in word:
        def key(i):
            x,y=h[i]%16,h[i]//16
            return ((q%16-x)**2+(q//16-y)**2-credit*(i==previous),h[i])
        previous=min(range(8),key=key)
        ans.append(c[previous])
    return ans


class Geometry(unittest.TestCase):
    def test_mass(self):
        pts=(4,5,120,170,224)
        prior=R.layouts(pts,3)
        expected=defaultdict(Fraction)
        for h in permutations(pts,3):
            weight=Fraction(1)
            for i,p in enumerate(h):
                options=[q for q in pts if all(G.DIST[q,t]>=9 for t in h[:i])]
                if p not in options:
                    weight=0
                    break
                weight/=len(options)
            if weight:
                expected[tuple(sorted(h))]+=weight
        self.assertEqual(dict(expected),prior)
        self.assertEqual(len(R.layouts()),113)
        self.assertEqual(int((G.DIST[0]>=16).sum()),241)
        self.assertEqual(int((G.DIST<9).sum(1).max()),25)
        self.assertLess(G.maximum(56)['success'],.49)

    def test_geometry(self):
        y=G.examples()
        self.assertIsNone(y['alias']['word'])
        self.assertEqual(y['delay']['bits'],[[1,1,1,1],[1,1,1,0]])
        model=R.bank()
        x=np.array(R.design(False)+R.design(True))
        out=R.features(model,x)
        for i in (0,26,112):
            for j in (0,13,34):
                h=model[0][i].tolist()
                colors=R.MASKS[j].tolist()
                for m,c in enumerate((0,16)):
                    target=np.asarray([direct(h,colors,c,w)for w in x.tolist()])
                    np.testing.assert_array_equal(out[9+(113*m+i)*35+j],2*target.ravel()-1)
                    batch=G.machine(h,colors,c)
                    np.testing.assert_array_equal(G.play(batch,x),target)
                G.check_capture(h,colors,G.machine(h,colors,0),G.machine(h,colors))

    def test_likelihood(self):
        x=np.asarray([[1,-1,1,-1],[-1,1,1,1],[1,-1,1,1]])
        prior=np.array([.5,.25,.25])
        y=np.array([[1,1,1,-1]])
        w,d=R.posterior(prior,x,y)
        expected=np.array([[p*np.prod(np.where(row*s==y,.95,.05))
                           for row,p in zip(x,prior)] for s in (1,-1)])
        np.testing.assert_allclose(w[0],expected/expected.sum())
        k,q,u=R.project(w,d,x.astype(float),4)
        for c,row in enumerate(x):
            submitted=row*(1 if (row==y).sum()>=2 else -1)
            val=sum(w[0,j,i]*np.mean(submitted==s*truth)
                    for j,s in enumerate((1,-1))for i,truth in enumerate(x))
            self.assertGreaterEqual(q[0]+1.e-13,val)
            if c==k[0]:
                self.assertAlmostEqual(q[0],val)
        self.assertGreaterEqual(u[0],q[0]-1.e-13)

    def test_future_sign(self):
        n=5
        table=R.new_sign(n)
        for old,diff in product(range(n+1),repeat=2):
            total=0.
            for noise in product((0,1),repeat=n):
                observed=sum(int(i<diff)^flip for i,flip in enumerate(noise))
                p=.05**sum(noise)*.95**(n-sum(noise))
                total+=p*(1 if old+observed<=n else -1)
            self.assertAlmostEqual(table[old,diff],total)
        self.assertEqual(G.mode_error(0),.5)
        self.assertAlmostEqual(G.mode_error(2),.05)


if __name__=='__main__':
    unittest.main()
