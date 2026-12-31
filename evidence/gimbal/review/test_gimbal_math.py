"""Independent structural and conditioning fixtures. No recorded experiment inputs."""
import unittest
from itertools import product
import numpy as np
if __package__:
    from . import hub as H, gimbal_math as G, quartet as Q, gimbal_trials as T
else:
    import hub as H, gimbal_math as G, quartet as Q, gimbal_trials as T


class Bounds(unittest.TestCase):
    def test_catalog_and_count(self):
        self.assertEqual(len(set(map(tuple,H.A))),24)
        for u in H.CAT:
            np.testing.assert_array_equal(u@u.T,np.eye(3))
            self.assertAlmostEqual(np.linalg.det(u),1.)
        count=[0]*4
        for i,j,k in product(range(24),repeat=3):
            t=(i,j,k)
            count[sum(not any(H.NEG[a,b] for b in t) for a in t)]+=1
        self.assertEqual(count,G.central_counts(3))
        proof=G.separation()
        self.assertEqual(proof['ordered_two_tick_tests'],117**2)
        self.assertEqual(proof['frame'][:2],proof['clutch'][:2])
        self.assertNotEqual(proof['frame'][2],proof['clutch'][2])

    def test_noiseless_three_read(self):
        for j,i in np.argwhere(H.NEG):
            ab,ba=H.M[j,i],H.M[i,j]
            middle=H.M[i,ab]
            b=int(np.flatnonzero(H.A[ab]!=H.A[ba])[0])
            c=int(np.flatnonzero((H.A[middle]!=H.A[H.M[ab,i]])&
                                 (H.A[middle]!=H.A[H.M[i,ba]]))[0])
            for f,g,l in product(range(2),repeat=3):
                spec=[3,[j,i]+[0]*10,[0,f]+[0]*10,[g,l]+[0]*10]
                raw=T.matrix(spec,[[9,18+b,18+c]])[0]
                self.assertEqual(raw[1]==H.A[ba,b],bool(f^g))
                self.assertEqual(raw[2]==H.A[middle,c],bool(l))

    def test_local(self):
        p=np.array([0,2,8,13]+[0]*9)
        root=(1,2)
        menu=H.MENU[:16]
        out=H.runs(H.profile(p,root),menu)
        self.assertLess(np.max(np.abs(np.exp(H.LOCAL).sum(1)-1)),1.e-12)
        rng=np.random.default_rng(74179)
        sensors=rng.integers(9,size=menu.shape)
        for index in range(21):
            mode,f,g,m,n=H.ROOTS[index]
            j=int(rng.choice(np.flatnonzero(np.isfinite(H.LOCAL[index]))))
            a,b,c=H.SIDE[j]
            spec=[mode,[2,8,a]+[0]*9,[f,m,b]+[0]*9,[g,n,c]+[0]*9]
            direct=T.matrix(spec,menu*9+sensors)
            candidate=H.A[out[:,96*index+j],sensors]
            np.testing.assert_array_equal(candidate,direct)

    def test_ties_and_rejection(self):
        self.assertIsNone(H.solve(H.OPEN,[])[0])
        t=[u.copy() for u in H.OPEN]+[[9,18,18]+[0]*5,[18,9,9]+[0]*5,[27,36]+[0]*6]
        self.assertEqual(H.solve(t,np.zeros((16,8)))[1]['fallback'],'nonstar')
        y=[[0.]*8]*13
        a,b,p,confidence=H.commission(y)
        self.assertEqual(H.root_pair(p,confidence),H.root_pair(p,confidence))
        self.assertTrue(T.same([2,[1]*12,[0]*12,[]],[3,[1]*12,[1]*12,[1]*12]))
        self.assertFalse(T.same([2,[1]*12,[0]*12,[]],[1,[1]*12,[],[]]))

    def test_quartet(self):
        # Equal or sign-inverted versions can share a perfect ternary feature.
        rows=np.array([[x,-x,x,-x]for x in (-1,0,1)])
        index=(rows+1)@np.array([27,9,3,1])
        counts=np.bincount(index,minlength=81)[None]
        self.assertAlmostEqual(Q.bound(counts,np.array([.95]))[0],1.)
        # Four distinct scalar contexts expanded to two sign-inverted copies.
        # Compare the finite optimization to a direct exhaustive two-world check.
        x=np.array([-1,-1,0,1,1,0])
        y=np.array([-1,1,1,-1,0,0])
        counts=np.bincount(np.stack([x+1,y+1,1-x,1-y],1)@np.array([27,9,3,1]),minlength=81)
        self.assertAlmostEqual(Q.bound(counts[None],np.array([1.]))[0],G.paired(1.,x,y))
        table=G.lines()
        best=0.
        for z in product(range(3),repeat=len(x)):
            best=max(best,sum(np.maximum(0,1-abs(table[:,z]-t)/2).mean(1).max()for t in [x,y])/2)
        self.assertAlmostEqual(best,G.paired(1.,x,y))


if __name__=='__main__':
    unittest.main()
