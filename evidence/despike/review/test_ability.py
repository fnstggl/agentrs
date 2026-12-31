"""Reduced checks independent of any measured task records."""
from fractions import Fraction
from itertools import product
import unittest
import numpy as np
if __package__:
    from . import ability as A, ability_bounds as B
else:
    import ability as A, ability_bounds as B


class Checks(unittest.TestCase):
    def test_identification(self):
        for g in A.LAW:
            q=A.edge_check(g)
            self.assertEqual(q['minimal'],300 if g==3 else 270)
            a=A.cdf(g)
            self.assertTrue(np.allclose(a[:,0],1-a[::-1,0]))
            self.assertTrue(np.allclose(15*a[1:,1]+17*a[1:,2],32*a[1:,0]))
            self.assertTrue(np.allclose(15*a[:-1,3]+17*a[:-1,4],32*a[:-1,0]))
            for e,tag in [(True,'entropy'),(False,'marks')]:
                self.assertEqual(list(A.best(g,e)['bins']),A.BINS[tag])

    def test_separation(self):
        for g in A.LAW:
            s=np.arange(15).reshape(g,-1)
            chosen=s[:g//2+1,:s.shape[1]//2+1].ravel()
            self.assertEqual(len(chosen),6)
            a=np.zeros((7,32),dtype=int)
            a[:,chosen]=7
            a[np.arange(6),chosen]=0
            self.assertEqual(A.response(a,s).tolist(),[0]*6+[7])

    def test_monotone_packing(self):
        rng=np.random.default_rng(552983)
        a=rng.integers(8,size=(128,32))
        y=rng.integers(8,size=128)
        for g in (3,5):
            groups,rows=A.partitions(g)
            self.assertEqual(len(rows),A.sizes(g))
            self.assertEqual(int(len(np.unique(rows[:4096],axis=0))),4096)
            chosen=rows[::len(rows)//41]
            pred=A.score_block(a,groups,chosen,y)
            q=A.local_score(A.masks(a,y),groups[chosen])
            for i,s in enumerate(groups[chosen]):
                self.assertEqual(sorted(s.ravel().tolist()),list(range(15)))
                out=A.response(a,s)
                ref=np.array([(v==y).reshape(2,64).sum(1)for v in (out,7-out)])
                np.testing.assert_array_equal(ref,pred[:,i])
                self.assertEqual(int(q[i]),int(ref.sum(1).max()))

    def test_pair(self):
        self.assertEqual(B.bayes_error(0),Fraction(1,2))
        self.assertEqual(B.bayes_error(1),Fraction(1,35))
        # Median of three values, replacing one by an independent fourth.
        a=np.array(list(product(range(8),repeat=4)))
        b=np.median(a[:,[0,1,2]],axis=1)
        c=np.median(a[:,[3,1,2]],axis=1)
        self.assertEqual(B.exact_disagreement(1,3,False),Fraction(int((b!=c).sum()),8**4))
        self.assertEqual(B.exact_disagreement(3,1,True),0)

    def test_clean_group(self):
        rng=np.random.default_rng(604113)
        for g in (3,5):
            for i in range(16):
                s=rng.permutation(32)[:15].reshape(g,-1)
                issued=[]
                def ask(x):
                    self.assertEqual(len(x),35)
                    issued.append(x)
                    ticks=A.response(A.windows(np.array([x])),s)
                    return (7-ticks if i%2 else ticks).tolist()
                name,group,n=B.clean_group(ask)
                self.assertEqual(name,A.LAW[g])
                self.assertIn(group,A.canonical(s))
                self.assertEqual(len(issued),n)
                self.assertLessEqual(n,32)

    def test_identification_bound(self):
        for g in A.LAW:
            size=32
            for k in (2,8):
                self.assertEqual(B.ceiling(g,2,k),Fraction(1,A.sizes(g)*A.comb(size,15)))
        self.assertAlmostEqual(float(B.ceiling(5,16,2)),.817419812336014)

    def test_alias(self):
        for g,witness in [(3,[0,1,2,6,7,8]),(5,[0,1,4,5,6,7])]:
            s=np.arange(15).reshape(g,-1)
            probe=np.zeros((1,32),dtype=int)
            probe[:,witness]=7
            for j in (15//g,16):
                swapped=np.arange(17)
                swapped[0],swapped[j]=j,0
                t=swapped[:15].reshape(g,-1)
                x=np.array([np.arange(35)%j%8])
                self.assertEqual(A.response(A.windows(x),s).tolist(),A.response(A.windows(x),t).tolist())
                self.assertEqual(A.response(probe,s).tolist(),[7])
                self.assertEqual(A.response(probe,t).tolist(),[0])

    def test_contract(self):
        x=A.schedule(np.random.default_rng(473208),'marks')
        a=A.windows(x)
        np.testing.assert_array_equal(B.inverse_windows(a),x)
        for n in (16,32):
            s,w=A.solve(x[:n],(7-a[:4*n,13]).reshape(n,4))
            self.assertEqual(s,[[13]])
            self.assertTrue(w['shortcut'])
        with self.assertRaises(ValueError):
            A.solve(x[:15],a[:60,0].reshape(15,4))


if __name__=='__main__':
    unittest.main()
