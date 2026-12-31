"""Synthetic counterexamples and exact edge cases. No new measurements."""
from collections import Counter
from fractions import Fraction
import unittest
import numpy as np
if __package__:
    from . import gauge_read as r, gauge_source as a, gauge_pairs as pairs, gauge_vm as v
else:
    import gauge_read as r, gauge_source as a, gauge_pairs as pairs, gauge_vm as v


class Gauge(unittest.TestCase):
    def test_quantization(self):
        self.assertEqual([a.nearest(Fraction(i,2)) for i in (-3,-1,1,3)],[-2,-1,1,2])
        proof = a.possibilities()
        self.assertEqual(proof['reversal'],[26,-10])
        for rate in (3,4):
            self.assertEqual(a.step(0,4,rate,True),0)
            self.assertEqual(a.step(0,4,rate,False),26)
            self.assertNotEqual(a.step(26,4,rate,False),a.step(-26,4,rate,False))

    def test_strict_comparison(self):
        env = ((4,)*9,0,False,50,34)
        p = (1600+34*26)/3200
        self.assertEqual(a.reply(env,a.OPEN[1],[p]*8),[0]*8)
        self.assertEqual(a.reply(env,a.OPEN[1],[np.nextafter(p,0.)]*8),[1]*8)
        for w in [[1]*7,[True]*8,[36]*8,[-1]*8]:
            with self.assertRaises(ValueError):
                a.legal(w)

    def test_prior_chronology(self):
        left,right = r.Weights(),r.Weights()
        p = r.probabilities('44444444')
        for z in (left,right):
            z.observe(0,p,[0,0,0,0,1,1,1,1])
        self.assertEqual(left.lock(),right.lock())
        before = left.lock()
        right.observe(0,p,[0]*8)
        self.assertEqual(left.lock(),before)
        left.observe(0,p,[1]*8)
        self.assertNotEqual(left.lock(),right.lock())
        self.assertFalse(np.array_equal(left.check(),right.check()))

    def test_factoring(self):
        # Compare the local conditional product to explicit enumeration on two connectors.
        w = r.Weights()
        p = r.probabilities('41325023')
        y = [0,0,1,0,1,0,0,1]
        w.observe(0,p,y)
        w.observe(1,p,y[::-1])
        z = w.check()
        x = p/3200
        u = np.where(y,x,1-x).prod(axis=-1)
        v = np.where(y[::-1],x,1-x).prod(axis=-1)
        prior = np.ones_like(u)/4
        prior[5] = [0,0,0,1]
        full = (a.RELATIVE[:,None,None,None]*(u*prior)[...,None]*(v*prior)[:,:,None,:])
        np.testing.assert_allclose(full.sum(axis=3)/full.sum(),z[0],rtol=1.e-14)
        np.testing.assert_allclose(full.sum(axis=2)/full.sum(),z[1],rtol=1.e-14)
        _,single,whole = r.lookup(z)
        self.assertTrue(np.any(single-whole>.1))

    def test_common_scalar(self):
        self.assertEqual(pairs.line([0,1,2],[1,2,3])[0],0)
        self.assertEqual(pairs.line([1,1,1],[-1,2,4])[0],5)
        self.assertGreater(pairs.line([0,1,2],[0,1,0])[0],0)

    def test_uniform_head(self):
        train = np.zeros((1,8),int)
        centers,_,_,(A,B,D) = v.head(train,np.array([[1]*4+[0]*4]))
        np.testing.assert_array_equal(centers,[.5,0.])
        self.assertEqual((2*A,B),(100*D,0))


if __name__=='__main__':
    unittest.main()
