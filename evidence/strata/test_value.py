"""Independent finite-bank checks for value.measure, using synthetic counts."""
import math
import unittest

import numpy as np

if __package__:
    from . import value
else:
    import value


def reference(replies, goals, weights, anchor=None):
    """Compute the decision risks by enumerating pairs and allowable actions."""
    n, w = replies.shape
    g = goals.shape[1]
    p = [float(x)/math.fsum(weights) for x in weights]
    match = [[sum(int(a == b) for a,b in zip(row, col, strict=True))/g
              for col in goals] for row in goals]
    rows = []
    for t in range(w):
        bins = {}
        for i in range(n):
            if p[i] > 0:
                key = (replies[i,t], None if anchor is None else anchor[i])
                bins.setdefault(key, []).append(i)
        masses = []
        oracle = draw = medoid = 0.
        for members in bins.values():
            z = math.fsum(p[i] for i in members)
            masses.append(z)
            for k in range(g):
                oracle += max(math.fsum(p[i] for i in members if goals[i,k] == guess)
                              for guess in {goals[j,k] for j in members})/g
            draw += math.fsum((p[i]/z)*p[j]*match[i][j]
                              for i in members for j in members)
            medoid += max(math.fsum(p[j]*match[i][j] for j in members)
                          for i in members)
        rows.append([-math.fsum(x*math.log2(x) for x in masses),
                     math.fsum(x*x for x in masses), len(masses), max(masses),
                     oracle, draw, medoid])
    return np.asarray(rows, float).reshape(w, 7)


class TestMeasure(unittest.TestCase):
    def check_scores(self, q, y, p, a=None):
        want = reference(q, y, p, a)
        got = value.measure(q, y, p, a)
        self.assertEqual(got.dtype, np.float64)
        self.assertTrue(got.flags.c_contiguous)
        self.assertEqual(got.shape, (q.shape[1], 7))
        np.testing.assert_allclose(got, want, atol=2e-13, rtol=0)
        self.assertTrue(np.all(got[:,5] <= got[:,6] + 2e-13))
        self.assertTrue(np.all(got[:,6] <= got[:,4] + 2e-13))
        return got

    def test_random_banks(self):
        rng = np.random.default_rng(85243)
        for n, w, g, b in [(1, 2, 1, 1), (2, 5, 3, 2), (4, 17, 5, 4),
                           (16, 25, 7, 3), (32, 40, 12, 33), (128, 3, 16, 8)]:
            q = rng.integers(b, size=(n,w))
            y = rng.integers(49, size=(n,g))
            a = rng.integers(33, size=n)
            p = rng.lognormal(0., 3., n)
            p[1::5] = 0
            self.check_scores(q, y, p)
            self.check_scores(q, y, p, a)
            self.check_scores(q[::-1], y[::-1,::-1], p[::-1], a[::-1])

    def test_different_optima(self):
        # The best answer at every coordinate is zero. No positive candidate
        # gives that entire vector. A zero-mass perfect action is forbidden.
        q = np.zeros((4,1), int)
        y = np.vstack((np.eye(3, dtype=int)*48, np.zeros(3, int)))
        p = np.array([.40, .35, .25, 0.])
        got = self.check_scores(q, y, p)
        want = [0., 1., 1., 1., 2/3, (1+2*np.dot(p,p))/3, .6]
        np.testing.assert_allclose(got[0], want, atol=2e-15, rtol=0)

    def test_pair_decisions(self):
        q = np.array([[0,0], [0,32]])
        y = np.array([[48,0,2,4], [48,1,3,4]])
        p = [1., 3.]
        got = self.check_scores(q, y, p)
        np.testing.assert_allclose(got[0,4:], [.875, .8125, .875])
        np.testing.assert_allclose(got[1,4:], 1.)
        self.assertAlmostEqual(got[1,0], .5-.75*math.log2(.75))
        self.assertEqual(got[1,1], .625)
        self.assertEqual(got[1,2], 2)
        self.assertEqual(got[1,3], .75)

    def test_pair_partition(self):
        q = np.array([[0,32], [0,0], [32,0], [32,32]])
        y = np.array([[0,1], [2,3], [4,5], [6,7]])
        p = np.ones(4, float)
        a = np.array([32,0,32,0])
        paired = self.check_scores(q, y, p, a)
        np.testing.assert_allclose(paired, [[2.,.25,4.,.25,1.,1.,1.]]*2)
        np.testing.assert_allclose(value.measure(a[:,None], y, p, q[:,0])[0], paired[0])
        np.testing.assert_allclose(value.measure(q, y, p, np.zeros_like(a)),
                                   value.measure(q, y, p))

    def test_permutation_duplication_splitting(self):
        rng = np.random.default_rng(2130)
        q = rng.integers(5, size=(19,23))
        y = rng.integers(9, size=(19,8))
        a = rng.integers(3, size=19)
        p = rng.random(19)
        p[4:6] = 0.
        got = self.check_scores(q, y, p, a)
        order = rng.permutation(19)
        same = value.measure(q[order,::-1], y[order,::-1], p[order]*7, a[order])
        np.testing.assert_allclose(same[::-1], got, atol=2e-14, rtol=0)
        copies = value.measure(np.tile(q,(2,2)), np.tile(y,(2,3)),
                               np.tile(p,2), np.tile(a,2))
        np.testing.assert_allclose(copies, np.tile(got,(2,1)), atol=2e-14, rtol=0)
        split = value.measure(np.repeat(q,2,axis=0), np.repeat(y,2,axis=0),
                              np.outer(p,[.234,.766]).ravel(), np.repeat(a,2))
        np.testing.assert_allclose(split, got, atol=2e-14, rtol=0)
        keep = p > 0
        np.testing.assert_allclose(value.measure(q[keep], y[keep], p[keep], a[keep]), got)

    def test_range_and_normalization(self):
        q = np.array([[32], [0]], np.uint8)
        y = np.array([[48], [0]], np.uint32)
        result = value.measure(q, y, [1.e308, 1.e308])
        np.testing.assert_allclose(result[0], [1., .5, 2., .5, 1., 1., 1.])
        np.testing.assert_array_equal(value.measure(q, y, [1.e-308, 1.e-308]), result)
        skew = value.measure(q, y, [1.e308, 1.e-320])
        self.assertEqual(skew[0,2], 2.)
        self.assertTrue(np.isfinite(skew).all())
        self.check_scores(np.empty((2,0), int), y, [1.,1.])
        self.assertEqual(value.measure([[1]], [[1]], [1]).shape, (1,7))

    def test_invalid(self):
        q = np.array([[0], [32]])
        y = np.array([[0], [48]])
        p = np.array([1.,2.])
        for x, z, v, a in (
                (q.ravel(),y,p,None), (q,y.ravel(),p,None),
                (q[:1],y,p,None), (q[:0],y[:0],p[:0],None),
                (q,y[:,:0],p,None), (q+1,y,p,None), (q-1,y,p,None),
                (q,y+1,p,None), (q,y-1,p,None), (q.astype(bool),y,p,None),
                (q.astype(float),y,p,None), (q,y.astype(float),p,None),
                (q,y,p[:1],None), (q,y,[-1,1],None), (q,y,[0,0],None),
                (q,y,[np.nan,1],None), (q,y,[np.inf,1],None),
                (q,y,[1,complex(0,1)],None), (q,y,p,[0,33]),
                (q,y,p,[0,-1]), (q,y,p,[0.,1.]), (q,y,p,q),
                (q,y,p,q.ravel()[:1])):
            with self.assertRaises(ValueError):
                value.measure(x, z, v, a)


if __name__ == "__main__":
    unittest.main()
