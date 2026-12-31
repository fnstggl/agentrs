from fractions import Fraction as F
from itertools import product
import unittest
from resolver.population import gram_value
if __package__:
    from . import uncertainty as u,reference_check as r
else:
    import uncertainty as u,reference_check as r


class PopulationTests(unittest.TestCase):
    def test_joint(self):
        x=((0,1,2),(3,4,5),(6,7,8))
        y=((0,1,3),(2,4,5),(6,7,8))
        def count(t,w,last):
            return sum(r.outcome(w,a,last) for a in t)
        for law in (False,True):
            for j in range(10):
                w=[2*j+1]
                self.assertEqual(count(x,w,law),count(y,w,law))
            for w in ([0,5],[0]+[5]*11):
                self.assertEqual((count(x,w,law),count(y,w,law)),(0,1))
        self.assertEqual([count(x,[0,1],last) for last in (False,True)],[0,1])
        self.assertEqual([count(x,[1,0],last) for last in (False,True)],[1,0])
        # A common version can explain a full finite transcript under either triple.
        p=(x[0],x[0],x[2])
        q=(x[1],x[1],x[2])
        for law in (False,True):
            self.assertEqual([count(a,[1]*12,law) for a in (p,q)],[2,0])

    def test_gram(self):
        # Exhaust the mixed formula including empty supports at width 3 and length 3.
        choices=[{j for j in range(3) if i>>j&1} for i in range(8)]
        words=list(product(range(6),repeat=3))
        for a,b,last in product(choices,choices,(False,True)):
            z=sum(r.outcome(w,a,False)*r.outcome(w,b,last) for w in words)
            expected=gram_value(len(a),len(b),len(a&b),not last,(3,),3)
            self.assertAlmostEqual(z/len(words),expected)
            if not last:
                self.assertEqual(z,sum(r.outcome(w,a,True)*r.outcome(w,b,True) for w in words))

    def test_weighted_cases(self):
        g=[u.overlap(i,False) for i in range(4)]
        h=[u.overlap(i,True) for i in range(4)]
        x=u.ambiguity(g,h)
        self.assertEqual(sum(d['worlds'] for d in x['rows']),120**3)
        self.assertAlmostEqual(x['missed_revise'],float(F(753319,70858800)))
        self.assertEqual(u.separable(),295240)
        self.assertGreater(x['single_format'],.016)
        self.assertGreater(x['distinct_keys'],.04)

    def test_cells(self):
        g=[u.overlap(i,False) for i in range(4)]
        n,lo=u.cells(g)
        self.assertEqual(n,252586)
        self.assertEqual(lo[-1],(g[3]-g[2])*F(56,120))
        self.assertTrue(all(b<a for a,b in zip(lo,lo[1:])))
        for r,val in ((15,.02767),(31,.001705)):
            z=u.budget(r,g[3]-g[2],lo)
            self.assertGreater(z['excess_lower'],val)
            self.assertGreater(z['excess_lower'],z['simple_lower'])


if __name__=='__main__':
    unittest.main()
