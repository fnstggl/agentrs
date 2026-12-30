"""Small arithmetic controls for the public linkage bounds."""
from collections import Counter
from fractions import Fraction
from itertools import product
import unittest

if __package__:
    from . import limits
else:
    import limits


class TestLimits(unittest.TestCase):
    def test_explicit_generator(self):
        # Enumerate the full sensor event, unrelated event, fresh substitute,
        # and five equally likely switch outcomes for one component.
        for law in limits.LAWS:
            expression = [limits.function(law,x,y) for x,y in product(range(4),repeat=2)]
            same,other = Counter(),Counter()
            weights,cut = limits.CUT[law]
            for a,b,c,t in product(expression,expression,expression,range(5)):
                linked = a if t<3 else c
                unlinked = b if t<3 else c
                same[weights[a]*(linked==a)] += 1
                other[weights[a]*(unlinked==a)] += 1
            def tail(one):
                mass = Counter({0:1})
                for _ in range(9):
                    future = Counter()
                    for i,m in mass.items():
                        for j,n in one.items():
                            future[i+j] += m*n
                    mass = future
                return sum(k for j,k in mass.items() if j>=cut)
            score = (1+Fraction(tail(same)-tail(other),(16**3*5)**9))/2
            self.assertEqual(str(score),limits.known(law)["best"])

    def test_weight_needed(self):
        # The same number and locations of hits can give either label.
        for law,h,rare,common in [("range",4,3,1),("peak",3,0,3)]:
            def record(v):
                return limits.odds(law,[v]*9,[v]*h+[(v+1)%4]*(9-h))
            self.assertTrue(record(rare)["linked"])
            self.assertFalse(record(common)["linked"])

    def test_reduced(self):
        for law in ("range","peak"):
            small = limits.reduced(law)
            limit = limits.drop(law)
            self.assertEqual(small["histograms"],limit["histograms"])
            self.assertEqual(small["ties"],limit["ties"])
            self.assertLess(limit["accuracy"],limits.known(law)["accuracy"])

    def test_cycle_identity(self):
        for law in limits.LAWS:
            value = limits.equal_comparisons(law)
            self.assertEqual(value["shape_count"],30)
            self.assertEqual(value["identity"],limits.drop(law)["aligned_equal"])
            self.assertGreaterEqual(value["prior_mean_with_p"],value["no_wiring_one_pair"])


if __name__=="__main__":
    unittest.main()
