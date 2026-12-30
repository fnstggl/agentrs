"""Checks for clipping multiplicity, branch averaging and worst-case arithmetic."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import prod
import unittest

if __package__:
    from . import check_resolution as r
else:
    import check_resolution as r


class TestFiniteInputs(unittest.TestCase):
    def test_reverse_weights(self):
        paths = [(h,max(0,min(11,h+d))) for h,d in product(range(12),(-1,0,1))]
        mass = Counter()
        for a,b in product(paths,repeat=2):
            mask = sum(1<<(12*x+y) for x,y in product(range(2),range(12))
                       if min(abs(a[x]-y),abs(b[x]-y))<=1)
            mass[mask] += 1
        self.assertEqual(sum(mass.values()),36**2)
        for pattern,count in mass.items():
            self.assertEqual(r.count_paths(pattern,2),count)

    def test_law(self):
        categories = (57,27,37,71)
        for a,b in product((0,1),repeat=2):
            equal = 0
            for words in product(range(4),repeat=4):
                x = [t&1 for t in words]
                y = [t>>1 for t in words]
                left = sum(x)-a*sum(u*v for u,v in zip(x,x[1:]))
                right = sum(y)-b*sum(u*v for u,v in zip(y,y[1:]))
                if left==right:
                    equal += prod(categories[i] for i in words)
            self.assertEqual(r.equality(27,37,71,a,b,4),equal)

    def test_single_medoid_for_each_reply(self):
        # Three one-site toy behaviors with equal pairwise agreement.
        profiles = [(1,0),(2,0),(4,0)]
        weights = [4,3,3]
        same = r.equality(1,1,0,0,0)
        stats = dict(weights=weights,selected=0,agreement=(4*r.D+6*same)/(10*r.D))
        words = [[0]*48]*512+[[1]*48]*512
        late = [[0]*32]*16
        result = r.evaluate(stats,profiles,profiles[1],late,words)
        self.assertEqual(result['branches'],[
            dict(replies=[32]*16,ids=[0],choice=0),
            dict(replies=[0]*16,ids=[1,2],choice=1)])
        for name,actual in [('iid',[6,4,6,10,10]),('smooth',[3,7,7,7,7])]:
            self.assertEqual(result[name],dict(total=5120,
                             **{k:512*v for k,v in zip(r.NAMES,actual)}))

    def test_missing(self):
        known = dict(iid=dict(total=8,live=4,medoid=5,optimal=6,late_fit=7,late_optimal=8))
        bounds = r.limits([None,known],'iid')
        self.assertEqual(bounds['optimal'],(Fraction(3,8),Fraction(7,8)))
        self.assertEqual(bounds['information'],(Fraction(1,8),Fraction(5,8)))
        self.assertEqual(bounds['late_minus_ceiling'],(Fraction(-7,16),Fraction(9,16)))


if __name__=='__main__':
    unittest.main()
