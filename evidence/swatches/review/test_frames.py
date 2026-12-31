"""Small checks against literal six-attribute and subset enumeration."""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from random import Random
import unittest

if __package__:
    from . import frame_check as geom, frame_quality as quality
    from . import active_bound as active, swap_bounds as swaps
else:
    import frame_check as geom, frame_quality as quality
    import active_bound as active, swap_bounds as swaps


class Frames(unittest.TestCase):
    def test_lag_witnesses(self):
        for d,last in ((None,0),(6,1)):
            self.assertEqual(geom.simulate([0,3,3,15],d),(0,1,1,last))
            self.assertEqual(geom.simulate([0,3,15],d),(0,1,0))
            self.assertEqual(geom.simulate([12,3,15],d),(0,0,1))
        self.assertEqual(len(set(geom.tests()['signatures'])),8)
        self.assertEqual(geom.geometry(),[64,21,35,7])

    def test_first_disagreement(self):
        for v in range(128):
            if v in geom.EVEN:
                self.assertEqual({geom.drop(v,d).bit_count()<=2 for d in range(7)},
                                 {v.bit_count()<=2})
        for a,b in product(geom.EVEN,repeat=2):
            self.assertEqual(len({geom.simulate([0,a,b],d) for d in (*range(7),None)}),1)
        count=sum(geom.simulate((0,a,b,c),0)==geom.simulate((0,a,b,c),1)
                  for a,b,c in product(geom.EVEN,repeat=3))
        self.assertEqual(count*64,geom.common(2,n=4))

    def test_full_trajectory(self):
        r=Random(5533915)
        for _ in range(14):
            w=quality.word(r)
            y=[geom.simulate(w,d)[1:] for d in (None,*range(7))]
            self.assertEqual(list(quality.transcript(w)),[(a[0],sum(a[1:])) for a in zip(*y)])

    def test_outer_sets(self):
        self.assertEqual(list(map(len,active.GROUPS)),[4,6,32])
        self.assertEqual(sorted(sum(active.GROUPS,())),list(active.L))
        for n in range(7):
            for k in range(n+1):
                true=[sum(1<<j for j in a) for a in combinations(range(n),k)]
                brute=min(F(sum(min(v,n-v) for v in ((s^t).bit_count() for t in true)),
                            comb(n,k)) for s in range(1<<n))
                self.assertEqual(brute,active.orientation(k,n-k))

    def test_swap_agreement_and_tick_two(self):
        for d in range(1,7):
            a=(1<<d)-1
            p=list(range(64))
            p[0],p[a]=p[a],p[0]
            hit=sum(swaps.near(x,y)==swaps.near(p[x],p[y]) for x,y in product(range(64),repeat=2))
            for mode in (0,1):
                self.assertEqual(swaps.words(d,mode,2)[0],[64,hit])
                self.assertEqual(swaps.distance(d,mode,2)[0],F(19*(4096-hit),40*4096))


if __name__=='__main__':
    unittest.main()
