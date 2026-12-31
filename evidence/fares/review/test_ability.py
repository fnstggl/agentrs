"""Sanity checks on the independent fare calculations."""
import unittest
from itertools import product
from math import comb
import numpy as np
if __package__:
    from . import ability as a
else:
    import ability as a


class FareTest(unittest.TestCase):
    def test_anchors_and_renewal(self):
        for e in (False,True):
            self.assertEqual(a.fare([3]*8,[0],e),8)
            self.assertEqual(a.fare([3,0]*4,[0],e),4)
            self.assertEqual(a.fare([3,1,1],[0],e),1 if e else 2)
            self.assertEqual(a.fare([1]*8,[0],e),1 if e else 4)
            self.assertEqual(a.fare([3,2],[0],e),1)
            self.assertEqual(a.fare([3,3],[0],e),2)
        for w in product(range(8),repeat=2):
            for p in ([0,1],[0,0]):
                self.assertEqual(a.fare(w,p,True),a.fare(w,p,False))

    def test_reset_and_star(self):
        star = a.word([1,0,2,0,3,0,3,0],[2]*8)
        pairs = a.word([0,1,2,3,2,3,0,0],[4,1]*4)
        for c in product(range(4),repeat=4):
            free = sum((1<<i)*(c[i+1]==c[0]) for i in range(3))
            self.assertEqual(a.fare(star,c,True),8-free)
            for e in (False,True):
                self.assertEqual(a.fare(pairs,c,e),7-(c[0]==c[1])-2*(c[2]==c[3]))

    def test_sizes(self):
        for n in range(1,9):
            self.assertEqual(sum(a.multiplicity(c) for c in a.classes(n,4)),a.M)
        self.assertEqual(a.M,comb(23,5)*comb(17,5)*comb(11,5))
        self.assertEqual(a.multiplicity((0,)*7),0)
        self.assertEqual(a.multiplicity((0,0))*23,5*a.M)
        a.revealed()

    def test_dynamic_calendar(self):
        horizons,days = a.windows()
        self.assertEqual(len(horizons),964)
        colors = list(a.classes(8,4))[::173]
        for e in (False,True):
            costs = [[a.fare(a.word(range(8),d),c,e) for d in days] for c in colors]
            np.testing.assert_array_equal(costs,a.fast_clean(colors,horizons,e))

    def test_counting(self):
        # A binary clean channel with two equiprobable hypotheses and one
        # request has exact success .9 + .5 * 7/80.
        self.assertAlmostEqual(a.counting(2,1,2),.9+3.5/80)
        self.assertEqual(a.counting(8,0,200),1/200)
        for n in (0,1,4,14):
            self.assertEqual(a.counting(7,n,1),1)
            self.assertAlmostEqual(a.counting(1,n,5),.2)
