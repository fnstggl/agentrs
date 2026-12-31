"""Synthetic edge cases and mutations, without feasibility-group access."""
from itertools import product
from unittest import TestCase
import numpy as np
try:
    from . import allocation_check as a, comparison_limits as c
except ImportError:
    import allocation_check as a, comparison_limits as c


class TestChecks(TestCase):
    def test_empty_and_ties(self):
        for k in a.LAWS:
            val,_,_=a.check_program(k,[[0]*8,[0]*8],[[[],[]],[[],[3]],[[2],[]],[[1],[2]]])
            self.assertEqual(val,[0,0,0,1])
        for sign in (1,-1):
            self.assertTrue(np.allclose(a.machine.refit([0,0],[6*sign,8*sign]),[7*sign,2.5*sign]))

    def test_legality(self):
        ask=a.host.service(a.GEN+2,'Flexible')
        for bad in ([[0],[]],[[0]*7,[]],[[256],[]],[[],[-1]],[[],[True]]):
            with self.assertRaises(ValueError):
                ask(bad)
        ask([[],[]])
        with self.assertRaises(ValueError):
            ask([[],[]])
        ask([[0],[0]])
        with self.assertRaises(ValueError):
            a.machine.build('Queue',[[100]*8,[0]*8])
        for row in ([[1]*9,[]],[[],[2]*13],[[True],[]]):
            with self.assertRaises(ValueError):
                a.machine.tokens(row)

    def test_collision_and_anchors(self):
        self.assertEqual(a.controls()['collisions']['Queue'],[0,1,0])
        self.assertEqual(a.sensitivity()['one_cell'],[[8,0],[8,7]])
        self.assertTrue(c.fills((3,5,6,7,9,10,11,13)))
        self.assertFalse(c.fills((3,5,6,7,9,10,11,14)))
        self.assertEqual(c.encodings()['smallest_worst_second'],8)

    def test_bounds(self):
        matrices=[np.array(q,dtype=bool).reshape(2,2) for q in product((0,1),repeat=4)]
        words=[(u,v) for u in product((0,1),repeat=2) for v in product((0,1),repeat=3)]
        for truth in matrices:
            for estimate in matrices:
                lower=c.bounds(truth,estimate,2,3)
                for k,floor in zip(('Queue','Flexible'),lower):
                    same=sum(a.count(k,w,truth)==a.count(k,w,estimate) for w in words)
                    self.assertGreaterEqual(same/len(words)+1.e-12,floor)
