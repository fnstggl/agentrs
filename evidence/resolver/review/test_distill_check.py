"""Fixtures for comparing the quantized optimizer to the separate checker."""
from collections import Counter
from copy import deepcopy
from itertools import product
import unittest
import numpy as np
from resolver import quantize
if __package__:
    from . import distill_check as d
else:
    import distill_check as d


class Project(unittest.TestCase):
    def test_reversal(self):
        p=d.projection_example()
        self.assertLess(p['mse_weighted'],p['mse_equal'])
        self.assertLess(p['mse_equal'],p['mse_rounded'])
        g=np.diag([.5,0.])
        q=g@np.array([.08,.92])
        plan=quantize.optimize(g,q,.5*.08**2)
        self.assertEqual(dict(zip(plan['v'],plan['w'])),{0:10,1:110})
        d.replay(plan,g,q,.5*.08**2,Counter())

    def test_gram(self):
        for a,b,j in [(0,0,0),(3,5,2),(3,10,3),(1,1,1)]:
            m=(1<<a)-1
            n=((1<<b)-1)<<(a-j)
            one,two=d.same_bit(a,b,j)
            self.assertAlmostEqual(one,d.h.interaction((9,m),(9,n)))
            self.assertAlmostEqual(one,d.h.interaction((25,m),(25,n)))
            self.assertAlmostEqual(two,d.h.interaction((9,m),(25,n)))

    def test_paired_movement(self):
        g=np.eye(2)
        q=np.array([.25,.75])
        count=Counter()
        self.assertEqual(d.moves(g,q,[0,1],[120,0],[[0,1,90]],count),([30,90],8))
        with self.assertRaisesRegex(ValueError,'integer optimum'):
            d.moves(g,q,[0,1],[120,0],[[0,1,89]],Counter())
        with self.assertRaisesRegex(ValueError,'premature stop'):
            d.moves(g,q,[0,1],[120,0],[],Counter())

    def test_stable_remainder(self):
        self.assertEqual(d.apportion([30,30,30,30],2),[30,30,29,29,2])
        self.assertEqual(d.apportion([80,40],120),[0,0,120])

    def test_reject_meter_and_stage(self):
        g=np.eye(7)
        u=np.arange(7)/21.
        plan=quantize.optimize(g,u,float(u@u))
        d.replay(plan,g,u,float(u@u),Counter())
        corrupt=deepcopy(plan)
        corrupt['work']['offers']+=1
        with self.assertRaisesRegex(ValueError,'meter'):
            d.replay(corrupt,g,u,float(u@u),Counter())
        corrupt=deepcopy(plan)
        corrupt['stages'][0][0]+=1.e-7
        with self.assertRaisesRegex(ValueError,'loss'):
            d.replay(corrupt,g,u,float(u@u),Counter())


if __name__=='__main__':
    unittest.main()
