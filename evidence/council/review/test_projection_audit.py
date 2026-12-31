"""Small independent spot checks and negative tests for the projected score reader."""
from fractions import Fraction as F
from itertools import product
import math
import numpy as np
import unittest
if __package__:
    from . import projection_audit as r
else:
    import projection_audit as r


def profiles():
    # Include all three voting modes and very unequal multiplicities.
    draws=np.zeros((384,76),np.uint8)
    draws[:,1:26]=np.arange(25)
    draws[15:,0]=1
    draws[15:,2:26]=np.arange(24,0,-1)
    draws[40:,0]=2
    draws[40:,26:51]=np.arange(25)
    draws[40:,51:76]=np.arange(25)
    draws[60:,0]=3
    return draws


def programs():
    natural=list(range(25))
    back=[0]+list(range(24,0,-1))
    return [[False,[natural]],[False,[back]],[False,[back,natural,natural]],
            [True,[back,natural,natural]]]


class Test(unittest.TestCase):
    def test_rng(self):
        self.assertEqual(next(r.random64(5489)),14514284786278117030)
        x=r.synthetic()
        self.assertEqual(x.shape,(320,25))
        self.assertGreater(int(x.min()),0)
        self.assertTrue(all(len(set(t))<=6 for t in x[1::2]))

    def test_code_and_word(self):
        items=programs()
        for pair in items:
            self.assertEqual(r.parse(r.encode(*pair)),pair)
        for c in ['-'+'a'*24,'-'+'b'*24,'+'+r.encode(*items[0])[1:]]:
            with self.assertRaises(ValueError):
                r.parse(c)
        votes,mode,ix=r.rules(profiles(),items)
        x=[[4,1,0,3,3,1,3,0,4],[3,2,1,4,9,1,10,8,12]]
        z=r.calculate(x,votes,mode)
        for graph,j in zip(items,ix[384:]):
            self.assertEqual(z[j].tobytes(),r.s.signals(x,*graph))
        self.assertEqual(ix[384],ix[386])
        self.assertNotEqual(ix[386],ix[387])

    def test_head(self):
        c=(3,1,1,2)
        wt,ll,head=r.statistics(c)
        values=[]
        for u,v in r.LEVELS:
            p=F(u,100)
            q=F(v,100)
            values.append((1-p)**3*p*(1-q)*q*q)
        self.assertEqual(wt,sum(values)*100**7)
        self.assertAlmostEqual(ll,math.log(float(sum(values)/18)))
        self.assertEqual(tuple(head),r.s.posterior(c))

    def test_nonuniform_weights(self):
        x=[[0]*9,[0]+[1]*8,[1,0,2,0,1,0,2,0,1]]
        y=[[0]*8,[1]+[0]*7,[0,1]*4]
        m=r.Reconstruction(x,y,profiles(),programs())
        self.assertEqual(sorted(m.repetitions.tolist()),[25,35,324])
        for i,j in product(m.index,repeat=2):
            self.assertAlmostEqual(m.risk[i]-m.risk[j],float(m.exact_rank(i)-m.exact_rank(j)))
        with self.assertRaises(ValueError):
            r.observe({},'tampered',.01,.013)


if __name__=='__main__':
    unittest.main()
