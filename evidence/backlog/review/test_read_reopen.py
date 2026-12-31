"""Artificial masks and paid responses only."""
from collections import Counter
import unittest
from math import log
import numpy as np
if __package__:
    from . import read_reopen as late
else:
    import read_reopen as late


class CheckBranches(unittest.TestCase):
    def test_paid_alignment(self):
        t=dict(x=[[i%28]*12 for i in range(32)],y=[[1]*12 for _ in range(32)])
        a,b=late.supplied(t,'replay-cold')
        self.assertEqual(a,t['x'][:16]*2)
        x,y=late.supplied(t,'mutate-cold')
        self.assertEqual(x,t['x'])
        self.assertEqual(y[:24],b[:24])
        self.assertEqual(y[24:],[[-1]*12]*8)
        self.assertEqual(t['y'][31],[1]*12)
        self.assertEqual(late.supplied(t,'stop24-cold'),(x[:24],y[:24]))
        with self.assertRaises(ValueError):
            late.supplied(t,'unknown-cold')

    def test_marginal(self):
        # One unknown with outcomes +1 and -1 at multipliers 2 and 1.
        X=np.zeros((2,14),int)
        X[:,1]=[2,-1]
        mass=((1+.4)*(1-.2)+(1-.4)*(1+.2))/2
        for s in (-2,0,2):
            v=np.zeros(14,int)
            v[1]=s
            score,g=late.mix.condition(X,v,Counter())
            self.assertAlmostEqual(score,log(mass),12)
            self.assertEqual(g.tolist(),[0]*14)

    def test_zero_and_reveal(self):
        loads=[0,2]+[1]*12
        words=np.array([[1]*4,[3]*4])
        u=np.array([[0,.99,.99,.99],[0,.99,.99,.99]])
        levels=[]
        for law in (late.m.HOLD,late.m.UNDO):
            v=([-1,loads,law,late.m.READ],1)
            _,z=late.actual(v,words,u)
            self.assertEqual(z[0].tolist(),[0]*4)
            levels.append(z[1].tolist())
        self.assertEqual(levels,[[0,4,4,4],[0,4,0,0]])


if __name__=='__main__':
    unittest.main()
