"""Checks on the hand-designed buyer. No pilot data or simulator imports."""
from collections import Counter
import itertools
import math
from random import Random
import unittest

import numpy as np

if __package__:
    from . import challenge as c
    from .challenge_synthetic import trial,cost
else:
    import challenge as c
    from challenge_synthetic import trial,cost


def native_cost(rows,word,k):
    v=np.asarray(word,np.int32)
    out=np.empty(len(rows),np.int32)
    c.native().bitcost_filter(int(k=='Trend'),c.ptr(rows),len(rows),c.ptr(v),len(word),c.ptr(out))
    return out


class Tests(unittest.TestCase):
    def test_gamma(self):
        for t in range(-30,31):
            ix=2*t if t>=0 else -2*t-1
            self.assertEqual(2*(ix+1).bit_length()-1,1+2*abs(t).bit_length())
        r=Random(11235)
        rows=np.array([r.sample(c.CONTROL,36) for _ in range(80)],np.uint8)
        for k in c.DYNAMIC:
            for n in range(11):
                w=[r.randrange(576) for _ in range(n)]
                self.assertEqual(native_cost(rows,w,k).tolist(),
                                 [cost(k,x,0,w) for x in rows.tolist()])

    def test_extensions(self):
        states=c.Bank('Delta',[30,39,120])
        states.expand()
        self.assertEqual((states.m,len(states.tab)),(10,108598))
        P=math.factorial(36)//(math.factorial(6)**7)
        self.assertEqual(states.summary()['worlds'],P)
        self.assertAlmostEqual(states.prob[states.tab[:,0]==states.tab[:,1]].sum(),1/7)
        tab=states.tab[:,:10]
        self.assertEqual(len({bytes(r) for r in tab}),len(tab))
        self.assertTrue((tab[:,1:]<=1+np.maximum.accumulate(tab[:,:-1],axis=1)).all())
        for j in range(6):
            self.assertTrue(np.array_equal(6-states.left[:,j],(tab==j).sum(1)))
        s=[8,0,8,8,8,9,9,1,0,1]
        word=[16*i+v for i,v in enumerate(s)]
        out=native_cost(states.tab,word,'Delta')
        self.assertEqual(np.unique(out).tolist(),list(range(22,91,2)))
        for price in range(22,91,2):
            q=states.tab[np.where(out==price)[0][0]]
            self.assertEqual(cost('Delta',q,0,word),price)
        report=states.consume(word,[30,39,120,100])
        self.assertEqual(report['levels'],35)
        n=states.summary()['worlds']
        states.expand()
        self.assertEqual(n,states.summary()['worlds'])

    def test_long_separation(self):
        v=list(range(6))*6
        w=v.copy()
        w[0],w[1]=w[1],w[0]
        t=[0]*16+[15,96]
        for k in c.DYNAMIC:
            self.assertGreaterEqual(abs(cost(k,v,0,t)-cost(k,w,0,t)),8)

    def test_trend_spread(self):
        # First value, second value and third value. No sequence has both
        # zero and ten total half-fees at the second and third events.
        patterns=np.array([[0,a,b]+[0]*33 for a in range(2) for b in range(a+2)],np.uint8)
        for u,v,t in itertools.product(range(16),repeat=3):
            word=[u,16+v,32+t]
            out=native_cost(patterns,word,'Trend')
            self.assertLessEqual(int(out.max()-out.min()),18)

    def test_guard(self):
        # First three displays are equidistant between near-edge slope
        # estimates for a Level and Delta. The fourth distinguishes them.
        bill=Counter()
        y=[30.,38.6,111.]
        c.choose(c.OPEN,y,True,bill)
        self.assertEqual(bill['guard'],1)
        for m,expected in [(46.2,'Delta'),(121.125,'Level')]:
            kind,_=c.choose(c.OPEN+[[15]*10],y+[m],True,bill)
            self.assertEqual(kind,expected)

    def test_roundtrips(self):
        for k in c.DYNAMIC:
            record=trial(7722061,k)
            self.assertGreater(record['16']['worlds'],1)
            self.assertEqual(record['32']['worlds'],1)
            self.assertTrue(record['32']['correct'])
        for k in ('Raw','Reverse','Level'):
            self.assertTrue(trial(810091,k,7 if k=='Level' else 0)['16']['correct'])


if __name__=='__main__':
    unittest.main()
