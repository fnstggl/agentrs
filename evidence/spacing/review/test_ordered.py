"""Synthetic checks for the cold, marker-specific inverse."""
from collections import Counter
import itertools
import json
from math import factorial
import unittest

import numpy as np

if __package__:
    from . import ordered as m
else:
    import ordered as m


def events(e,line,law):
    g=[t//2 for t in line]
    active=set()
    for i in range(1,len(g)):
        a,b=g[i-1],g[i]
        same=e[a]%3==e[b]//3
        if law=='Repeat' and a==b or law=='Touch' and same or law=='Fuse' and same and i-1 not in active:
            active.add(i)
    return len(active)


def meter(law,e,a,b,c,s):
    def f(w):
        k=events(e,w,law)
        return s*((a*len(w)+b*sum(t&1 for t in w)-c*k+4)//8)
    return f


class TestOrdered(unittest.TestCase):
    def test_code(self):
        for u,v in itertools.product(range(9),repeat=2):
            d=u%3==u//3
            f=v%3==v//3
            r=u%3==v//3
            for law,expected in [('Touch',5*d+9*f+r),('Fuse',3*d+5*f+(r and not (d or f)))]:
                self.assertEqual(events([u,v],m.MARKERS[0],law),expected)
                self.assertEqual(m.count(law,[u,v],m.MARKERS[0]),expected)

    def test_chart(self):
        e=[4,8,6,0,2,1,5,3,7]*2
        for law in ('Touch','Fuse'):
            for a,b,c in itertools.product((80,87,112),(8,16,24),(16,27,32)):
                y=tuple(map(meter(law,e,a,b,c,1),m.BEGIN))
                states=m.initial(y)
                pick=[st for st in states if st[:4]==(law,a,b,c)]
                self.assertEqual(len(pick),1)
                self.assertEqual(pick[0][4],tuple(int(j%4==0) for j in e))
                for k,r in enumerate(pick[0][-1]):
                    if r>=0:
                        self.assertEqual(e[2*k]%3==e[2*k+1]//3,bool(r))

    def test_basis(self):
        known=[0,0,4,4,8,8]+[-1]*12
        st=('Touch',80,8,16,(1,)*6+(0,)*12,(-1,)*9)
        bill=Counter()
        bank=m.complete(st,known,[],bill)
        self.assertEqual(len(bank),factorial(12)//(2**6))
        self.assertEqual(len(bank),m.MAXIMUM)
        self.assertEqual(bill['marker_support'],m.MAXIMUM)
        # For every given first off-edge, four possible followers have the
        # required left class, all distinct from that edge's type.
        q=np.array([6,7],dtype=np.uint8)
        n=m.native().spacing_filter(len(bank),bank.ctypes.data,0,q.ctypes.data,len(q),1)
        self.assertEqual(n,m.MAXIMUM*4//11)
        self.assertTrue(np.all(bank[:n,6]%3==bank[:n,7]//3))

    def test_native_forecasts(self):
        rng=np.random.default_rng(123456)
        bank=[rng.permutation(m.DEFAULT).tolist() for _ in range(75)]
        for law in ('Touch','Fuse'):
            for size in (1,2,16,48):
                glyphs=rng.integers(0,18,size=(12,size)).tolist()
                truth=[[events(e,[2*k for k in word],law) for e in bank] for word in glyphs]
                self.assertEqual(m.forecast(bank,glyphs,law=='Fuse',Counter()).tolist(),truth)

    def test_repeated_separator(self):
        d=(1,)*6+(0,)*12
        a=('Touch',96,16,16,d,(0,)*9)
        b=('Fuse',96,16,30,d,(0,)*9)
        self.assertEqual(m.scalar(a,0,16,0),m.scalar(b,0,16,0))
        w=m.repeat_question([a,b])
        self.assertNotEqual(*[m.scalar(state,w[0]//2,len(w),sum(t%2 for t in w)) for state in (a,b)])

    def test_synthetic_roundtrip(self):
        e=[4,8,6,0,2,1,5,3,7]*2
        for law in ('Keep','Repeat','Touch','Fuse'):
            read=meter(law,e,85,11,23,-1)
            x=[[0],[1]]
            y=list(map(read,x))
            buyer=m.Buyer()
            while len(x)<32:
                w,info=buyer.buy_with_stats(x,y)
                self.assertTrue(1<=len(w)<=16)
                if len(x)==16:
                    self.assertEqual(w,m.buy(x,y))
                    json.dumps(m.solve_with_stats(x,y))
                x.append(w)
                y.append(read(w))
            (kind,edges),info=m.solve_with_stats(x,y)
            self.assertEqual(kind,law)
            self.assertEqual(sorted(edges),sorted(e))
            self.assertEqual(y,list(map(meter(kind,edges,85,11,23,-1),x)))
            if law in ('Touch','Fuse'):
                self.assertEqual(info['conditional_support'],1)
                self.assertTrue(info['support_exact'])
                for i,j in itertools.product(range(18),repeat=2):
                    self.assertEqual(e[i]%3==e[j]//3,edges[i]%3==edges[j]//3)
            with self.assertRaises(ValueError):
                m.buy(x,y)

    def test_rejection(self):
        for x,y in [([[1],[0]],[10,9]),([[0],[1],[36]],[10,11,12]),
                    ([[0],[1]],[10,-11]),([[0],[1],m.MARKERS[1]],[10,11,12])]:
            with self.assertRaises(ValueError):
                m.buy(x,y)


if __name__=='__main__':
    unittest.main()
