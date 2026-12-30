import unittest
from itertools import product
from collections import Counter
from lab.spool import (solve,complete,compile_graph,start,refit,fit_all,examples,Program,
                       predict,forecast,flatten,encode,rank,interact,incumbent)
from lab.spool_screen import device,trace,randoms
from lab.spool_counter import origin,different,physical
from lab.spool_library import solve as bank

class Spool(unittest.TestCase):
    def test_symbolic_dual(self):
        m=((-2,-3,1,0),(0,0,-1,1))
        n=((-2,-3,1,0),(0,0,-1,0))
        w=origin(m)(n)
        self.assertNotEqual(predict(m,w),predict(n,w))
        self.assertIsNone(origin(m)(m))
        for u in product(range(4),repeat=len(w)-1):
            self.assertEqual(predict(m,u),predict(n,u))
        g,s=physical(m)
        x,r=physical(n)
        self.assertEqual(len(w),len(different((g,[q[0] for q in s]),(x,[q[0] for q in r]))))
    def test_exhaustive_two_slots(self):
        for seed in range(9021,9024):
            b,t,w=device(seed,'practice')
            d=[(x,trace(t,x)) for x in w+randoms(str(seed),5,9)]
            l,m=start(d)
            z=Counter()
            parts=solve(m,examples(d,l),z,'test',cap=50000,quota=50000,max_size=2)
            self.assertFalse(z['frontier'])
            a,count=bank(d)
            self.assertEqual(count['misses'],0)
            self.assertTrue(fit_all(a,d,l))
            # Count all completions, including dormant second registers.
            total=0
            for g in parts:
                free=sum(r.count(None) for r in g)
                if len(g)==1:
                    total+=4**free+5**(free+4)
                else:total+=5**free
            self.assertEqual(count['ties'],total)
    def test_unchanged_and_replay(self):
        for k in ['keep','relabel','splice']:
            s=93881
            b,t,w=device(s,k)
            d=[(x,trace(t,x)) for x in w]
            q=interact(d,lambda x:trace(t,x),Counter(),s)
            raw=q['winner']
            p=Program.load(compile_graph(raw,refit(raw,q['data'])))
            if k!='splice':self.assertEqual(raw,incumbent(start(d)[1]))
            for u in randoms('projection',10,15):
                self.assertEqual(tuple(p.run(list(u)+[0])),forecast(raw,u,refit(raw,q['data'])))
            self.assertEqual(len(rank([raw]*96,Counter(),Counter())),1)
