"""Structural and finite checks on synthetic jobs only."""
import itertools
from math import factorial
from random import Random
import unittest
import numpy as np
if __package__:
    from . import challenge as c, challenge_limits as limits, challenge_synthetic as syn
else:
    import challenge as c, challenge_limits as limits, challenge_synthetic as syn


class Tests(unittest.TestCase):
    def test_orbit_inventory(self):
        bounds=limits.run()
        for ordered,key in enumerate(('Coupled','Handoff')):
            counts=bounds[key]['orbits']
            self.assertEqual([c.extensions(ordered,0,0,m) for m in range(1,25)],counts)
            _,_,mass=c.catalog(ordered)
            current={(0,0)}
            for i in range(24):
                nxt=set()
                for u,q in current:
                    children=list(c.choices(ordered,u,q))
                    self.assertEqual(len({a for a,b,t in children}),len(children))
                    self.assertEqual(sum(int(mass[b,t]) for a,b,t in children),
                                     int(mass[u,q])*(56 if ordered else 28))
                    nxt.update((b,t) for _,b,t in children)
                current=nxt

    def test_native(self):
        gen=Random(2411)
        pairs=[[gen.sample(range(8),2) for _ in range(24)] for _ in range(128)]
        tab=np.array([[a+8*b for a,b in row] for row in pairs],np.uint8)
        for n in range(11):
            w=[gen.randrange(192) for _ in range(n)]
            self.assertEqual(c.symbolic(c.physical(w)),w)
            for o,k in enumerate(('Coupled','Handoff')):
                scores=[syn.terminal(k,c.decode(v),0,c.physical(w)) for v in tab]
                self.assertEqual(c.evaluated(o,tab,w).tolist(),scores)

    def test_long(self):
        for o,k in enumerate(('Coupled','Handoff')):
            for x in itertools.permutations(range(4),2):
                for y in itertools.permutations(range(4),2):
                    for long in (False,True):
                        ticks=[]
                        for i in range(2):
                            for d,e in (((8,8),(4,8),(8,4)) if long else ((1,1),(1,2),(2,1))):
                                w=([8*i]*12 if long else [])+[8*i+d-1,8*(1-i)+e-1]
                                ticks.append(syn.terminal(k,[x,y],0,w))
                        self.assertEqual(ticks,limits.two_types(o,x,y,long))

    def test_control(self):
        w=c.physical(c.LANE)
        fixed=[syn.terminal('Lane',c.CONTROL,j,w) for j in range(5)]
        self.assertEqual(fixed,[40,38,36,34,32])
        self.assertEqual(syn.terminal('Serial',c.CONTROL,0,w),42)
        for k,cost in [('Coupled',160),('Handoff',88),('Lane',160),('Invert',160)]:
            self.assertEqual(syn.terminal(k,c.CONTROL,1,c.ROOT[-1]),cost)

    def test_coupled_alias(self):
        star=[[0,1],[0,2],[0,3]]*8
        triangle=[[0,1],[0,2],[1,2]]*8
        a=np.array([[u+8*v for u,v in t] for t in (star,triangle)],np.uint8)
        self.assertEqual(*c.conflict_signatures(a).tolist())
        self.assertNotEqual(syn.signature('Handoff',star),syn.signature('Handoff',triangle))

    def test_regression(self):
        for k in ('Coupled','Handoff'):
            t=syn.trial(250719,k)
            self.assertGreater(t['16']['canonical'],1)
            self.assertEqual(t['32']['canonical'],1)
            self.assertEqual(t['32']['hits'],128)
            self.assertTrue(t['32']['structural_signature'])


if __name__=='__main__':
    unittest.main()
