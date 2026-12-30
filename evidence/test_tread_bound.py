"""Post-hoc diagnostics on host fixtures only."""
from collections import Counter
from itertools import permutations
import unittest
from lab.worlds.tread import _BASES, _independent, _neg, read
from lab.tread_bound import (analyze, classes, terrains, endpoint, kernel, ORIGIN,
                             ACTIONS, device)


class Evidence(unittest.TestCase):
    def test_classes(self):
        expected = {2:Counter(),3:Counter()}
        for v in permutations(range(1,16),4):
            d = sum(a!=b for a,b in zip(v,ORIGIN))
            if d not in expected:
                continue
            if not any(_independent(a,b) for a in v for b in v):
                continue
            if any(_neg(a) in v[:i] for i,a in enumerate(v)):
                continue
            prim = sum(_neg(a)!=a for a in v)
            if d==2 and prim<3 or d==3 and prim!=2:
                continue
            if min(sum(a!=b for a,b in zip(v,base)) for base in _BASES)==d:
                expected[d][kernel(endpoint(v))]+=1
        for d,kind in [(2,'two'),(3,'three')]:
            counts = {k:n for k,_,n in classes(kind,tuple(range(4)))}
            self.assertEqual(counts,dict(expected[d]))
            self.assertEqual(len(counts),180 if d==2 else 12)

    def test_terrain(self):
        all_bits,masks = terrains()
        # Three order-two shifts, each with C(8,4)=70 invariant terrains.
        # Any two generate the full even subgroup with C(4,2)=6 invariant.
        self.assertEqual(all_bits.bit_count(),12870-3*70+2*6)
        self.assertTrue(all(2*m.bit_count()==all_bits.bit_count() for m in masks))

    def test_evidence(self):
        for kind in ('two','three'):
            for h in range(100,105):
                host=device(h,0,kind)
                self.assertEqual(analyze(h,0,kind,[])['ceiling'],.5)
                words=[[i for i,n in enumerate(t) for _ in range(n)] for t in ACTIONS]
                rows=[(w,read(host,w)) for w in words]
                full=analyze(h,0,kind,rows)
                self.assertEqual((full['p_map'],full['p_true'],full['ceiling'],
                                  full['determined'],full['realized']),(1,1,1,256,1))
                measured=analyze(h,0,kind,rows[:16])
                self.assertGreaterEqual(measured['determined'],16)
                self.assertGreaterEqual(measured['p_map'],measured['p_true'])
                self.assertGreater(measured['p_true'],0)
