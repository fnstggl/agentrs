"""Separators, visibility and state-space checks on invented examples only."""
import unittest
from random import Random
from itertools import combinations
from collections import Counter

from coating import host
if __package__:
    from . import pair_buyer as b, pair_check
else:
    import pair_buyer as b
    import pair_check


class Challenge(unittest.TestCase):
    def test_small(self):
        def add(i,j):
            return ((i//4+j//4)%4)*4+(i+j)%4
        by_pair,by_triple = {},{}
        for support in combinations(range(16),3):
            shifted = [frozenset(add(i,t) for i in support) for t in range(16)]
            canonical = min(tuple(sorted(v)) for v in shifted)
            pairs = tuple(len(shifted[0]|row) for row in shifted)
            triples = tuple(len(shifted[0]|x|y) for x in shifted for y in shifted)
            by_pair.setdefault(pairs,set()).add(canonical)
            self.assertEqual(by_triple.setdefault(triples,canonical),canonical)
        self.assertEqual(len(by_triple),35)
        self.assertTrue(any(len(v)>1 for v in by_pair.values()))

    def test_visibility(self):
        a,c = [(k,list(range(17)),9,8,-1) for k in ('Single','Double')]
        for t in ([0],[0,24]):
            self.assertEqual(host.detail(a,t),host.detail(c,t))
        self.assertNotEqual(host.detail(a,[0,24,0]),host.detail(c,[0,24,0]))
        self.assertEqual(len({*b.SHIFTS,*(b.negative(i) for i in b.SHIFTS)}),47)
        pair_check.calibration_proof()

    def test_reflection(self):
        tile = Random(99557).sample(range(64),17)
        left = sum(1<<t for t in tile)
        right = sum(1<<b.negative(t) for t in tile)
        self.assertNotIn(right,b.shifts(left))
        for mode in ('Single','Double'):
            readings = []
            for mask in (left,right):
                s = mode,b.positions(mask),22,7,1
                got,tape,ask = b.acquire(host.port(s))
                self.assertEqual(got,mode)
                self.assertEqual(len(tape['x']),27)
                readings.append(tape)
            self.assertEqual(*readings)
            word,values = b.split(mode,[(22,7,left),(22,7,right)],Counter())
            self.assertLessEqual(len(word),6)
            self.assertNotEqual(*values)

    def test_exact(self):
        rng = Random(100941)
        for m in ('Single','Double'):
            for a in (9,23,17):
                original = m,rng.sample(range(64),17),a,1 if a==9 else 12,-1
                fitted,record = b.run(host.port(original))
                self.assertTrue(all(w['complete'] for w in record['inversions']))
                self.assertEqual(len(record['x']),32)
                self.assertEqual(original[2:],fitted[2:])
                shifts = b.shifts(sum(1<<v for v in fitted[1]))
                self.assertIn(sum(1<<v for v in original[1]),shifts)

    def test_unknown(self):
        src = ('Single',Random(244).sample(range(64),17),19,3,1)
        selected,observed = b.run(host.port(src),cap=0)
        self.assertIsNone(selected)
        self.assertFalse(all(w['complete'] for w in observed['inversions']))


if __name__=='__main__':
    unittest.main()
