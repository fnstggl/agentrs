"""Synthetic controls for exact Hall and all-session equivalence rules."""
from itertools import combinations,product
from random import Random
import unittest

if __package__:
    from . import hall as h
else:
    import hall as h


def tiny(law,pairs):
    return h.model(law,[pairs[i%len(pairs)] for i in range(24)])


def placements(m,word):
    # Enumerate every occupancy attainable under the removal. No greedy assignment.
    forbidden = [1<<i for i in range(10)] if m[0]=='reserve' else [0]
    states = [{z} for z in forbidden]
    out = []
    masks = ((),)+tuple(tuple(1<<i for i in t) for t in m[1])
    for token in word:
        available = [{mask|bit for mask in layer for bit in masks[token] if not mask&bit}
                     for layer in states]
        out.append(all(available))
        if out[-1]:
            states = available
    return bytes(out)


class Checks(unittest.TestCase):
    def test_domain(self):
        for law,pair in [('single',[1,2]),('reserve',[1,1]),('fill',[2,1]),
                         ('reserve',[0,True]),('fill',[-1,2]),('fill',[0,10])]:
            with self.assertRaises(ValueError):
                tiny(law,[pair])
        for u in (-1,25,True):
            with self.assertRaises(ValueError):
                h.play([u],tiny('single',[[1]]))

    def test_occupancy(self):
        rng = Random(13371)
        for law in ('single','reserve','fill'):
            for _ in range(32):
                m = h.model(law,[(rng.randrange(10),) if law=='single' else
                                   rng.choice(h.PAIRS) for i in h.CLASSES])
                for i in range(8):
                    w = [rng.randrange(25) for j in range(24)]
                    self.assertEqual(placements(m,w),h.play(w,m))

    def test_ambiguity(self):
        triangle = [(0,1),(0,2),(1,2)]
        star = [(0,1),(0,2),(0,3)]
        a,b = (tiny('fill',t) for t in (triangle,star))
        for w in product(range(4),repeat=3):
            self.assertEqual(h.play(w,a),h.play(w,b))
        self.assertEqual(h.witness(a,b),(1,1,2,3))
        for name in ('reserve','fill'):
            self.assertIsNone(h.witness(tiny(name,star),tiny(name,[(1,7),(2,7),(7,9)])))
        self.assertIsNone(h.witness(tiny('single',[(0,),(1,),(2,)]),tiny('reserve',star)))
        ring = [(i,i+1) for i in range(9)]+[(0,9)]
        direct = tiny('single',[(b,) for b in h.BENCHES])
        self.assertEqual(len(h.witness(direct,tiny('reserve',ring))),10)
        self.assertEqual(h.play([1,0,2,3,1],tiny('reserve',triangle)),bytes([1,0,1,0,0]))
        self.assertEqual(h.play([1,0,2,3,1],tiny('fill',triangle)),bytes([1,0,1,1,0]))

    def test_classification(self):
        # For four labels all Fill witnesses have length at most four.
        # Binary independence is determined by sets of distinct columns.
        alphabet = list(combinations(range(4),2))
        rng = Random(95059)
        m = [tiny(law,[(rng.randrange(4),) if law=='single' else rng.choice(alphabet)
                      for _ in range(4)]) for law in ('single','reserve','fill') for j in range(18)]
        words = list(product(range(1,5),repeat=4))
        signatures = [h.evaluate(words,t) for t in m]
        for i,j in combinations(range(len(m)),2):
            self.assertEqual(h.witness(m[i],m[j]) is None,signatures[i]==signatures[j])


if __name__=='__main__':
    unittest.main()
