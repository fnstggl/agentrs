"""Synthetic algebra and design checks, without any target draws."""
from random import Random
import unittest
import numpy as np

if __package__:
    from . import count_bounds as bounds, count_design as design, count_geometry as geometry
    from .count_alias import pair_structure
else:
    import count_bounds as bounds, count_design as design, count_geometry as geometry
    from count_alias import pair_structure


def scalar(mode,triple,word):
    a,b,c = map(int,triple)
    active = 0
    for x in word:
        if x>>b&1:
            active = x>>a&1
    if mode=="plain":
        return x>>a&1
    if mode=="select":
        return x>>(a if x>>b&1 else c)&1
    return active & (x>>c&1)


class TestCounts(unittest.TestCase):
    def test_features(self):
        r = Random(9137)
        for mode in design.MODES:
            for n in (4,8):
                qs = [tuple(r.randrange(4096) for _ in range(n)) for _ in range(5)]
                F = design.features(mode,qs)
                for w,row in zip(qs,F,strict=True):
                    expected = [scalar(mode,t,w) for t in design.TRIPLES]
                    self.assertEqual(row.tolist(),expected)

    def test_individual_witnesses(self):
        qs = [(0,0,(1<<a)+(1<<b),(1<<a)+(1<<c)) for a,b,c in design.TRIPLES]
        np.testing.assert_array_equal(design.features("store",qs),np.eye(len(qs)))

    def test_combinatorics(self):
        counts = bounds.firing_counts()
        self.assertEqual(sum(counts.values()),2**48)
        second = geometry.second("store",steps=4)
        self.assertAlmostEqual(sum(k*k*n for k,n in counts.items())/2**48,second.sum(),places=7)

    def test_pair_equivalence(self):
        # Opposite triples with shared middle collapse to the two endpoint bits.
        idx = {tuple(t):i for i,t in enumerate(design.TRIPLES)}
        left = np.array([idx[(0,b,1)] for b in range(2,12)])
        right = np.array([idx[(1,b,0)] for b in range(2,12)])
        self.assertEqual(len(np.unique(pair_structure(left,right))),1)
        probes = [(0,0,0,u) for u in range(4096)]
        F = design.features("select",probes)
        np.testing.assert_array_equal(F[:,left[0]]+F[:,right[0]],
                                      np.array([(u&1)+((u>>1)&1) for u in range(4096)]))

    def test_opening_and_blind_rank(self):
        for q in (design.design(),design.paired()):
            self.assertEqual(len(q),30)
            for mode in design.MODES:
                obs = design.features(mode,[(0,)*4,(4095,)*4])
                self.assertTrue(np.all(obs[0]==0) and np.all(obs[1]==1))
            ordinary = np.array([[(w[-1]>>i)&1 for i in range(12)] for w in q[:11]])
            self.assertEqual(np.linalg.matrix_rank(np.vstack([ordinary,np.ones(12)])),12)


if __name__=="__main__":
    unittest.main()
