"""Tests for the parity encoding and constructive 32-purchase procedure."""
import unittest
from itertools import product
from swatches.review import rival as r
from swatches.review.rival_check import show,trial,chart,shapes


class TestRival(unittest.TestCase):
    def test_restore(self):
        # Translate the star center to zero. A trip back must restore
        # both the current reference and the meaning of the next test.
        for m,x,y in product((2,3),range(64),range(64)):
            z=show(m,[0,x,y],0,[0,1,0,2])
            self.assertEqual(z,[0,int(x.bit_count()<=2),int(x.bit_count()<=2),
                                int(y.bit_count()<=2)])

    def test_parity(self):
        for h in range(7):
            p=chart(h)
            keys=[0,*r.PAIRS,*r.LARGE]
            for i,(a,b,c) in enumerate(r.TRIPLES):
                w=[0,keys.index(r.mask(a,b)),keys.index(r.mask(a,c)),keys.index(r.mask(b,c))]
                self.assertEqual(show(3,p,0,w)[3],r.CODES[h][i])
            for mode in (2,3):
                trial(p,mode,h%2)

    def test_lengths(self):
        rows=shapes()
        self.assertEqual([sum(q['tests']) for q in rows],[42,42,42,41,37,19,6])
        self.assertEqual([len(q['lengths']) for q in rows],[3,3,3,3,3,2,1])

    def test_bypass(self):
        for m,h in product((0,1),(0,1)):
            trial(None,m,h)


if __name__=='__main__':
    unittest.main()
