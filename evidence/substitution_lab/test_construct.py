from itertools import product
from random import Random
from .construct import design,predict
from .regression import prepare,issue
import unittest

class Design(unittest.TestCase):
    def test_exact(self):
        rng=Random(64)
        for _ in range(20):
            tables=[[[(rng.randrange(2),rng.randrange(3)) for a in range(3)] for s in range(3)] for k in range(7)]
            wt=[rng.randrange(1,10) for _ in tables]
            def score(w):
                y=[predict(g,w) for g in tables]
                return sum(x*z for i,x in enumerate(wt) for j,z in enumerate(wt) if y[i]!=y[j])
            x=design(tables,wt,5,256)
            self.assertEqual(x['utility'],max(score(w) for w in product(range(3),repeat=5)))
    def test_identical(self):
        a=[[(0,0),(1,0)]]
        p=design([a,a],[1,9],12)
        self.assertEqual(p['utility'],0)
    def test_delayed(self):
        a=[[(0,0),(0,0)]]
        b=[[(0,1),(0,0)],[(0,0),(1,0)]]
        self.assertEqual(design([a,b],[1,2],2)['word'],(0,1))
