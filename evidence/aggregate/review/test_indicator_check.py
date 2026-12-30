"""Small independent checks for the aggregate execution and risk audit."""
from collections import Counter
from fractions import Fraction
from itertools import product
from random import Random
import unittest
import numpy as np

if __package__:
    from . import indicator_check as review
else:
    import indicator_check as review


class IndicatorReview(unittest.TestCase):
    def test_store_and_packing(self):
        vm = review.api.assemble([('store',0,1,2)])
        self.assertEqual(vm.run([7,0,4,6,4]),[1,0,1,0,0])
        terms = tuple((('store','select','plain')[i%3],i%12,(i+1)%12,(i+2)%12) for i in range(16))
        mixed = review.api.assemble(terms)
        self.assertEqual(mixed.dump(), review.body(terms))
        self.assertEqual(mixed.run([4095,0]), [65535,0])
        self.assertEqual(mixed.run([4095,0,4])[-1] & 1,1)
        self.assertEqual(mixed.run([4])[0] & 1,0)

    def test_conditional_mass(self):
        # The other nine switch values cancel in the exact ratio.
        terms = ((0,1,2),(1,2,0),(0,2,1))
        hits = 0
        for last in range(8):
            hist = Counter()
            for a,b in product(range(8),repeat=2):
                packed = review.trace('store',terms,(a,b,last))[-1]
                hist[packed.bit_count()] += 1
            hits += max(hist.values())
        self.assertEqual(review.current_limits(terms,3)[0],Fraction(hits,512))

    def test_cancellation(self):
        # Paired selectors can implement a linear count even with distinct triples.
        wiring = tuple(x for i in (0,3,6,9) for x in [(i,i+1,i+2),(i+2,i+1,i)])
        cert = review.select_certificate(wiring)
        self.assertEqual(cert['sum8_errors'],0)
        self.assertEqual(cert['free_errors'],0)

    def test_rational_fit(self):
        r = Random(3902)
        y = [r.randrange(9) for _ in range(16)]
        for n in (1,2,8,12,16):
            mats = [[[r.randrange(2) for _ in range(n)] for _ in y], [[0]*n for _ in y]]
            actual = review.api.ridge(np.array(mats,float),np.array(y,float))
            for matrix, observed in zip(mats,actual,strict=True):
                exact = review.exact_ridge(matrix,y)
                self.assertEqual(sum(exact),8)
                np.testing.assert_allclose(observed,list(map(float,exact)),rtol=0,atol=1e-10)
        self.assertEqual(review.api.round_count(np.array([-.1,.5,3.5,8.9])).tolist(),[0,1,4,8])

    def test_late_refit(self):
        e = review.refit_example()
        self.assertEqual(e['weights'], [['4','4'],['4/3','20/3']])
        self.assertEqual(e['outputs'], [[4,4],[1,1]])

    def test_example_witnesses(self):
        systems,_ = review.source(0)
        w = systems['store'][1]
        self.assertEqual([review.plant.answers(('select',w,0),(m,)*4)
                          for m in (1078,3017)], [1,2])
        self.assertEqual([review.plant.answers(('store',w,0),(m,0,0,1101))
                          for m in (0,4095)], [0,7])


if __name__ == '__main__':
    unittest.main()
