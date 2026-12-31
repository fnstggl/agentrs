"""Small exact alternatives and malformed count channels."""
from fractions import Fraction as F
from itertools import product
import unittest
if __package__:
    from . import check_refit_bound as r
else:
    import check_refit_bound as r


class TestRefit(unittest.TestCase):
    def test_fixture(self):
        self.assertEqual(r.maximum([1,1,1,1],[2,2,2,-2])[:2],(3,3))
        self.assertEqual(r.maximum([0,0,1,2,2],[0,0,4,0,0])[:2],(4,5))
        self.assertEqual(r.maximum([0,1,2],[5,2,-1])[:2],(3,3))

    def test_inclusive(self):
        y=[0,F(9,5),0]
        self.assertEqual(r.maximum([0,1,2],y)[:2],(3,3))
        self.assertEqual(r.maximum([0,1,2],y,r.EPS-F(1,10**12))[:2],(2,3))

    def test_collision(self):
        with self.assertRaisesRegex(ValueError,'overlap'):
            r.maximum([7,7],[0,1])
        with self.assertRaisesRegex(ValueError,'count channel'):
            r.maximum([9],[1])

    def test_small_exhaustion(self):
        # Integer target and radius one on columns 0,1,2. Every feasible
        # subset has a solution on the half-unit grid in this finite range.
        x=[0,0,1,2]
        for y in product((-3,0,3),repeat=4):
            best=max(sum(abs(2*t-m*z-b)<=2 for z,t in zip(x,y))
                     for m in range(-16,17) for b in range(-24,25))
            self.assertEqual(r.maximum(x,y,F(1))[0],best)


if __name__=='__main__':
    unittest.main()
