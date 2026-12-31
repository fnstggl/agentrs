"""Independent analytic checks. No calls to the device port."""
from itertools import product
import unittest
import numpy as np
if __package__:
    from . import interval_check as v
    from . import impulse
else:
    import interval_check as v
    import impulse


class Interval(unittest.TestCase):
    def test_zero_continuation(self):
        for a,b in product(range(-9,10),repeat=2):
            for kind in v.KINDS[3:]:
                left,right = a,b
                for _ in range(7):
                    if kind=='cascade':
                        if left<0:
                            right = 0
                    else:
                        left,right = left*(right>=0),right*(left>=0)
                    self.assertEqual(left-right,impulse.after(kind,a,b))

    def test_current_and_prior(self):
        x = np.array([[[0,2,2,1,0,0],[0,2,2,1,0,0],[0,2,2,1,0,0]]])
        self.assertEqual(v.totals([0,1,2,3,-1,2],x).tolist(),[[1,2,3]])
        # The strict feedback test at tick two sees old A=2.
        self.assertEqual(v.totals([0,1,2,3,1,0],x).tolist(),[[1,2,3]])
        x[0,1,2] = 3
        self.assertEqual(v.totals([0,1,2,3,-1,2],x).tolist(),[[1,2,3]])
        self.assertEqual(v.totals([0,1,2,3,1,0],x).tolist(),[[1,3,4]])

    def test_supplement(self):
        path = v.Path(__file__).parent
        saved = v.read(path/'impulse.json')
        regenerated = impulse.review(v.read(v.ROOT/'intervals/visibility.json'))
        v.equal(regenerated,saved,'supplement')
        saved['results']['0-cascade']['probes']['y'][2][7] = 0
        with self.assertRaises(ValueError):
            v.equal(regenerated,saved,'tamper')


if __name__=='__main__':
    unittest.main()
