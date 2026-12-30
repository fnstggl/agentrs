import unittest
import numpy as np
from lab.partition_buy import information,valuations


class Splits(unittest.TestCase):
    def test_variance(self):
        rng=np.random.default_rng(785)
        for n in (3,7,77):
            Y=rng.integers(2,size=(20,n)).astype(float)
            H=rng.integers(2,size=(8,n)).astype(float)
            p=rng.random(n)
            p/=p.sum()
            def cost(weights):
                m=H@weights
                return np.mean(m*(1-m))
            def direct(y):
                parts=[p*y,p*(1-y)]
                return cost(p)-sum(z.sum()*cost(z/z.sum()) for z in parts if z.sum())
            np.testing.assert_allclose(information(H,Y,p),[direct(y) for y in Y],atol=1e-12)
    def test_overconfident(self):
        Y=np.array([[0]*7+[1],[0]*4+[1]*4],float)
        p=np.array([1.]*7+[7.])/14
        self.assertEqual(valuations('bank',Y,Y,p,3).argmax(),0)
        self.assertEqual(valuations('protect',Y,Y,p,3).argmax(),1)
