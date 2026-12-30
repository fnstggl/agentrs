from unittest import TestCase
import numpy as np
from lab.indicator import ridge
from lab.reassign import marginal


class Marginal(TestCase):
    def test_cold_gain(self):
        rng=np.random.default_rng(9)
        for k in [1,5,15]:
            f=rng.integers(0,2,(16,140)).astype(float)
            g=rng.integers(0,2,(256,140)).astype(float)
            y=rng.integers(0,9,16)
            t=rng.uniform(0,8,256)
            f[:,0]=1
            f[:,1]=1
            def error(ids):
                w=ridge(f[:,ids],y)
                self.assertAlmostEqual(w.sum(),8)
                return np.square(t-g[:,ids]@w).sum()
            fixed=list(range(k))
            old=error(fixed)
            computed=marginal(f[:,fixed],y,f,g[:,fixed],t,g)
            expected=[old-error(fixed+[j]) for j in range(f.shape[1])]
            np.testing.assert_allclose(computed,expected,atol=1e-8,rtol=1e-11)
