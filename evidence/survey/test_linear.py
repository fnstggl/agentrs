import unittest
import numpy as np
from .acquire import collect
from .linear import covariance
from .links import forecast
from .solve import unit,replay
from lab.traverse import execute,fit


class Linear(unittest.TestCase):
    def test_sign(self):
        c=covariance()
        self.assertLess(np.abs(c-c.T).max(),1.e-9)
        self.assertAlmostEqual(c[0,0],1)
        self.assertAlmostEqual(c[0,23],c[0,24])
        self.assertGreater(np.linalg.eigvalsh(c).min(),0)

    def test_fits(self):
        for b,k in [('mesh','Lag'),('strips','Run'),('adapt','Run'),('strips','Key')]:
            t=collect(3512,k,b)
            f=unit(t,'plain')
            replay(t,f,'plain')
            for m,v in f['arms'].items():
                n=32 if m.endswith('-cold') else 16
                x,y=t['x'][:n],t['y'][:n]
                actual=execute(v['raw'],x)
                np.testing.assert_array_equal(actual,forecast(v['spec'],x))
                miss=int((actual*fit(actual,y)!=y).sum())
                if m.startswith('library'):
                    self.assertEqual(miss,min(f['log'][str(n)]['library']['loss']))
                elif m!='flat':
                    self.assertEqual(miss,0)
