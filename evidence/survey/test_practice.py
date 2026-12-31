import unittest
import numpy as np
from .practice import batch,purchase,targets,instrument_fixture
from .host import device


class Practice(unittest.TestCase):
    def test_actual_price(self):
        x,y=purchase(51,94)
        f,s=instrument_fixture(51,94)
        for j in range(100):
            buy=device(('edge',f[j],int(s[j])))
            self.assertEqual([buy(w) for w in x[j].tolist()],y[j].tolist())
        a,b,info=batch(51,94)
        self.assertEqual(info['price']['actions'],48000)
        self.assertTrue(((a==0)|(b==0)).all())
        for j in range(100):
            mask=a[j]+b[j]!=0
            relative=(a[j]+b[j])*(2*f[j]-1)
            self.assertEqual(len(np.unique(relative[mask])),1)

    def test_prefix(self):
        x,y=purchase(53,4)
        a,b,k=targets(x,y,53,4)
        # Change the two incident late measurements at a site with no further observation.
        from .links import sites
        p=sites(x[0,2:].tolist())
        j=next(i for i,v in enumerate(p[-1,1:-1]) if v not in p[:-1])
        v=y[0,-1,j:j+2]
        v[:]=np.sign(v)*(3-np.abs(v))
        c,d,m=targets(x,y,53,4)
        np.testing.assert_array_equal(c,a)
        self.assertTrue(np.any(d!=b))
