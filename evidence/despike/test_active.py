import unittest
import numpy as np
from . import buy,host,port


class TestActive(unittest.TestCase):
    def test_react(self):
        f=host.meter(host.device(86272,'Wide'),host.noise(86272))
        def swap(w,j):
            return [(u+3)%8 for u in f(w,j)]if 12<=j<14 else f(w,j)
        a,b,c=[buy.collect(0,'active',v)for v in (f,swap,f)]
        self.assertEqual(a['events'][:14],b['events'][:14])
        self.assertNotEqual(a['x'][14:],b['x'][14:])
        self.assertEqual(a,c)
        p=np.asarray([v['forecast']for v in a['events']])
        self.assertTrue((p>0).all() and np.allclose(p.sum(2),1.))
