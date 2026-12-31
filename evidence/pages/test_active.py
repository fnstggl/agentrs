import unittest
from . import buy,host


class TestActive(unittest.TestCase):
    def test_react(self):
        d=host.device(725,'Neighbor')
        f=host.meter(d,host.noise(725))
        def swap(w,j):
            return [1-a for a in f(w,j)]if 8<=j<12 else f(w,j)
        a,b,c=[buy.collect(0,'active',v)for v in (f,swap,f)]
        self.assertEqual(a['events'][:9],b['events'][:9])
        self.assertEqual(a['x'][:12],b['x'][:12])
        self.assertNotEqual(a['x'][12:],b['x'][12:])
        self.assertEqual(a,c)
