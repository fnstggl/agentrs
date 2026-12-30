"""Fixtures for the projection, reset and equivalence diagnostics."""
import unittest
if __package__:
    from . import isolate_check as c
else:
    import isolate_check as c
import numpy as np


class TestAudit(unittest.TestCase):
    def test_reset_fixed(self):
        a=np.zeros(192,dtype=int)
        a[:2]=1
        mu=np.ones(192)
        lag=np.zeros((192,192))
        lag[0,0]=1
        lag[4,4]=1
        z=c.projection(a,mu,lag)
        x=c.d.matrix(z)
        self.assertEqual((x[0,0],x[1,0],x[4,4],x[192,4]),(120,120,240,240))
        self.assertTrue(np.all(x[:,192]==0))

    def test_permuted_and_merged(self):
        a=np.arange(192)%3
        mu=np.ones(192)
        lag=np.zeros((192,192))
        lag[a==1]=.8
        lag[a==2]=.5
        z=c.projection(a,mu,lag)
        ix,t=c.d.read_register(z)
        s=c.d.compact(np.array(c.d.PERM)[ix],t[c.d.PERM])
        self.assertFalse(any(c.compare(z,s).values()))
        lag[a==2]=.8
        y=c.projection(a,mu,lag)
        self.assertEqual(c.compare(z,y)["partition"],1)
        self.assertEqual(len(set(y["address"])),2)


if __name__=="__main__":
    unittest.main()
