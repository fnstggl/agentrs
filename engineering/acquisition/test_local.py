import unittest
import numpy as np
from local import infer, worlds, RATE
from binding import Agent

class LocalTests(unittest.TestCase):
    def test_likelihood_and_limits(self):
        r=np.random.default_rng(73)
        x=r.integers(5,size=(42,8))
        y=r.integers(4,size=42)
        part=r.permutation(np.arange(25)%8)
        z=Agent(x)
        a=Agent(x)
        a.cells=part[a.cells]
        prev=np.zeros(len(RATE))
        for i in range(32):
            ll,p=infer(x[:i],y[:i],part,x[i:i+2])
            np.testing.assert_allclose(prev,ll,atol=1e-11)
            np.testing.assert_allclose(p.sum(-1),1.)
            np.testing.assert_allclose(a.forecast([i,i+1]),p[0],atol=1e-10)
            np.testing.assert_allclose(z.forecast([i,i+1]),p[-1],atol=1e-10)
            a.see(i,int(y[i]))
            z.see(i,int(y[i]))
            prev=ll+np.log(p[:,0,y[i]])
    def test_paired_hosts(self):
        _,sets=worlds(658,8)
        for prefix,target in sets.values():
            self.assertFalse(set(prefix[2]) & set(target[2]))
            for a,b in zip((prefix,target),sets['intact']):
                for j in (0,2): np.testing.assert_array_equal(a[j],b[j])
