import unittest
import numpy as np
from . import search,host


class Search(unittest.TestCase):
    def test_native(self):
        r=np.random.default_rng(1566)
        x=r.integers(30,size=(32,24)).tolist()
        for _ in range(8):
            for m in (2,3):
                spec=[m,r.permutation(30).tolist()]
                np.testing.assert_array_equal(search.simulate(spec,x),host.goal_bits(spec,0,x))

    def test_terminal(self):
        r=np.random.default_rng(5141)
        x=r.integers(30,size=(16,24))
        y=r.integers(2,size=x.shape)
        for mode in (-1,0,1,2):
            ans=search.solve(x,y,4526,mode,5,512)
            for p in ans.tolist():
                z=host.goal_bits([p[0],p[1:31]],0,x)
                e=int(np.count_nonzero(y!=z))
                self.assertEqual(min(e,x.size-e),p[31])
            np.testing.assert_array_equal(ans,search.solve(x,y,4526,mode,5,512))
        with self.assertRaises(ValueError):
            search.solve(x,y,0,1,5,1,np.zeros((2,5,30)))
