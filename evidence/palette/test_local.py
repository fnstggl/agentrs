import unittest
import numpy as np
from . import local,balance,host,buy
from .fit import LOOKUP,library


class Local(unittest.TestCase):
    def test_basis(self):
        t=local.TABLE.astype(float)*2-1
        self.assertEqual(len(np.unique(t,axis=0)),1344)
        np.testing.assert_allclose(t@t.T,64*balance.BASIS@balance.BASIS.T)
        p=[w[1] for w in buy.THIRD]
        self.assertEqual([int((local.TABLE[:,p[:i]]==local.TABLE[:,0:1]).all(1).sum())
                          for i in range(2,7)],[552,168,24,8,0])

    def test_truth(self):
        for k in ('Reference','Capture'):
            p,h=host.device(17,k)
            ids=LOOKUP[tuple(np.array(p[1]).T)]
            for name in ('editing','cover','split'):
                z=buy.acquire(p,h,name,17)
                inp=local.unpack(z['x'],z['y'])
                sets=local.supports(inp)
                self.assertIn(p[0],sets)
                q,_=balance.filter_roles(sets[p[0]])
                self.assertTrue(all(j in v for j,v in zip(ids,q)))
                weights,r=balance.entropy_fit(q)
                np.testing.assert_allclose([v.sum() for v in weights],1.)
                if name!='editing':
                    self.assertEqual(len(sets),1)

    def test_infeasible(self):
        q=[np.flatnonzero(local.RULE[:,0]==0)]*4+[local.CODES]*20
        self.assertIsNone(balance.filter_roles(q)[0])
