"""Small service-state arithmetic and accounting checks."""
import json
import os
from pathlib import Path
import unittest
import numpy as np
if __package__:
    from . import service_read as s
else:
    import service_read as s


class Service(unittest.TestCase):
    def test_uniform(self):
        f=s.library(os.environ['DEADLINE_REVIEW'])
        fail=np.zeros((12,120),np.uint32)
        table=np.zeros((12,2,120))
        self.assertEqual(f(32,12,fail.ctypes.data,table.ctypes.data),0)
        np.testing.assert_allclose(table,1/120)
        # One answer then its opposite, with 36 predicate matches.
        fail[:,:36]=2
        fail[:,36:]=1
        self.assertEqual(f(2,12,fail.ctypes.data,table.ctypes.data),0)
        np.testing.assert_array_equal(table[:,0],0)
        np.testing.assert_allclose(table[:,1].sum(1),(2/3)*.3*.7)

    def test_quantizer_ties(self):
        for q in (((9,7),(9,7)),((25,7),(9,7)),((0,7),(25,28))):
            self.assertAlmostEqual(s.binary_product(*q),s.a.r.joint(*q))

    def test_memory(self):
        folder=Path('resolver')
        data=[s.m.archive(folder,k,'challenge')[0]
              for k in ('tapes','distill','learned','service','grade-service')]
        x,d,l,t,g=data
        state=s.canonical_work(s.library(os.environ['DEADLINE_REVIEW']),
                 json.loads((folder/'learning.json').read_bytes()),x,l,d)
        setup=json.loads((folder/'service_setup.json').read_bytes())
        self.assertEqual(s.case(t,g,state,setup)['four-counts']['failed'],0)
        call=t['requests']['four-counts']['calls']['8']
        call['memory']+=1
        self.assertRaisesRegex(ValueError,'retained bytes',s.case,t,g,state,setup)
        call['memory']-=1
        call['work']['integrations']+=1
        self.assertRaisesRegex(ValueError,'retained bytes',s.case,t,g,state,setup)


if __name__=='__main__':
    unittest.main()
