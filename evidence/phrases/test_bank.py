import unittest
import numpy as np
from .acquire import collect
from .constraints import aligned,verify
from .bank import STAGES,solve,COMPAT,SETS,partitions
from .solve import emit,privileged,library
from lab.phrase_cost import execute


class Candidates(unittest.TestCase):
    def test_predicates(self):
        for b in ('uniform','isolate','tour'):
            for name in ('Optimal','Suffix'):
                t = collect(6179,name,b)
                x,y = t['x'][:16],t['y'][:16]
                a,d = aligned(x,y)
                for m in STAGES[:3]:
                    chosen,first,log = solve(x,y,m)
                    for q,i in ((chosen,'pick'),(first,'first')):
                        k = log[i]
                        self.assertEqual(verify(a,d,q['kind'],q['matrix'])[0],log['errors'])
                        self.assertEqual(log['bank'][k][1],log['errors'])
                        z = execute(emit(q)['raw'],x)
                        self.assertEqual(np.count_nonzero(z!=d),log['errors'])

    def test_partition(self):
        self.assertEqual(len(np.unique(COMPAT,axis=0)),35)
        for i,x in enumerate(SETS):
            for u in x[:4]:
                for v in range(8):
                    self.assertEqual(COMPAT[i].reshape(8,8)[u,v],.5*(v in x[:4]))

    def test_control(self):
        for k in ('Line','Flip','Key','Optimal','Suffix'):
            t=collect(9122,k,'uniform')
            a,b = aligned(t['x'],t['y'])
            ref = privileged(t['g'],k)
            np.testing.assert_array_equal(execute(emit(ref)['raw'],t['x']),b)
            spec,w = library(t['x'],t['y'])
            z = execute(emit(spec)['raw'],t['x'])
            self.assertEqual(np.count_nonzero(z!=b),min(w['paid']))
