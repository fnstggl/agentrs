import unittest
import numpy as np
from . import fit,partial,grade,receive,service


class Boundary(unittest.TestCase):
    def test_slots(self):
        x=np.random.default_rng(47).integers(30,size=(8,24)).tolist()
        y=np.random.default_rng(12).integers(2,size=(8,24)).tolist()
        a=[2,list(range(30))]
        w=np.random.default_rng(123).normal(size=(99,2))
        for mask in (0,1,31,63):
            left=receive.fragment([6,a[1],mask])
            right=receive.fragment([7,a[1][::-1],mask])
            trial=[]
            for p in (left,right):
                v,log=receive.bind(x,y,a,w,p)
                self.assertEqual(v[1],a[1])
                self.assertEqual(v[2].bit_count(),mask.bit_count())
                z=partial.issue(v,True)
                np.testing.assert_array_equal(grade.predict(z['raw'],x),grade.predict(partial.issue(v)['raw'],x))
                trial.append(z['charge'])
            self.assertEqual(trial[0],trial[1])
        with self.assertRaises(ValueError):
            receive.bind(x,y,a,w,b'fake')

    def test_prefix(self):
        r=np.random.default_rng(8753)
        x=r.integers(30,size=(32,24)).tolist()
        y=r.integers(2,size=(32,24)).tolist()
        mem={}
        for n in service.TIMES:
            a,mem=service.counts(x[:n],y[:n],mem)
            self.assertEqual(a,fit.lag_control(x[:n],y[:n]))
        other=[row.copy() for row in y]
        other[-1]=[1-v for v in other[-1]]
        self.assertEqual(service.decide(x[:16],y[:16],b'{}','quick',None),
                         service.decide(x[:16],other[:16],b'{}','quick',None))
