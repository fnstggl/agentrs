import unittest
import numpy as np
from lab.relative import build,LIMITS,FIXED
from lab.traverse import execute
from lab.waypoint import representatives
from .host import goals
from .links import DIST
from .grammar import operands
from .relate import compress,expand
from .calibrate import solve


class Relation(unittest.TestCase):
    def test_all(self):
        r=np.random.default_rng(9951)
        x=goals(7812)
        for i,code in enumerate(representatives()):
            values=r.integers(-31,32,576)
            values[::3]=0
            values[2::7]=-31
            values[6::7]=31
            a,b=operands(x,code)
            u,v=values[a],values[b]
            penalty=np.asarray(FIXED)[np.searchsorted(LIMITS,DIST[a,b])]
            expected=np.where((np.abs(u)==31)|(np.abs(v)==31),(u>0)!=(v>0),u*v< -penalty)
            vm=build(list(code),values.tolist(),FIXED)
            self.assertEqual(vm.dump(),expand(compress(vm.dump())))
            np.testing.assert_array_equal(execute(vm.dump(),x),1+expected)
            raw=build(list(code),(-values).tolist(),FIXED,True).dump()
            np.testing.assert_array_equal(execute(raw,x),1+expected)

    def test_optimal(self):
        r=np.random.default_rng(421)
        d=r.integers(0,100,(7,2,901))
        s=solve(d)
        for j,row in enumerate(d):
            candidate=min((row[0,i+1:].sum()+row[1,:i+1].sum(),i) for i in range(901))
            self.assertEqual(candidate,(s['errors'][j],s['tau'][j]))
