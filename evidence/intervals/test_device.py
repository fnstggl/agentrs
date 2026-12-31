import unittest
from itertools import product
import numpy as np
from lab.intervals import build,trace,validate
from lab.rollup import predict,inputs
from .host import KINDS,goals,labels,reference,opening,port


class Device(unittest.TestCase):
    def test_complete(self):
        for g in (66542,66543,66544,66545):
            x = goals(g)[:10]
            cases = {}
            for k in KINDS:
                t,s = reference(g,k)
                y = labels(g,k,x)
                vm = build(t)
                np.testing.assert_array_equal(s*trace(t,x),y)
                np.testing.assert_array_equal(s*predict(vm.dump(),x),y)
                self.assertEqual(vm.run(inputs(x)[0].tolist())[1::2],(s*np.array(y[0])).tolist())
                cases[k] = labels(g,k,[opening(0),opening(1)])
            self.assertEqual(cases['cascade'],cases['feedback'])

    def test_routes(self):
        x = goals(771204)[:15]
        for a,b in product(range(-1,2),range(-1,3)):
            t = [0,['sub',0,1],2,['min',4,['max',1,2]],a,b]
            np.testing.assert_array_equal(predict(build(t).dump(),x),trace(t,x))

    def test_extreme(self):
        x = [[[3]*6]*13,[[-3]*6]*13]
        t = [0,['add',0,['add',0,0]],['add',3,['add',2,5]],1,-1,2]
        z = trace(t,x)
        self.assertEqual(z[1,-1],-117+3)
        np.testing.assert_array_equal(predict(build(t).dump(),x),z)

    def test_now_or_old(self):
        data = [[[0,2,2,1,0,0],[0,2,3,1,0,0]]]
        a = trace([0,1,2,3,-1,2],data)
        b = trace([0,1,2,3,-1,0],data)
        self.assertEqual(a.tolist(),[[1,2]])
        self.assertEqual(b.tolist(),[[1,3]])

    def test_cost(self):
        p = port(414205,'feedback')
        with self.assertRaises(ValueError):
            p(opening(1))
        for n in range(32):
            lot = opening(int(n==1))
            if n==4:
                bad = opening(1)
                bad[7][5] = False
                with self.assertRaises(ValueError):
                    p(bad)
            self.assertEqual(p(lot),labels(414205,'feedback',[lot])[0])
        with self.assertRaises(ValueError):
            p(opening(0))

    def test_reject(self):
        for t in (False,-1,6,[1]*4,[0,1,2,3,2,0],[4,0,0,0,0,True],
                  [0,1,['add',2,['max',1,['min',0,4]]],1,-1,0]):
            with self.assertRaises(ValueError):
                validate(t)
