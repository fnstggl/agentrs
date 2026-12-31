import unittest
import numpy as np
from itertools import product
from lab.capture import build,trace,validate
from lab.rollup import inputs,predict
from .host import KINDS,OPS,labels,witness,port,opening,goals


class Device(unittest.TestCase):
    def test_host(self):
        for g in (98204,98215,98216,98217,98219,98220):
            x = np.array(goals(g)[:12])
            self.assertEqual(labels(g,'guard',[opening(i) for i in (0,1)]),
                             labels(g,'copy',[opening(i) for i in (0,1)]))
            for k in KINDS:
                tree,s = witness(g,k)
                y = labels(g,k,x.tolist())
                np.testing.assert_array_equal(s*trace(tree,x),y)
                vm = build(tree)
                np.testing.assert_array_equal(s*predict(vm.dump(),x),y)
                self.assertEqual(len(vm.initial),2 if type(tree) is int else 4)
                self.assertEqual(vm.run(inputs(x[:1])[0].tolist())[1::2],(s*np.array(y[0])).tolist())

    def test_routes(self):
        a = [[[2,1,0,0,0,0],[0,0,-2,-1,2,0],[0,0,0,0,0,0]]]
        tree = [[0,1,0,0],[1,0,1,1]]
        out,states,take = trace(tree,a,True)
        self.assertEqual(states[0].tolist(),[[0,0],[2,1],[2,1],[2,1]])
        self.assertEqual(take[0].tolist(),[[True,True],[False,False],[False,False]])
        tree = [[0,-1,0,1],[1,-1,1,0]]
        out,states,take = trace(tree,a,True)
        self.assertEqual(states[0].tolist(),[[0,0],[2,1],[1,2],[2,1]])
        self.assertEqual(out.tolist(),[[2,2,2]])

    def test_arithmetic(self):
        x = np.array(goals(98222)[:8]+[[[v]*6]*13 for v in (-3,3)])
        for a,b in product(OPS,repeat=2):
            t = [[[a,[b,0,0],0],0,[b,1,2],1],[[b,1,2],1,[a,2,[a,3,4]],0]]
            np.testing.assert_array_equal(predict(build(t).dump(),x),trace(t,x))

    def test_bill(self):
        ask = port(98223,'copy')
        with self.assertRaises(ValueError):
            ask(opening(1))
        for j in range(32):
            lot = opening(int(j==1))
            if j==2:
                bad = opening(0)
                bad[0][0] = True
                with self.assertRaises(ValueError):
                    ask(bad)
            self.assertEqual(ask(lot),labels(98223,'copy',[lot])[0])
        with self.assertRaises(ValueError):
            ask(opening(0))

    def test_invalid(self):
        for t in (True,-1,6,[],[[],[]],[[0,2,1,0]]*2,[[1,0,0,-2]]*2,
                  [[['sub',0,['add',0,['add',0,0]]],1,1,1]]*2,
                  [[['row',0,1],0,1,0]]*2,[[0,1,True,0]]*2):
            with self.assertRaises(ValueError):
                validate(t)
