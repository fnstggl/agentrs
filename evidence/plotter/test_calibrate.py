import unittest
from itertools import permutations
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
from . import host,port,pair
from .compile import emit


class Calibration(unittest.TestCase):
    def test_lowering(self):
        x=np.random.default_rng(582).integers(48,size=(100,128))
        for k in ('Keep','Flip','Recode','Paint','Toggle'):
            a,h=host.device(54392,k)
            graph=Program.load(emit(a)['raw'])
            np.testing.assert_array_equal(host.flags(a,h,x),run(graph,x)^h)
            self.assertEqual(graph.run(x[0].tolist()),host.report(a,0,x[0]))

    def test_programs(self):
        for m in (2,3):
            decoded=pair.signatures(m)
            self.assertEqual(len(decoded),2070)
            words=pair.word(m,1,2,3)
            for code,(a,b) in decoded.items():
                measured=host.report([m,[7,1,a,b]],0,words)
                self.assertEqual(int(''.join(map(str,measured)),2),code)
        for m in (2,3):
            for order in permutations([14,21,28,35,42]):
                for key in range(1,7):
                    # The first off-line step has no previously marked destinations.
                    table=[7,*order]
                    table.insert(key,1)
                    out=host.report([m,table],0,pair.SINGLE)
                    self.assertEqual(pair.basis(out,0),key)
                    self.assertEqual(out[13],3-m)
                    self.assertEqual(host.report([m,table],0,pair.line(key))[20],0)

    def test_late_basis(self):
        for m in (2,3):
            p=[i*7 for i in range(1,7)]+[i for i in range(1,49) if i%7]
            for one in (False,True):
                t=pair.buy(lambda word:host.report([m,p],1,word),one)
                n=26 if one else 31
                for j,w in enumerate(t['x']):
                    port.check(w,j)
                z,log=pair.solve(t['x'][:n],t['y'][:n])
                self.assertEqual(log['known'],48)
                self.assertEqual(z,[m,p])
                with self.assertRaises(ValueError):
                    port.check([48]*32,16)

    def test_collisions(self):
        p=list(range(1,49))
        for m in (2,3):
            z=Program.load(emit([m,p])['raw'])
            a,b=[6,0,47],[13,0,47]
            self.assertEqual(z.run(a),[0,0,1])
            self.assertEqual(z.run(b),[0,0,0])
            self.assertEqual(z.run([6,41]*2),[0,1,1,3-m])
            for k in (0,1):
                old=Program.load(emit([k,[]])['raw'])
                self.assertEqual(old.run(a),old.run(b))
