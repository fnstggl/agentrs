import unittest
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
from . import host,port
from .compile import emit


class Editor(unittest.TestCase):
    def test_compilation(self):
        x=np.random.default_rng(493).integers(64,size=(180,120))
        for k in ('Keep','Flip','Recode','Anchor','Consensus'):
            s,h=host.device(901210,k)
            vm=Program.load(emit(s)['raw'])
            np.testing.assert_array_equal(host.flags(s,h,x),run(vm,x)^h)
            self.assertEqual(vm.run(x[0].tolist()),host.report(s,0,x[0]))

    def test_state(self):
        a,b=[0,3,15],[12,3,15]
        for m in range(4):
            spec=[m,list(range(64)) if m>=2 else []]
            vm=Program.load(emit(spec)['raw'])
            self.assertEqual(vm.run(a)==vm.run(b),m<2)
            if m>=2:
                self.assertEqual(vm.run([0,3,3,15]),[0,1,1,m-2])
                self.assertEqual(vm.run(a),[0,1,0])
                self.assertEqual(vm.run(b),[0,0,1])

    def test_reference(self):
        # On returning to A after A,B the representative is A again
        # in either rule. This allows direct neighborhood readings.
        p=list(range(64))
        for m in (2,3):
            for a in range(64):
                for i in range(0,64,16):
                    word=[v for b in range(i,i+16) for v in (a,b)]
                    y=host.report([m,p],0,word)
                    self.assertEqual(y[1::2],[int((b^a).bit_count()<=2) for b in range(i,i+16)])

    def test_inputs(self):
        for x,j in [([0]*31,0),([1]*32,0),([0]*31+[64],3)]:
            with self.assertRaises(ValueError):
                port.word(x,j)
        with self.assertRaises(ValueError):
            emit([3,[0]*64])
