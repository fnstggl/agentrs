from itertools import combinations
import unittest
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
from . import port,host
from .compile import emit


class Model(unittest.TestCase):
    def test_host(self):
        x=np.random.default_rng(19481).integers(10,size=(96,64))
        for g in range(966532,966535):
            for k in ('Keep','Flip','Recode','Skip','Edit'):
                spec,h=host.device(g,k)
                vm=Program.load(emit(spec)['raw'])
                np.testing.assert_array_equal(run(vm,x)*h,host.gold(spec,h,x))
                self.assertEqual(vm.run(x[1].tolist()),host.report(spec,1,x[1]))

    def test_mechanism(self):
        p=[port.PAIRS.index((2,3))]*8
        w=[2]*8+[4]*4
        for j in range(2):
            a=Program.load(emit([[j]*8,p])['raw'])
            self.assertEqual(a.run(w)[7:9],[8,8-j])
            self.assertEqual(a.run([4])[-1],0)
            self.assertEqual(a.run([2,4])[-1],1)
        for key in range(10):
            a=Program.load(emit([key,[]])['raw'])
            self.assertEqual(a.run(w)[8],a.run([4])[-1])

    def test_openings(self):
        for g in range(966600,966640):
            a,b=(host.device(g,k) for k in ('Skip','Edit'))
            np.testing.assert_array_equal(host.gold(*a,port.OPEN),host.gold(*b,port.OPEN))
            high=[port.PAIRS[i][0] for i in a[0][1]]
            wrong=min(set(range(10))-set(port.PAIRS[a[0][1][-1]]))
            w=high+[wrong]*4
            port.word(w,2)
            self.assertEqual([abs(host.report(*s,w)[8]) for s in (a,b)],[8,7])
            self.assertTrue(np.isin(host.noise(g),[-1,0,1]).all())

    def test_stage_bounds(self):
        for s in ([[0]*9,[0]*8],[[1]*7+[2],[0]*8],[True,[]],[[0]*8,[45]*8]):
            with self.assertRaises(ValueError):
                emit(s)
        for x in ([[1]*12],[[0]*11],[[0]*12,[10]*12]):
            with self.assertRaises(ValueError):
                port.history(x,[[0]*12 for _ in x])
        for z in range(256):
            s=[[(z>>i)&1 for i in range(8)],list(range(8))]
            y=Program.load(emit(s)['raw']).run(list(range(10))*2)
            self.assertTrue(all(0<=j<=8 for j in y))

    def test_brute(self):
        # Enumerate every ordered partial matching. For Edit a matched
        # mismatch substitutes at no gain, avoiding one insertion cost.
        w=[2,1,4,0,1]
        p=[2,7,1]
        for j in (0,1):
            exact=[]
            for n in range(1,len(w)+1):
                values=[0]
                for m in range(1,min(n,len(p))+1):
                    for a in combinations(range(n),m):
                        for b in combinations(p,m):
                            gain=sum(w[i] in port.PAIRS[k] for i,k in zip(a,b))
                            values.append(gain-j*(n-a[0]-m))
                exact.append(max(values))
            self.assertEqual(host.report([[j]*3,p],1,w),exact)
