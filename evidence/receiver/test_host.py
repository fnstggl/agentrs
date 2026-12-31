from random import Random
import unittest
import numpy as np
from lab.integer_batch import run
from lab.patch_flow import build,fit,validate,results
from lab.receiver_probe import openings,direct,fork
from .host import KINDS,reference,trace,port,pack,accepts


class TestReceiver(unittest.TestCase):
    def test_port(self):
        ask = port(8101,'latch')
        with self.assertRaises(ValueError):
            ask(direct(2,1))
        for word in openings():
            ask(word)
        for bad in ([],[0],[pack(1,0,2,0),pack(1,0,2,1)],direct(1,2)*3):
            with self.assertRaises(ValueError):
                ask(bad)
        for _ in range(30):
            ask(direct(3,4))
        with self.assertRaises(ValueError):
            ask(direct(3,4))

    def test_random_words(self):
        rng = Random(18396350)
        words = []
        for _ in range(500):
            items = [pack(i,rng.randrange(i),rng.randrange(32),rng.randrange(2)) for i in range(1,7)]
            words.append(rng.choices(items,k=10))
        for mode in KINDS:
            m,s = reference(8102,mode)
            y = [trace(m,w) for w in words]
            vm = build(m)
            np.testing.assert_equal(run(vm,words),y)
            rev,cost = fit(vm.dump(),words,[a[-1]^s for a in y])
            self.assertEqual((rev,cost[rev]),(s,0))

    def test_formula(self):
        rng = Random(18396351)
        for mode in KINDS[-2:]:
            for g in range(30):
                m,_ = reference(8103+g,mode)
                _,a,d = m
                for _ in range(100):
                    p,q,s = [rng.randrange(32) for _ in range(3)]
                    result = (not accepts(a,q,s)) if accepts(a,p,q) else (
                              accepts(d,p,q) and accepts(a,s,q) and
                              (mode=='latch' or accepts(d,s,q)))
                    self.assertEqual(trace(m,fork(p,q,s))[-1],int(result))

    def test_invalid(self):
        m,_ = reference(8105,'latch')
        with self.assertRaises(ValueError):
            validate(['latch',[m[1][0]]*3,m[2]])
        for words in ([[1]],[[448,449]],[[512]],[[4000]]):
            with self.assertRaises(ValueError):
                results(build(m).dump(),words)

    def test_late_alias(self):
        a = [[0,1,1,1],[2,1,3,1],[4,1,6,1]]
        d = [[0,1,1,1],[2,1,3,0],[4,1,6,1]]
        w = fork(20,0,16)+[pack(4,3,0,0),direct(20,0)[1]]
        self.assertEqual([trace([mode,a,d],w)[-1] for mode in KINDS[-2:]],[1,0])
        for n in (2,4):
            self.assertEqual(*[trace([mode,a,d],w[:n]) for mode in KINDS[-2:]])
