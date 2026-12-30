import json
import unittest
import numpy as np
from residual_lab.factor import *
from residual_lab.infer import identify, Generator, Exhausted
from residual_lab.certificate import signature
from residual_lab.practice import read
from residual_lab.source import TRAIN,draw,device

class Factor(unittest.TestCase):
    def test_dense(self):
        mem=Memory()
        for kind in TRAIN:
            effect,_=experiment(device(kind,draw(42),1),np.random.default_rng(17))
            self.assertTrue(mem.learn(effect))
        self.assertGreater(len(list(mem.generate())),len(list(mem.generate(False))))
    def test_sparse_replay(self):
        for h in range(20,28):
            rng=np.random.default_rng(h+70771)
            archive=read(str(h))
            mem=Memory()
            self.assertEqual(len(archive),48)
            for r in archive:
                iterator=iter(r['data'])
                def oracle(w):
                    x,y=next(iterator)
                    self.assertEqual(tuple(x),w)
                    return y
                cache={}
                try:found=mem.learn(identify(oracle,rng,cache))
                except Exhausted:found=[]
                self.assertEqual(len(cache),67)
                self.assertEqual(json.loads(json.dumps(found)),r['learned'])
                self.assertIsNone(next(iterator,None))
    def test_not_an_opcode_index(self):
        # Construct an update outside the enumerated 3 transition functions.
        # Its selector is the old state, not an observed input.
        def observe(w):
            s=0
            for x in w[:-1]:
                u=x&1
                v=(x>>1)&1
                g=(x>>3)&1
                s=g if s else u^v
            return s^((w[-1]>>5)&1)
        m=Memory()
        model,_=experiment(observe,np.random.default_rng(122))
        opts=m.learn(model)
        self.assertTrue(opts)
        for c,b in opts:
            self.assertNotIn(c[1],(202,6,14))
            raw=compile_vm(c,b)
            self.assertEqual(signature(raw),symbol(c,b))
            self.assertEqual(signature(raw),signature(compile_vm(c,b,sham=True)))
            self.assertNotEqual(signature(raw),signature(compile_vm(c,b,cut=True)))
            for w in np.random.default_rng(73).integers(0,64,(30,12)).tolist():
                self.assertEqual(Program.load(raw).run(w)[-1],observe(w))
    def test_no_memory(self):
        with self.assertRaises(Exhausted):identify(lambda w:w[-1]&1,np.random.default_rng(1),{})
    def test_reject_nonfactorable(self):
        # A transition whose every two-input partition needs at least 3 values.
        table=np.array([[int((i&7).bit_count()>=2) for i in range(64)]]*2)
        obs=np.array([[s^(i>>3&1) for i in range(64)] for s in range(2)])
        self.assertFalse(decompose(table,obs))
