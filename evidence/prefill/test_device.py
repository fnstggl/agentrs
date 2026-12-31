"""Fresh synthetic form histories and representation limitations."""
from itertools import product
from random import Random
import unittest
import numpy as np
from lab.integer_batch import run
from lab.prefill import build,results,probe,FLAT,OBSERVED
from .host import KINDS,reference,output,goals,answers,port,OPENINGS
from .visibility import design,count


class Device(unittest.TestCase):
    def test_random_prefixes(self):
        r = Random(16601000)
        for k in KINDS:
            m,_ = reference(18000,k)
            inputs = [[r.randrange(7)]+[r.randrange(175) for _ in range(12)] for _ in range(128)]
            vm = build(m)
            self.assertLessEqual(len(vm.ops),256)
            z = run(vm,inputs)
            for w,v in zip(inputs,z):
                self.assertEqual(v.tolist(),[output(m,w[:i]) for i in range(1,14)])
            q = goals(18000)
            self.assertEqual(results(vm.dump(),q).tolist(),[output(m,w) for w in q])

    def test_reveal(self):
        for k in KINDS[3:]:
            m,_ = reference(18001,k)
            pairs = list(product(range(21),repeat=2))
            for n in (1,2):
                x = [probe([(a,2)]*n,b) for a,b in pairs]
                z = results(build(m).dump(),x)
                target = [OBSERVED[b%7,0 if m[2][a]!=m[3][b] else 2*(n if k=='total' else 1)]
                          for a,b in pairs]
                np.testing.assert_array_equal(z,target)
                np.testing.assert_array_equal(z,results(build(m).dump(),[w[:1]+[7]*4+w[1:] for w in x]))
        for f in OBSERVED:
            self.assertEqual(len(set(f[[0,2,4]])),3)

    def test_port(self):
        a = port(40404,'total')
        with self.assertRaises(ValueError):
            a([5])
        for w in OPENINGS:
            a(w)
        for w in ([],[True],[0]*7,[3,175],[7,2]):
            with self.assertRaises(ValueError):
                a(w)
        for _ in range(30):
            a([0])
        with self.assertRaises(ValueError):
            a([0])
        for m in (['total',1,[0]*21,[1]*21],['flat',0,[0],[]],['last',0,[0]*21,[0]*21]):
            with self.assertRaises(ValueError):
                build(m)

    def test_name_symmetry(self):
        m,_ = reference(20000,'total')
        x = goals(20000)
        shifted = ['total',0,*[[(j+2)%7 for j in a] for a in m[2:]]]
        np.testing.assert_array_equal(results(build(m).dump(),x),results(build(shifted).dump(),x))
        self.assertEqual(count()['minimum'],36)
        self.assertLess(count()['ceiling32'],.001)

    def test_collision(self):
        a = design(reference(19000,'last')[0])
        b = results(build(FLAT).dump(),a)
        self.assertEqual(b[2],b[3])
        u,v = [answers(19000,k,a) for k in KINDS[3:]]
        self.assertEqual(u[:4],v[:4])
        self.assertNotEqual(u[2],u[3])
        self.assertNotEqual(u[4],v[4])
        self.assertNotEqual(u[6],v[6])
