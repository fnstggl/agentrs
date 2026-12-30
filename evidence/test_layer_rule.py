import unittest
import numpy as np
from lab.layer_rule import *
from lab.layer_trial import run,estimator
from lab.layer_check import vm,truth
from lab.worlds.layers import job,setup


class Flags(unittest.TestCase):
    def test_exhaustion(self):
        rng=np.random.default_rng(54)
        for j in range(8):
            c=Conflicts()
            for x in rng.integers(4096,size=18).tolist():
                c.add(x,(x >> 3 & x ^ x >> 2)&1)
                self.assertEqual(cold(c.rows),c.supports)
            tree,_=shortest(c.rows)
            for t in (tree,build(c.choose(),c.rows)):
                p=compile_rule(t,fit(t,c.rows))
                output=vm(p.dump())
                self.assertTrue(all(output[x]==y==p.run(words(x))[-1] for x,y in c.rows))

    def test_twin(self):
        model,script,_=estimator(151)
        def test(kind):
            return run(151,1,kind,model,script,'live')
        a,b=test('config'),test('command')
        self.assertEqual(a['trace'][0],b['trace'][0])
        self.assertNotEqual(a['calls'],b['calls'])
        self.assertNotEqual(a['trace'],run(151,1,'config',model,script,'cut')['trace'])
        self.assertEqual(test('config')['trace'],a['trace'])

    def test_host(self):
        for k in ('config','command','both'):
            labels,mask=truth(152,1,k)
            actual=job(152,1,k)
            self.assertEqual(mask.bit_count(),5 if k=='both' else 3)
            self.assertTrue(all(actual(x)==labels[x] for x in range(4096)))


if __name__=='__main__':
    unittest.main()
