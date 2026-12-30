from collections import Counter
from random import Random
import unittest
import numpy as np
from . import inverse,host
from .compile import build,flatten
from .experiment import draw,run_bit,path,pilot_inputs,fresh


def trials():
    r=Random(1603)
    for k,(n,m) in inverse.SLOTS.items():
        for _ in range(10):
            yield (k,*r.sample(range(8),n),*r.sample(range(1,8),m))


class TestInverse(unittest.TestCase):
    def test_implementations(self):
        for l in (1,12,24):
            rows=draw(4000,'fixture',3,l)
            for rule in list(trials())+[('keep',),('wire',7)]:
                r=inverse.simulate(np.array(rows,dtype=np.int16),rule[0],
                  np.array([rule[1:]]),Counter())[0]
                machine=build(rule)
                for seq,out in zip(rows,r):
                    self.assertEqual(host.answer(rule,seq),out.tolist())
                    self.assertEqual(machine.run(flatten(seq))[15::16],out.tolist())

    def test_permutation(self):
        rows=draw(4000,'commission',8)
        for rule in trials():
            k=rule[0]
            n=inverse.SLOTS[k][0]
            other=(k,*range(n),*rule[1+n:])
            self.assertEqual([host.answer(other,s) for s in rows],[host.answer(rule,s) for s in rows])

    def test_online(self):
        inputs=pilot_inputs(4000)
        for rule in list(trials())[::10]+[('invert',),('wire',7)]:
            def ask(word):
                return host.answer(rule,word)
            info,paid=path(inputs,'feedback',ask)
            cold,alternatives=fresh(paid,inputs['design'])
            self.assertEqual(info['selection']['32']['space'],cold['space'])
            self.assertIn(('keep',) if rule[0]=='invert' else rule,alternatives)
            self.assertEqual(info['counts'],sorted(info['counts'],reverse=True))
            self.assertEqual(info['selection']['16']['work']['represented'],5997608)
            replay,bought=path(inputs,'feedback',ask)
            self.assertEqual(info['events'],replay['events'])
            self.assertEqual(bought,paid)


if __name__=='__main__':
    unittest.main()
