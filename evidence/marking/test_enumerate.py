import unittest
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
from .logic import lower,expression,release,restore
from .scan import scan,decode
from .host import marks,install,schedule
from .records import FIRST
from .cover import design
from .solve import committee


class Enumeration(unittest.TestCase):
    def test_exact_bytecode(self):
        for k in ('Sequence','Concurrent'):
            ids,flip=install(FIRST+3,k)
            tree=expression([int(k=='Concurrent')]+ids)
            vm=lower(tree)
            self.assertEqual(len(vm.initial),2)
            x=schedule(FIRST,'uniform')
            target=[marks(k,ids,0,w) for w in x]
            np.testing.assert_array_equal(run(vm,x),target)
            self.assertEqual(vm.dump(),restore(release(tree)).dump())
            for w,v in zip(x,target):
                s=vm.initial
                for t,r in zip(w,v):
                    s,b=vm.step(s,t)
                    self.assertEqual(r,b)

    def test_prefix(self):
        x=schedule(FIRST,'uniform')
        for k in ('Sequence','Concurrent'):
            ids,flip=install(FIRST,k)
            y=[marks(k,ids,flip,w) for w in x]
            a,r=scan(x,y)
            self.assertIn((int(k=='Concurrent'),*ids),map(decode,a))
            self.assertEqual(r['minimum'],int(min(a)))
            for value in a[:16]:
                m,*params=decode(value)
                self.assertEqual(y,[marks(('Sequence','Concurrent')[m],params,flip,w) for w in x])
            small,w=scan(x[:16],y[:16])
            self.assertTrue(set(a)<=set(small))
            self.assertEqual(committee(a,False)[0],sorted(committee(a,False)[0]))

    def test_four_flags(self):
        from itertools import permutations
        rows=design(FIRST)[2:13]
        for a,b,c,d in permutations(range(12),4):
            self.assertTrue(any((x>>a)&1 and not(x>>b)&1 and (x>>c)&1 and not(x>>d)&1
                            for w in rows for x in w[::4]))

    def test_bad_decode(self):
        z=release(3)
        z['compact']['nodes'][-1][-1]=2
        with self.assertRaises(ValueError):
            restore(z)
