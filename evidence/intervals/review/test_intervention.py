"""Synthetic tests of legal delayed interventions and arithmetic separation."""
from itertools import product
import json
import unittest
import numpy as np
if __package__:
    from . import intervention as i
    from .arithmetic import make_grid
else:
    import intervention as i
    from arithmetic import make_grid


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.forms,cls.bind,cls.values=i.classes()
        cls.schedule=json.loads(i.Path(i.__file__).with_name('probes.json').read_bytes())

    def test_separation(self):
        result=i.certificate(self.schedule,self.forms,self.bind,self.values)
        self.assertEqual(result['differences'],793977)
        self.assertEqual(result['control']['exact'],0)
        self.assertEqual(result['control']['aliases_by_law'],960)
        self.assertEqual(result['raw_readouts'],12)

    def test_extra(self):
        log=i.extra_raw_probe()
        self.assertNotIn(log,self.schedule)
        self.assertEqual(len({(s*log[0][j],s*log[2][j]) for j,s in product(range(6),(-1,1))}),12)
        values=i.matrix(self.forms,np.array(log,dtype=np.int8))
        self.assertFalse(values[1].any())
        for a,b in product(set(values[0].tolist()),repeat=2):
            if abs(a-b)==3:
                self.assertNotEqual(a,b if a>=0 else 0)
                self.assertNotEqual(a if b>=0 else 0,b if a>=0 else 0)

    def test_masked(self):
        rec=i.examples()
        for law in rec['records'].values():
            for n in (0,5,11,45):
                replies=[i.simulate(law['spec'],w[:2]+[i.Z]*n+w[-1:])['y'] for w in rec['masked_words']]
                self.assertEqual(replies[0][:-1],replies[1][:-1])
                self.assertEqual([r[-1] for r in replies],[1,3])

    def test_equivalence(self):
        g=['sub',['max',0,1],2]
        p=['max',['max',0,1],2]
        h=['max',['min',0,1],2]
        q=['add',3,['min',4,5]]
        rows=make_grid()
        z=i.matrix(self.forms,rows)
        a,b,c=rows[:,:3].T
        u=np.maximum(a,b)
        t=np.maximum(u,c)
        alt=np.maximum(np.minimum(a,b),c)
        self.assertTrue(np.any(t!=alt))
        self.assertTrue(np.all(t[u<=c]==alt[u<=c]))
        self.assertTrue(np.all(alt[u>c]<=t[u>c]))
        self.assertEqual(z.shape,(4897,1020))
        for w in self.schedule:
            self.assertEqual(i.simulate([g,p,p,q,-1,2],w),i.simulate([g,p,h,q,-1,2],w))

    def test_residue(self):
        for a,b in product(range(-4,5),repeat=2):
            for ka,kb in product((False,True),repeat=2):
                r=ka*a-kb*b
                possible={(u*a,v*b) for u,v in product((0,1),repeat=2) if u*a-v*b==r}
                uncertain=bool(a and ((a==b and ka==kb) or (a==-b and ka!=kb)))
                self.assertEqual(len(possible)>1,uncertain)

    def test_reproduce(self):
        i.validate(self.schedule)
        self.assertEqual(i.buyer.design(),self.schedule)


if __name__=='__main__':
    unittest.main()
