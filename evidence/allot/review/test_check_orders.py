"""Finite checks for the prefix representation and negative replay tests."""
from copy import deepcopy
from fractions import Fraction
from itertools import combinations,product
from pathlib import Path
import unittest
if __package__:
    from . import check_orders as v
else:
    import check_orders as v


def maximum(a,b,prefix):
    for length in range(min(len(a),len(b)),0,-1):
        selected=[a[:length]] if prefix else combinations(a,length)
        for requests in selected:
            for slots in combinations(b,length):
                if all(u<=w for u,w in zip(requests,slots)):
                    return length
    return 0


class TestOrders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder=Path('allot')
        cls.row=v.archive(folder,'tapes','blocks')[4]
        cls.saved=v.archive(folder,'grade-oracle','blocks')[4]

    def test_prefix(self):
        seq=[list(r) for n in range(4) for r in product(range(4),repeat=n)]
        words=[list(v) for v in product(seq,repeat=2)]
        t=[1,2]+[0]*6
        for k in ('Flexible','Queue'):
            exact=[maximum(a,b,k=='Queue') for a,b in words]
            self.assertEqual(v.count(k,[t,t],words),exact)
            self.assertEqual(v.direct(k,[t,t],words),exact)

    def test_constant(self):
        self.assertEqual(v.refit([0,0,0],[-8,-7,-9]),(-8,Fraction(-5,2)))
        self.assertEqual(v.refit([0,0,0],[8,7,9]),(8,Fraction(5,2)))

    def test_limits(self):
        for w in [[[-1],[]],[[],[256]],[[False],[]],[[0]*7,[0]],[[],[3]*7]]:
            with self.assertRaisesRegex(ValueError,'limits'):
                v.tariff([w])

    def test_measurement(self):
        t=deepcopy(self.row)
        d=t['data']
        d['y'][8]+=1
        t['sha']=v.sha([d['x'],d['y']])
        with self.assertRaisesRegex(ValueError,'observations'):
            v.evidence(t,'blocks')

    def test_price(self):
        t=deepcopy(self.row)
        t['purchases']['16']['actions']-=1
        with self.assertRaisesRegex(ValueError,'prices'):
            v.evidence(t,'blocks')
        self.assertTrue(v.allowed(dict(cpu=15.,wall=29.,kib=4194304),15))
        self.assertFalse(v.allowed(dict(cpu=15.,wall=29.,kib=4194305),15))
        self.assertFalse(v.allowed(dict(cpu=15.001,wall=29.,kib=4194304),15))

    def test_collision(self):
        s=v.site(self.row['g'],self.row['k'])
        w=deepcopy(self.saved['proof'])
        w['outcomes']['Flexible'][1]=0
        with self.assertRaisesRegex(ValueError,'separators'):
            v.witness(s,w)

    def test_grade(self):
        record=deepcopy(self.saved['caps']['32'])
        values=record['counts'].copy()
        y=self.row['data']['y']
        target=self.saved['target']
        record['pred'][19]+=.01
        with self.assertRaisesRegex(ValueError,'numerical prediction'):
            v.grade(record,record['sha'],values,y,target)
        record['counts'][3]+=1
        with self.assertRaisesRegex(ValueError,'count trace'):
            v.grade(record,record['sha'],values,y,target)


if __name__=='__main__':
    unittest.main()
