"""Adverse checks and an exact small test of the rotated-rule control."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import json
import unittest
import numpy as np
if __package__:
    from . import check_directions as h
else:
    import check_directions as h

w=h.w
v=h.v


class TestWriter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        loc=Path('allot')
        cls.row,cls.f,cls.grades=[v.archive(loc,s,'challenge')[3]
                                for s in ('tapes','writer','grade-writer')]
        cls.fit=cls.f['caps']['16']
        cls.models=cls.fit['models']

    def test_sham(self):
        raw={n:w.compile_retained(m) for n,m in self.models.items()}
        self.assertEqual(w.check_control(self.models,raw)['genuine_routes'],7)
        j=json.loads(raw['sham'])
        routes=[q for q in j['nodes'] if q[0]=='affine']
        routes[-1][1]=0
        raw['sham']=v.canonical(j)
        with self.assertRaisesRegex(ValueError,'predecessor|route'):
            w.check_control(self.models,raw)

    def test_identity(self):
        m=deepcopy(self.models['live'])
        m['edit']='sham'
        with self.assertRaisesRegex(ValueError,'bytes'):
            w.compile_retained(m)

    def test_evidence(self):
        rec=deepcopy(self.fit['bill']['evidence']['trained'])
        x,y=v.evidence(self.row,'challenge')
        rec['sha']='0'*64
        with self.assertRaisesRegex(ValueError,'potentials'):
            h.evidence(x[:16],y[:16],rec['rules'],rec)

    def test_cost(self):
        f=deepcopy(self.f)
        f['caps']['16']['cost']['cpu']=15.01
        with self.assertRaisesRegex(ValueError,'cap'):
            w.verify(self.row,f,self.grades,'challenge',w.FIRST)

    def test_equivalence(self):
        rotated=((1,1,1,0,1),(2,1,2,1,2))
        self.assertEqual(self.fit['bill']['evidence']['rotated']['rules'],list(map(list,rotated)))
        covered=0
        for n in range(1,7):
            rows=np.asarray(list(product((0,1),repeat=n)))
            shape=(len(rows),n,n)
            for mask in (np.broadcast_to(rows[:,None,:],shape),np.broadcast_to(rows[:,:,None],shape)):
                a,b=h.simulate(rotated,mask)
                np.testing.assert_array_equal(a,b)
                np.testing.assert_array_equal(a,rows.sum(1))
                covered+=len(rows)
        self.assertEqual(covered,252)
        example=[[[1,0,0,1],[0,0,1,0]]]
        self.assertEqual([w.equations(r,v.LOW,'none',example)[0] for r in rotated],[3,4])


if __name__=='__main__':
    unittest.main()
