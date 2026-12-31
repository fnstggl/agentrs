"""Read-only rejection tests on the existing rounded hierarchy development archive."""
import json
import os
import unittest

if __package__:
    from .read_terrain import cardinality, catalog, exercise, get, legal, raw
    from .read_programs import recover, shape
else:
    from read_terrain import cardinality, catalog, exercise, get, legal, raw
    from read_programs import recover, shape


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=os.environ.get('PYRAMID','pyramid')
        cls.t=get(root,'tapes-rival',{})[-1]
        cls.a=get(root,'audit-rival',{})[-1]
        cls.v=get(root,'base-rival',{})[-1]['arms']['oracle']

    def test_carry(self):
        a=self.v
        self.assertEqual(recover(a['raw']),(a['spec'],(176,21,23840)))
        for j,k in ((1,1),(6,1),(44,2),(76,2),(78,1),(175,1)):
            p=json.loads(a['raw'])
            if k==2:
                p['nodes'][j][k][0]+=1
            else:
                p['nodes'][j][k]+=1
            self.assertRaises(ValueError,recover,raw(p).decode())

    def test_relabel(self):
        s=self.v['spec']
        p=s['order']
        self.assertEqual(shape(s),shape(dict(s,order=p[::-1])))
        bad=p.copy()
        bad[2],bad[3]=bad[3],bad[2]
        self.assertNotEqual(shape(s),shape(dict(s,order=bad)))

    def test_prices_and_trace(self):
        exercise(self.t,self.a,'rival')
        self.assertRaises(ValueError,exercise,self.t,dict(self.a,actions=38),'rival')
        w=self.t['y']
        self.assertRaises(ValueError,exercise,dict(self.t,y=w[:-1]+[w[0]]),self.a,'rival')
        self.assertTrue(legal(dict(cpu=5.,wall=7.,kib=524288)))
        self.assertFalse(legal(dict(cpu=5.1,wall=7.,kib=524288)))

    def test_combinatorics(self):
        self.assertEqual([cardinality(0,2,i) for i in range(5)],[0,0,4,4,1])
        groups,tests,masks=catalog()
        self.assertEqual((len(groups),len(tests)),(280,288))
        self.assertEqual(set(m.bit_count() for m in masks[:36]),{70})


if __name__=='__main__':
    unittest.main()
