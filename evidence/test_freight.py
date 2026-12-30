from lab.freight import *
from lab.freight_read import verify
from lab.antichain import consistent,practice
from lab.freight_host import world
from lab.freight_trial import buy
from pathlib import Path
import unittest,json

class Frontier(unittest.TestCase):
    def test_register_and_close(self):
        # Recovery of an arbitrary monotone function without the host topology.
        m=[15,17,50,82,224]
        data=render(m)
        bases,rows,cost=practice(lambda i:int(data[i]))
        self.assertEqual(len(rows),len(dict(rows)))
        np.testing.assert_array_equal(render(bases),data)
        self.assertTrue(cost)

    def test_minimum_labels(self):
        s=consistent((),[(0,0),(255,1),(7,1),(33,0)])
        raw=compile_body(classify(s)[0])
        ids=address(raw)
        self.assertEqual(len(set(ids)),sum(s.lo!=s.hi)+2)
        for i in np.flatnonzero(s.hi&~s.lo):
            # A positive closure of i or j distinguishes any two
            # incomparable free elements, and the larger of comparable ones.
            sup=s.lo|UP[i]
            self.assertTrue((sup<=s.hi).all())
            self.assertTrue(sup[i])
            self.assertFalse(s.lo[i])
            self.assertEqual(sum(ids==ids[i]),1)

    def test_blind_and_control(self):
        cases,first,*_=world(0)
        base=practice(lambda i:int(cases['keep'][i]))[0]
        blind=[]
        for name,y in cases.items():
            read=lambda i:int(y[i])
            b=buy(base,first,read,np.ones(9),'blind')[0]
            blind.append([j for j,t in b])
            live,trace,raw,_=buy(base,first,read,np.ones(9),'proof')
            self.assertEqual(len(live),len(set(dict(live))))
            a,b=[emit(raw,fresh(raw,live[:n])) for n in [16,32]]
            self.assertEqual(a.ops[:-1],b.ops[:-1])
            for j,t in live:self.assertEqual(t,b.run([j])[0])
        self.assertEqual(len(set(map(tuple,blind))),1)

    def test_untrusted_scores(self):
        h=json.loads(Path('freight/0.json').read_text())
        verify(h)
        h['jobs']['weave']['scores']['active16'][0]+=1
        with self.assertRaises(AssertionError):verify(h)

    def test_revoke(self):
        s=consistent((3,12),[(0,0),(255,1),(3,0)])
        self.assertEqual(s.base,())
        self.assertFalse(s.lo[12])
        self.assertFalse(s.hi[3])
