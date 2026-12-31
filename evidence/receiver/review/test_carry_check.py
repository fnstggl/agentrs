"""Adversarial probes of receiver payload, admission, transfer and restoration."""
import unittest
from copy import deepcopy
import numpy as np

if __package__:
    from . import carry_check as c
else:
    import carry_check as c


class CarryTests(unittest.TestCase):
    def test_bind(self):
        original = [[0,1,3,1],[1,0,6,1],[2,1,4,0]]
        b = c.payload(original)
        self.assertEqual(b,bytes([0,1,3,1,1,0,6,1,2,1,4,0]))
        self.assertEqual(c.bind(b),[[0,0,4,1],[1,1,7,1],[2,0,6,1]])
        self.assertEqual(c.bind(b,True),[[0,1,4,0],[1,0,7,0],[2,1,6,0]])
        for data in (b[1:],b+b'X',bytes(12),b[:8]+b[:4]):
            with self.assertRaises(ValueError):
                c.bind(data)

    def test_no_other_slots(self):
        tree = ['latch',c.gc.p.A,c.gc.p.D]
        packet = dict(graph=c.pc.freeze(c.wire(tree)),pool=[[999,tree]])
        raw = {'choices':{'live-16':packet}}
        saved = c.extract(raw,16)
        other = ['recheck',tree[1],c.gc.p.A]
        altered = dict(graph=c.pc.freeze(c.wire(other)),pool=[[42,other]])
        self.assertEqual(c.extract({'choices':{'live-16':altered}},16),saved)
        bad = deepcopy(raw)
        bad['choices']['live-16']['graph']['sha'] = '0'*64
        with self.assertRaisesRegex(ValueError,'locked'):
            c.extract(bad,16)

    def test_polarity(self):
        x = c.gc.fixed()[:8]
        y = [1,1,0,1,1,0,1,1]
        a,valid,_,_,_ = c.sample(x,y)
        b,*_ = c.sample(x,[1-v for v in y])
        self.assertTrue(np.array_equal(a,b))
        self.assertGreater(len(valid),1)
        self.assertEqual(set(a[:,0]),{0,1})
        self.assertEqual(len(a),2048)

    def test_identity(self):
        goals = c.goals(50000)
        self.assertEqual(len(goals),256)
        for word in goals:
            c.gc.p.validate(word,10)
        self.assertEqual([v//448 for v in goals[0]],[2,1,3,4,1])
        self.assertEqual([v//64%7 for v in goals[0]],[0,0,2,3,0])


if __name__=='__main__':
    unittest.main()
