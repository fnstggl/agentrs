"""Synthetic predecessor, handoff, alias and ordering tests."""
from collections import Counter
import unittest
import numpy as np
if __package__:
    from . import read_detour as p,read_orders as orders
else:
    import read_detour as p,read_orders as orders


class Pages(unittest.TestCase):
    def test_merge(self):
        a=[0]+p.IDENTITY
        # Roots 0 and 1 both reach 2, then propose 0. For Return, only
        # the first run rejects that proposal. The last seven pairs hold.
        b=[0,2,2,0,3]+[3]*4+p.IDENTITY[:16]
        trials=p.trials([[a,b]])
        for test,want in ((0,[0,0]),(1,[3,0])):
            artifact=p.encode([test,[0,0]+[12]*7])
            out=p.execute(artifact,[trials],Counter())[0]
            self.assertEqual(out.tolist(),want)

    def test_predecessor_reset(self):
        first=[0,1,2,2,3]+[3]*4+p.IDENTITY[:16]
        last=[0,0,1,1,3,0,1,3,3]+p.IDENTITY[:16]
        pair=[first,last]
        spec=[1,[0]+[12]*7+[0]]
        self.assertEqual(p.literal(spec,pair),[2,1])
        self.assertEqual(p.literal(spec,pair,True),[2,3])
        out=p.execute(p.encode(spec),[np.array([pair])],Counter())[0]
        self.assertEqual(out.tolist(),[1])

    def test_scalar(self):
        # Every symbol, using the same invented irregular page.
        page=[3]+[int(v*v%4) for v in range(24)]
        histories=np.array([[page,[2]+p.IDENTITY]])
        for v in range(30):
            for test in range(2):
                s=[test,[v]*9]
                self.assertEqual(p.trajectory(s,histories)[0].tolist(),
                                 p.literal(s,histories[0].tolist()))

    def test_rejection(self):
        for x in ([1,[]],[0,[0]*8],[0,[30]*9],[True,[1]*9],[-1,[1]*9]):
            with self.assertRaises(ValueError):
                p.encode(x)
        a=p.encode([1,[0]*9])
        a['charge']-=1024
        with self.assertRaises(ValueError):
            p.execute(a,[],Counter())
        self.assertTrue(p.eligible(dict(kib=524288,cpu=5.,wall=6.)))
        self.assertFalse(p.eligible(dict(kib=524289,cpu=5.,wall=4.)))

    def test_cycle_repeats(self):
        self.assertGreater(orders.feasible([0]*16),1)
        self.assertEqual(orders.feasible([2]*16),0)
        self.assertEqual(orders.feasible(None),0)

    def test_mutations(self):
        if not (p.ROOT/'buy-isolate.json.gz').exists():
            self.skipTest('run from detour.review')
        for key in ('x','y','seals'):
            t=p.read(p.ROOT,'buy-isolate')[0]
            if key=='x':
                t['x'][6][1][0]^=1
            elif key=='y':
                t['y'][5][0]^=1
            else:
                t['seals'][11]='00'*32
            with self.assertRaises(ValueError):
                orders.audit(t,'isolate')


if __name__=='__main__':
    unittest.main()
