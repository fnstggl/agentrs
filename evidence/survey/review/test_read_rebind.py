"""Boundary checks for the independent recipient reader."""
import unittest
import numpy as np

if __package__:
    from . import read_rebind as r
else:
    import read_rebind as r


class RebindingTests(unittest.TestCase):
    def test_grammar(self):
        self.assertEqual(len(r.CODES),25)
        turns = [False,True,True,False,True]
        self.assertEqual(list(r.refs(r.LAG, turns)), [0,0,1,2,3])
        self.assertEqual(list(r.refs(r.RUN, turns)), [0,0,0,3,3])
        self.assertEqual(r.advance(0,3),552)
        self.assertEqual(r.advance(0,2),23)
        self.assertEqual(r.advance(575,0),552)

    def test_movement(self):
        w = [0,0,2,0]
        self.assertEqual(r.pairs(w,r.LAG), [(1,0),(0,0),(1,1)])
        # An odd label on the self-comparison excludes Lag.
        self.assertIsNone(r.constraints(r.LAG,[[],[],w],[[],[],[2,2,2]]))
        self.assertIsNotNone(r.constraints(r.RUN,[[],[],w],[[],[],[2,2,2]]))

    def test_packets(self):
        p = r.messages(None,r.LAG,'Flip')
        self.assertIsNone(p['intact'])
        self.assertEqual(p['misleading'],r.LAG)
        self.assertEqual(len(r.canonical(p['misleading'])),9)
        for bad in ([0,1,1,0,452400],[False,1,1,0],[0,1,1,3],{'field':[1]}):
            with self.assertRaises(ValueError):
                r.messages(bad,r.RUN,'Lag')

    def test_meter_and_sign(self):
        self.assertEqual(r.bill(8)['actions'],120)
        self.assertTrue(r.meter(dict(cpu=5,wall=3,kib=524288),5))
        self.assertFalse(r.meter(dict(cpu=5.1,wall=3,kib=524288),5))
        self.assertFalse(r.meter(dict(cpu=0,wall=1,kib=524289),5))
        with self.assertRaises(ValueError):
            r.check_total(dict(cpu=1,kib=20,wall=1),dict(cpu=2,kib=20,wall=1))
        x = np.ones((128,24),dtype=np.int8)
        g = r.grade(x[:1],x,-x[:1],-x,True)
        self.assertEqual((g['head'],g['hits'],g['inverse']),(-1,3072,0))
        self.assertEqual(r.grade(x[:1],x,-x[:1],-x,False)['hits'],0)

    def test_deferred_write_and_tamper(self):
        vm = dict(initial=[0],nodes=[['input'],['write',0,0],['read',0]],out=2)
        self.assertEqual(r.run(vm,[[1,2,3]]).tolist(),[[1,2]])
        for op in (1,2):
            raw = r.canonical(dict(initial=[],nodes=[['input'],['constant',op]],out=1))
            graph = dict(raw=raw.decode(),sha=r.digest(raw),nodes=2,cells=0,units=2)
            if op==1:
                r.program(graph,-1,None,None)
            else:
                with self.assertRaises(ValueError):
                    r.program(graph,-1,None,None)


if __name__=='__main__':
    unittest.main()
