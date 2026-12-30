"""Small independent failure cases for graph and schedule replay."""
import json
import unittest
import numpy as np

if __package__:
    from . import panel_check as c
else:
    import panel_check as c


class PanelTests(unittest.TestCase):
    def test_shift_and_latch(self):
        cycle = tuple(range(1,8))+(0,)
        ident = tuple(range(8))
        a = ('memory',(cycle,ident,ident),0,1,0)
        b = ('load',(cycle,ident,ident),0,1,0)
        # A single key's effect depends on the previous latch or loaded bit.
        self.assertEqual(c.raw_reply(a,2,(0,)), (1,))
        self.assertEqual(c.raw_reply(a,2,(1,0)), (0,0))
        self.assertEqual(c.raw_reply(a,2,(1,1,0)), (0,0,1))
        self.assertEqual(c.raw_reply(b,2,(0,)), (0,))
        for spec in (a,b):
            raw = c.compile_bytes(spec)
            self.assertEqual(raw,c.compile_bytes((*spec[:-1],1)))
            self.assertTrue(np.array_equal(c.execute(raw),c.transition(spec)))
            self.assertIsNone(c.difference(spec,spec))
        self.assertEqual(c.difference(a,b),(2,(0,)))

    def test_bad_graph(self):
        spec = c.device(2,'load')
        raw = json.loads(c.compile_bytes(spec))
        raw['out'] = 0
        with self.assertRaises(ValueError):
            c.execute(c.canonical(raw))

    def test_prefix_offers(self):
        fixed = c.fixed()
        self.assertEqual(len(fixed),30)
        for prefix in c.KEYS:
            deck = [m for m,w in fixed[:27] if w[:2]==prefix]
            self.assertEqual(len(deck),3)
            ids = {tuple((m>>j)&1 for m in deck) for j in range(8)}
            self.assertEqual(len(ids),8)

    def test_corrupted_reply(self):
        spec = c.device(0,'memory')
        rows = [(m,w,c.raw_reply(spec,m,w)) for m,w in list(c.OPEN)+c.fixed()]
        empty = {}
        acts = [dict(forecast=empty,pre=c.digest([m,w,empty])) for m,w,y in rows]
        trial = dict(kind='sat',fresh=32,fit={'16':{},'32':{}},actions=acts)
        c.acquisition(trial,'sat',rows,'fixed',0,spec,c.Counter())
        u,w,y = rows[-1]
        rows[-1] = (u,w,y[:3]+(1-y[-1],))
        with self.assertRaises(ValueError):
            c.acquisition(trial,'sat',rows,'fixed',0,spec,c.Counter())


if __name__ == '__main__':
    unittest.main()
