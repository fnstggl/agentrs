"""Small tie, shift, budget and offer-set checks."""
import json
from pathlib import Path
from collections import Counter
import unittest
import numpy as np
if __package__:
    from . import choice_read as c
else:
    import choice_read as c


class TestChoice(unittest.TestCase):
    def test_pair_shift(self):
        rng=np.random.default_rng(232)
        x=rng.normal(size=(4,2,3,4))
        y=rng.normal(size=(4,2,3))
        p=rng.random(size=y.shape)
        mat,ok,shift=c.l.normal_equations(x,y,p)
        tx=np.zeros(4)
        tt=np.zeros(4)
        g=np.zeros((4,4))
        for r,a,b in np.ndindex(*y.shape):
            v=x[r,a,b]*p[r,a,b]
            tx+=y[r,a,b]*v
            tt+=y[r-1,a,b]*v
            g+=np.outer(v,x[r,a,b])
        np.testing.assert_allclose(ok,tx)
        np.testing.assert_allclose(shift,tt)
        np.testing.assert_allclose(mat,g)
        self.assertFalse(np.array_equal(tt,tx))

    def test_zero_offer(self):
        x=[[0]*8]*16
        y=[[180]*8]*16
        v=c.decision(x,y,c.m.BASE,c.m.BASE,{'true':np.ones(30)},Counter())
        self.assertEqual(v['delta'],[0.]*30)
        self.assertFalse(any(q<0 for q in v['scores'].values()))

    def test_per_device_vs_fixed(self):
        rows=[]
        for a,b in [(6,4),(2,3)]:
            rows.append({(name,p):value for p in c.PHASES
                for name,value in [('seed',a),('joint',b),('joint-loss',2),
                    ('cold',4),('fit/oracle',8),('true',a),('sse',a),('shift',b)]})
        out=c.bound(rows,'frozen')
        self.assertEqual(out['ceiling'],9)
        self.assertEqual(out['versus_cold'][1],8)
        self.assertEqual(out['change']['joint'],[-1,1,1])
        rows[0]['true','initial']=7
        with self.assertRaisesRegex(ValueError,'two offers'):
            c.bound(rows,'initial')

    def test_receipts(self):
        base=Path(__file__).resolve().parent
        paths=json.loads((base/'choice_path.json').read_bytes())
        decisions=json.loads((base/'choice_read.json').read_bytes())
        self.assertEqual(paths['stats']['fits'],160)
        for buyer in ('uniform','design'):
            self.assertEqual(paths['decisions'][buyer],decisions['ledger'][buyer]['digest'])
        self.assertEqual(decisions['offers_and_selectors']['grades'],1440)


if __name__=='__main__':
    unittest.main()
