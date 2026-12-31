"""Adversarial and exact checks of the paired late reader."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import unittest

if __package__:
    from . import verify_late as v
else:
    import verify_late as v


class TestLate(unittest.TestCase):
    def test_finite_bound(self):
        # Exhaust the relaxed common vector and both independent readouts.
        for n in range(1,4):
            values=list(product((0,1),repeat=n))
            for u,t in product(values,repeat=2):
                best=max(sum((q^s)==y for s,bits in ((i,u),(j,t)) for q,y in zip(a,bits))
                         for a in values for i,j in product((0,1),repeat=2))
                self.assertEqual(v.limit(u,t)[1],best)

    def test_opening_residual_tie_and_fill(self):
        x=v.early()
        ranked,s=v.late(x,[1,0,1,1]+[0]*19+[1])
        self.assertEqual(s,0)
        self.assertEqual([w[0][2] for w in ranked],[w[0][2] for w in [x[-1],*x[4:11]]])

    def test_neutral_stream(self):
        g=v.data(Path('aliases'),'reopen')[0]
        rows=deepcopy(g['rows'])
        v.pair_tapes(g['g'],rows)
        rows[1]['tape']['ny'][0]^=1
        with self.assertRaisesRegex(ValueError,'clone'):
            v.pair_tapes(g['g'],rows)

    def test_swapped(self):
        g=v.data(Path('aliases'),'reopen')[0]
        rows=deepcopy(g['rows'])
        rows[0]['runs']['swapped']['prefix']='tamper'
        with self.assertRaisesRegex(ValueError,'interchanged'):
            v.pair_tapes(g['g'],rows)


if __name__=='__main__':
    unittest.main()
