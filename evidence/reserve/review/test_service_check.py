"""Synthetic tests of reuse rules, head semantics, caps and replay billing."""
import unittest

if __package__:
    from . import service_check as s
else:
    import service_check as s


class Checks(unittest.TestCase):
    def test_decisions(self):
        raw=bytes([0,1,0])
        shown=bytes([1,0,1])
        wrong=bytes([1,1,1])
        for m in ('cache','incremental','retain'):
            self.assertEqual(s.transition(m,0,raw,shown,1),('reuse',True,3))
            self.assertEqual(s.transition(m,0,raw,wrong,1),('new',False,3))
            self.assertEqual(s.transition(m,2,raw,shown,1),('prior_only',False,3 if m=='retain' else 0))
            self.assertEqual(s.transition(m,2,raw,wrong,1),('prior_and_new',False,3 if m=='retain' else 0))
        self.assertEqual(s.transition('fresh',0,raw,shown,1),('deleted',False,0))

    def test_ambiguity(self):
        raw=bytes([0,0,1,1])
        y=bytes([1,0,0,1])
        self.assertEqual(s.vote(raw,y),([[1,1],[1,1]],[0,1]))
        self.assertEqual(s.recent(2,raw,[[1,1],[0,0]],y),[[1,1],[1,1]])
        with self.assertRaisesRegex(ValueError,'confusion'):
            s.recent(2,raw,[[2,0],[0,0]],y)
        # Raw orientation mismatches need not equal errors of the calibrated head.
        z=bytes([0,0,0,1])
        y=bytes([0,1,1,0])
        self.assertEqual(s.classification(z,y,0),3)
        self.assertEqual(s.vote(z,y)[1],[1,0])

    def test_limits(self):
        cap=dict(cpu=5.,kib=524288)
        buyer=dict(cap,cpu=10.)
        self.assertTrue(s.eligible(cap,20.,4,buyer))
        self.assertFalse(s.eligible(cap,20.001,4,buyer))
        self.assertFalse(s.eligible(cap,5.01,1,buyer))
        self.assertFalse(s.eligible(dict(cap,cpu=5.01),7.,4,buyer))
        self.assertFalse(s.eligible(cap,10.,4,dict(buyer,kib=524289)))
        self.assertFalse(s.eligible(cap,10.,4,dict(buyer,cpu=10.01)))

    def test_charge(self):
        miss=dict(hit=False,checked=56,search=dict(moves=100,offers=50,invalid=8))
        hit=dict(hit=True,checked=112,search={})
        total=s.work([miss,hit,miss])
        self.assertEqual(total['hits'],1)
        self.assertEqual(total['searches'],2)
        self.assertEqual(total['invalid'],16)
        self.assertEqual(total['validations'],224)


if __name__=='__main__':
    unittest.main()
