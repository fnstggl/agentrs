"""Training-only crosschecks. Uses no recipient records from evaluation."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import unittest

if __package__:
    from . import verify_prior as v
else:
    import verify_prior as v
import torch
import numpy as np


def score(g,masks):
    t = [int(m) for m in masks]
    raw = sum(map(int.bit_count,t))
    for i,j,d,s in g:
        raw += s*sum((t[k-d]>>i & t[k]>>j & 1) for k in range(d,len(t)))
    return raw


class Prior(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = v.first.initialize(0)[0][0].eval().requires_grad_(False)

    def test_pairs(self):
        from matchup.siblings import batch
        for h,i in ((0,0),(5,149),(7,499)):
            laws,sibs,*inputs = v.pairs(h,i)
            raw = batch(h,i)
            for j,(tape,graphs) in enumerate(zip(inputs,(laws,sibs,sibs))):
                np.testing.assert_array_equal(raw[2*j],tape)
                bits = v.first.answers(v.first.design(tape),graphs)
                np.testing.assert_array_equal(raw[2*j+1],bits)
                for index,(terms,flip) in enumerate(graphs):
                    labels = [int(score(terms,a)>=score(terms,b))^flip for a,b in tape[index]]
                    np.testing.assert_array_equal(bits[index],labels)

    def test_unsigned_and_complete_shift(self):
        from lab.portable import describe
        d,r,g,_ = v.measure(3,199,Counter())
        live,shift = v.condition(self.agent,d,r,g)
        ctx = v.first.inputs(*d,16)
        self.assertTrue(torch.equal(live[0],describe(ctx,self.agent(*ctx))))
        self.assertTrue(torch.equal(live[0],shift[0]))
        self.assertFalse(live[0].requires_grad)
        for a,b in zip(live[1],shift[1]):
            self.assertTrue(torch.equal(torch.roll(a,1,0),b))
        # Flip an informative recipient reply. It reverses just its signed
        # design row. Donor features and later comparisons remain identical.
        k,j,_ = live[1][0].nonzero()[0].tolist()
        labels = r[1].copy()
        labels[k,j+1] ^= 1
        changed = v.condition(self.agent,d,(r[0],labels),g)
        for offset,(old,new) in enumerate(zip((live,shift),changed)):
            self.assertTrue(torch.equal(old[0],new[0]))
            z = old[1][0].clone()
            z[(k+offset)%20,j] *= -1
            self.assertTrue(torch.equal(new[1][0],z))
            for p,q in zip(old[1][1:],new[1][1:]):
                self.assertTrue(torch.equal(p,q))

    def test_reject_unbalanced(self):
        d,r,g,_ = v.measure(1,7,Counter())
        margin,delta = r[0]
        margin[0,1] = 2
        with self.assertRaisesRegex(ValueError,"balanced recipient"):
            v.condition(self.agent,d,r,g)

    def test_primal_dual_and_causality(self):
        deps = v.make(3)
        n = sum(p.numel() for p in deps[0][0].parameters())
        result = v.pressure(3,self.agent,v.first.serialize(deps))
        self.assertEqual(result,2*n)

    def test_resume_and_tamper(self):
        before = v.digest(self.agent)
        raw,whole = v.replay(0,0,40,self.agent,None,Counter())
        part,head = v.replay(0,0,20,self.agent,None,Counter())
        other,tail = v.replay(0,20,40,self.agent,part,Counter())
        self.assertEqual(raw,other)
        self.assertEqual(whole["batches"],head["batches"]+tail["batches"])
        self.assertEqual(v.digest(self.agent),before)
        v.check(whole,raw,whole)
        for field in ("gradient","source","digest"):
            row = deepcopy(whole)
            if field=="gradient":
                row["batches"][1][1][1][1] += 1.e-4
            elif field=="source":
                row["source"] = "0"*64
            else:
                row["batches"][0][0] = "0"*64
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,"training replay"):
                v.check(row,raw,whole)
        with self.assertRaisesRegex(ValueError,"checkpoint identity"):
            v.check(whole,raw[:-1],whole)


if __name__=="__main__":
    unittest.main()
