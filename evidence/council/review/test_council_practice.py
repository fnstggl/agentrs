"""Adverse fixtures for practice wiring, orientation, and gradients."""
from copy import deepcopy
from random import Random
import unittest
import numpy as np
import torch
from council import network
if __package__:
    from . import council_direction as direction,council_model_check as review
else:
    import council_direction as direction,council_model_check as review
p=review.p


class Practice(unittest.TestCase):
    def test_draws(self):
        for n in (2,3,6,9,12):
            for seed in (41,5189):
                self.assertEqual(p.sample(Random(seed),n),Random(seed).sample(range(1,13),n))
        x,y=p.generated(8,3)[0]
        self.assertEqual(len(x),32)
        self.assertEqual(x[:2],p.START)
        self.assertEqual(x[-2:],p.FINAL)
        self.assertEqual(len(y),32)
        self.assertEqual(p.signs(.5,50),0)

    def test_temporal(self):
        for seed in range(19):
            priority=[0]+Random(seed).sample(range(1,13),12)
            for mode in (0,1):
                self.assertEqual([z[3::2] for z in p.events(p.FINAL,priority,mode)],[[mode]*3]*2)
        x=[[4,0,4,3,1,2,1,2,4]]
        self.assertEqual(p.events(x,list(range(13)),1),[[0,0,0,0,1,0,0,1]])

    def test_prefix(self):
        paid=p.generated(8,3)[0]
        changed=deepcopy(paid)
        changed[0][16][:2]=[11,12]
        changed[1][16][0]^=1
        changed[1][31][5]^=1
        self.assertNotEqual(p.targets(paid),p.targets(changed))
        direct=review.own.features([paid])
        self.assertTrue(np.array_equal(direct,review.own.features([changed])))
        # The public evaluator can also supply shortened counts from a
        # full ledger. Replacing all purchases after the cap must be inert.
        for n,features in zip(review.own.SIZES,direct):
            x,y=deepcopy(paid)
            x[n:]=[[12]*9]*(32-n)
            y[n:]=[[1]*8]*(32-n)
            alt=network.counts([x],[y],13,[n])
            self.assertTrue(np.array_equal(features,alt.numpy()))

    def test_complement(self):
        paid=p.generated(8,77)[0]
        x,y=paid
        other=x,[[1-t for t in v] for v in y]
        self.assertEqual(p.targets(paid),p.targets(other))
        self.assertTrue(np.array_equal(review.own.features([paid]),review.own.features([other])))
        tie=[[1]*8,[1]+[0]*7]
        self.assertEqual(p.invert(tie),0)

    def test_gradient(self):
        torch.set_num_threads(1)
        data=[p.generated(8,i)[0] for i in range(6)]
        valid=(review.own.features(data)[-1],*review.own.targets(data))
        result=direction.compare(review.initial(8),valid,np.random.default_rng(42))
        self.assertLess(result['difference'],1.e-7)

    def test_corruption(self):
        self.assertRaises(ValueError,review.verify_clock,0,'start',dict(epochs=[]),{})
        self.assertRaises(ValueError,p.meter,dict(cpu=-1,wall=1,kib=1))
        self.assertRaisesRegex(ValueError,'split',next,p.verified([]))


if __name__=='__main__':
    unittest.main()
