"""Synthetic checks of the revision audit helpers."""
from collections import Counter
from fractions import Fraction
import unittest
import numpy as np
import torch

if __package__:
    from . import smooth_choice as choice, smooth_replay as replay, smooth_tie as tie
else:
    import smooth_choice as choice, smooth_replay as replay, smooth_tie as tie


class Tests(unittest.TestCase):
    def test_prefix(self):
        # First active challenge is uncertain. The following question
        # distinguishes holding 7 from holding 2. All other votes are idle.
        x = [*choice.s.OPEN,[7,2,7,0,0,0,0,0,0]]
        y = [[0]*8,[1]+[0]*7,[1,0,0,0,0,0,0,0]]
        observed = choice.soft([x],[y])[0]
        err = Fraction(26,300)
        # First success moves to 2, after which the display on 7 is fair.
        # First loss leaves 7, so the next true bit is certainly zero.
        h = ((1-err)/2)/((1-err)/2+err*(1-err))
        self.assertAlmostEqual(float(observed[7,2,0]),float(h))
        self.assertAlmostEqual(float(observed[7,7,2]),float(1-h))
        self.assertAlmostEqual(float(observed[7,2,4]),float(1-h))
        flipped = [[1-a for a in w] for w in y]
        self.assertTrue(torch.equal(observed,choice.soft([x],[flipped])[0]))

    def test_same_logits(self):
        r = np.random.default_rng(8194)
        dims = {'embed.weight':(16,14),'embed.bias':(16,),'address.weight':(2,16),
                'address.bias':(2,),'cell.weight_ih':(48,48),'cell.weight_hh':(48,16),
                'cell.bias_ih':(48,),'cell.bias_hh':(48,)}
        for k in ('duel','route'):
            dims.update({k+'.0.weight':(16,48),k+'.0.bias':(16,),k+'.2.weight':(1,16),k+'.2.bias':(1,)})
        theta = {k:np.asarray(r.normal(0,.1,v),np.float32) for k,v in dims.items()}
        weights = {k:torch.tensor(t) for k,t in theta.items()}
        x = [*choice.s.OPEN,[1,0,7,0,1,0,7,0,1],[2,3,4,5,6,7,8,9,10]]
        y = [[0]*8,[1]+[0]*7,[0,1]*4,[1,0]*4]
        errors = Counter()
        for method in ('exceptions','live'):
            m,_,raw = choice.infer(method,('',theta,weights),x,y,Counter(),errors)
            self.assertTrue(np.array_equal(-m,m.T))
            self.assertEqual(len(raw),64)
        self.assertLess(max(errors.values()),2e-5)

    def test_literal_tie(self):
        a = ''.join(chr(97+i) for i in range(1,25))
        bank = dict(utility=[2,2],trace=[dict(route=.25)],proposals=['-'+a,'+'+a*3])
        self.assertEqual(tie.scan(bank),([0,1],[],[1]))
        bank['proposals'][0] = '-'+a*3
        self.assertEqual(tie.scan(bank),([0,1],[1],[1]))

    def test_alias(self):
        words = [list(range(9)),[5,4,3,2,1,0,2,0,1]]
        self.assertNotEqual(choice.s.signals(words,False,(choice.s.ROLES,)),
                            choice.s.signals(words,True,(choice.s.ROLES,)))
        base = [list(range(1,25))+[1] for _ in range(128)]
        trial = {'x':[choice.s.OPEN[i%2] for i in range(32)],
                 'y':[[0]*8 if i%2==0 else [1]+[0]*7 for i in range(32)]}
        z,q = replay.estimate(True,(choice.s.ROLES,),trial,base,[50]*3072)
        self.assertEqual(len(z),3072)
        self.assertEqual(z.count(1),128*23)
        self.assertNotEqual(q[0],q[1])


if __name__=='__main__':
    unittest.main()
