"""Synthetic ranking boundaries and explicit twin simulations."""
import unittest
import numpy as np

if __package__:
    from . import inquiry_check as review
else:
    import inquiry_check as review

cold=review.cold


class TestInquiry(unittest.TestCase):
    def test_choice(self):
        v=np.array([3,4,5,6,7,5],dtype=np.int64)
        s=np.array([9,2,1,2,8,3],dtype=float)
        # Exactly two fifths qualifies, maximizing and tie-breaking are separate.
        self.assertEqual(review.options(10,v,{5},s),(1,3,2,2))
        self.assertEqual(review.options(10,10-v,{5},s),(1,3,2,2))
        self.assertEqual(review.options(10,v,{1,5},s),(3,2,1,1))
        s[2]=2
        self.assertEqual(review.options(10,v,{5},s),(2,3,3,1))
        self.assertEqual(review.options(10,v,{1,2,3,5},s),(0,0,2,2))

    def test_changed_answer(self):
        # Distinct mode masses. Some worlds occur in both sets, some just one.
        r=cold.Survey()
        fixture=[(np.array([91]),1<<73|1<<1431,1<<73|1<<2431,[])]
        observed=review.sensitivities(r,fixture)
        words=[cold.word(i) for i in range(cold.ACTIONS)]
        truth=np.zeros(cold.ACTIONS,dtype=np.int64)
        for d in [73,73,1431,2431]:
            ad=[cold.core.literals(r.codes[j]) for j in (91,d)]
            responses=[np.array(cold.replies([kind,*ad],words)) for kind in ('latch','recheck')]
            truth+=responses[0]!=responses[1]
        self.assertGreater(int(truth.max()),0)
        np.testing.assert_array_equal(observed,truth)

    def test_projection(self):
        # No evidence leaves equal potentials. Guard projection uses three
        # independent clause samples and four matches per unsigned pair.
        a=1-.75**3
        logits=np.zeros((112,2))
        pred=np.full(8448,a)
        change=np.zeros(8448)
        for k in range(256,8448):
            x,j=divmod(k-256,32)
            z=x//32*32+j
            waiting=0 if z==x else a*(1-a)*a
            change[k]=waiting*(1-a)
            pred[k]=(x!=cold.SWAP[z])*a*(1-a)+waiting-change[k]/2
        review.soft_check(logits,0.,pred,change)
        change[0]=1.
        with self.assertRaises(ValueError):
            review.soft_check(logits,0.,pred,change)

    def test_conditional_receipt(self):
        v=dict(action=7,one_units=3,prior_units=10,route=False,rectangles=2)
        stats=dict(v,one_units=7,sign=1,conditioning_word_positions=0,splits=0,peak_per_mode=1,
                   pruned=0,unions=0,action_box_pairs=2*cold.ACTIONS)
        cold.compare(stats,v,1,())
        for name,value in [('action',3),('one_units',3),('prior_units',20),('sign',0)]:
            with self.assertRaises(ValueError):
                cold.compare(dict(stats,**{name:value}),v,1,())


if __name__=='__main__':
    unittest.main()
