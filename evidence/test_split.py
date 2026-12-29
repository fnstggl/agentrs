import unittest
from lab.separate import support_set,split,fit,Buyer
from lab.worlds.pairs import twins
from lab.worlds.coupled import actuators
from lab.worlds.bench import Console,press,READ
from lab.baselines import association
from lab.decide import worlds
import numpy as np


class TestSplit(unittest.TestCase):
    def test_joint(self):
        for seed in range(5):
            w=actuators(seed,2,False)[0]
            host=Console(w,3)
            v=host.reset()
            h=support_set(v)
            self.assertEqual(len(h),2)
            i,j=map(int,np.where(association(v)==1)[0])
            self.assertFalse(split(h,v,READ))
            self.assertTrue(split(h,v,press(i)))
            u,_=host.step(press(i))
            self.assertFalse(split(h,u,READ))
            z,_=host.step(press(j))
            self.assertTrue(split(h,z,READ))

    def test_relabel(self):
        for seed in range(5):
            x=lambda w:support_set(Console(w,4).reset())
            h=x(twins(seed)[0])
            self.assertEqual(h,x(worlds(seed,'copies')[0]))
            self.assertEqual(len(x(worlds(seed,'duplicate')[0])),2)
            self.assertEqual(len(x(worlds(seed,'solved')[0])),1)

    def test_returns(self):
        self.assertEqual(fit([(True,False,1),(True,False,0)])[(True,False)],.5)
        self.assertEqual(fit([(True,False,0)])[(True,False)],0)
