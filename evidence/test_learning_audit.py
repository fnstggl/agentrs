import unittest
import numpy as np
from lab.heads import model
from lab.rollout import collect,panel
from lab.cost import Meter
from lab.verify_train import audit_arm
from lab.conditional import crossed
from lab.decoding import rank


class Audit(unittest.TestCase):
    def test_counterfactuals(self):
        w=model(411)
        r=crossed(w,32,3)
        self.assertEqual(r['bill']['fits'],3*6*2*4)
        for k,cost in [('always',.035),('selective',.015)]:
            hit,net=r['quality_net'][k]
            self.assertAlmostEqual(hit,2/3)
            self.assertAlmostEqual(hit-net,cost)

    def test_reconstruct(self):
        w=model(839)
        starts=panel(876,20,2)
        t=collect(w,starts,Meter())
        r,q=audit_arm(w,starts)
        np.testing.assert_array_equal(q[:,0],t.quality)
        np.testing.assert_array_equal(q[:,1],t.price)
        self.assertEqual(r['correlation'],1.)
        # A random press + read fixes one third of cases missed without feedback.
        self.assertAlmostEqual(r['random_press_sample'],(1+2*r['no_reply'])/3)
        self.assertAlmostEqual(r['live']-r['false_reply'],r['diagnostic_sample'])

    def test_ranking(self):
        labels=np.array([[1,1,0,0,0,0],[0,1,0,0,0,1]])
        self.assertEqual(rank(labels,labels),1)
        self.assertEqual(rank(1-labels,labels),0)
        self.assertEqual(rank(labels*0,labels),.5)
