"""Receiver regression checks on hand-made public examples."""
import unittest
import numpy as np
from .audit_live import mutation,binding,selection,audit_live


class LiveChallenge(unittest.TestCase):
    def test_mutation(self):
        self.assertIsNone(mutation('0'))
        self.assertIsNone(mutation('["!",2]'))
        self.assertEqual(mutation('["&",1,2]'),['|',1,2])

    def test_binding(self):
        x=(np.arange(1024)[:,None]>>np.arange(9,-1,-1))&1
        ids=[512,256,128,64,32,16,8,4]
        y=1-x[ids,4]
        self.assertEqual(binding(0,x,ids,y,list(range(10))),(4,0))
        with self.assertRaisesRegex(ValueError,'probe'):
            binding(0,x,ids,y,list(range(10)),[[0,99]])

    def test_gates(self):
        r=dict(trees=dict(always=1,fresh=2,live=1,restored=1,consistent=1,wrong=2),
               gate=.4,errors=0,mutant=['&',1,2])
        selection(r,1,0,3,1)
        for field in ('live','always','consistent','restored','wrong'):
            with self.assertRaises(ValueError):
                selection({**r,'trees':{**r['trees'],field:3}},1,0,3,1)
        with self.assertRaisesRegex(ValueError,'gate'):
            selection({**r,'gate':-.1},1,0,3,1)
        with self.assertRaisesRegex(ValueError,'null'):
            selection({**r,'mutant':None},1,0,1,0)

    def test_no_subset(self):
        with self.assertRaisesRegex(ValueError,'incomplete'):
            audit_live([])
        with self.assertRaisesRegex(ValueError,'receiver cost'):
            audit_live([dict(seed=300,source='rollback',target='scope',active=True,
                             donor_cap=16,units=95)])
