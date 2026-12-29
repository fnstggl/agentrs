import unittest
from collections import Counter
import numpy as np
from lab.retain import fit, pool, Search, predict, build, proposals, plan, replay
from lab.refit import geometry,refit
from lab.agent import deploy
from lab.cost import Meter
from word_agent import deploy_from_arrays


class Retain(unittest.TestCase):
    def setUp(self):
        self.base=dict(graph=[[0,1,1,0],[0,0,1,0]],labels=[0,1])
        self.t=[[0,1,1,0],[1,0,1,0]]
        run=deploy_from_arrays(self.t,[1,2])
        self.data=[(w,run(w)) for w in [(1,0,2,0,1),(0,0,1,1,1),(2,0,0,1,0),(3,0,1,3,2)]*2]

    def test_score(self):
        b=pool(self.base)
        self.assertEqual(len(b),9)
        s=fit(b,self.data,self.base,Counter())
        self.assertEqual(int(s.err.min()),0)
        for i,row in enumerate(b):
            t=row[:2].tolist()
            other=refit(geometry(dict(graph=t)),self.data,Meter())
            self.assertEqual(other['labels'],s.labels[i,:2].tolist())
        t=self.t
        self.assertEqual(replay(self.base,build(self.base,t)),t)
        bigger=[[0,1,1,0],[1,2,1,0],[1,2,0,1]]
        self.assertEqual(replay(self.base,build(self.base,bigger)),bigger)

    def test_budget(self):
        a=Search(self.base,123)
        a.update(self.data,5)
        self.assertEqual(a.bill['rounds'],5)
        self.assertEqual(a.bill['attempted'],5*128)
        self.assertEqual(a.best(),self.t)
        self.assertLessEqual(len(a.bank),16)
        self.assertEqual(self.base['graph'][1][0],0)

    def test_offers(self):
        words=proposals(17,3)
        self.assertEqual(len(words),len(set(words)))
        self.assertTrue(all(len(w)==6 for w in words))
        s=Search(self.base,123)
        s.update(self.data,2)
        x=predict(s.s,words,s.bill)
        self.assertEqual(x.shape,(len(s.bank),len(words),7))
        for i,t in enumerate(s.bank):
            run=deploy_from_arrays(t,s.s.labels[i])
            for w,y in zip(words,x[i]):
                self.assertEqual(tuple(y),run(w))
