import unittest
from random import Random
import numpy as np
from lab.joints import execute,fit
from .synthesis import (Workspace,eligible_indices,export,STRUCTURES,
                        GROUPS,design,LOTTERY,STATIC)
from .design import random_words
from .predicate import predicates,orbit


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=Workspace()
        cls.x = [[],[0,1]]+random_words(67,30,False)
        cls.y = [1,0,0,1]*8
        cls.prior = dict(late=[1/7]*7)

    def test_classes(self):
        self.assertEqual(sorted(sum(GROUPS,[])),predicates())
        for g in GROUPS:
            for j in g:
                self.assertEqual(orbit(j),g)
        self.assertEqual(STATIC,tuple(Random(514301).sample(range(6),6)[:2]))
        self.assertEqual(len(set(LOTTERY)),2145)

    def test_random(self):
        for j in range(6):
            pair=[j,(j+1)%6]
            q=eligible_indices(pair,'live')
            r=eligible_indices(pair,'random_binding')
            self.assertEqual(len(q),len(set(r)))
            self.assertEqual(q[-2:].tolist(),r[-2:].tolist())

    def test_scores(self):
        j,s=self.model.choose(self.x,self.y,self.prior,'full')
        k,t=self.model.choose(self.x,self.y,self.prior,'pooled')
        self.assertEqual(j,k)
        self.assertAlmostEqual(s['risk'],t['risk'],places=12)
        z=execute(export(j,'intact')['raw'],self.x)
        np.testing.assert_allclose(s['winning_head'],fit(z,self.y),atol=1e-11)

    def test_future(self):
        a=self.model.choose(self.x,self.y,self.prior,'live',True)[1]['forecasts']
        b=self.model.choose(self.x,self.y[:24]+[1-i for i in self.y[24:]],
                            self.prior,'live',True)[1]['forecasts']
        self.assertEqual(a[:25],b[:25])
        self.assertNotEqual(a[25:],b[25:])

    def test_executes(self):
        ref=design(self.model.tokens,self.x)
        for j in range(0,len(STRUCTURES),103):
            for edit in ('intact','sham'):
                z=execute(export(j,edit)['raw'],self.x)
                self.assertEqual(z.tolist(),ref[:,j].astype(int).tolist())
