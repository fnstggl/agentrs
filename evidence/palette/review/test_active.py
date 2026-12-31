"""Algebra, exact search, adaptive disclosure and hard-stop checks."""
from collections import Counter
import itertools
import math
import unittest

import numpy as np
from palette.review import active as a, active_check as check, active_limit as bound


class TestActive(unittest.TestCase):
    def test_stack_timing(self):
        r,h=check.sample(4903)
        index={tuple(v):j for j,v in enumerate(a.RULE.tolist())}
        true=[index[tuple(v)] for v in r]
        words=[*a.OPEN,[[24,0],[49,2],[28,4],[5,8],[48,16],[49,32],[48,64],[49,128]],
               [[0 if i==0 else 49,p] for i,p in enumerate(a.COVER)]+[[49,0],[49,0]]]
        for m in (1,2):
            replies=list(map(check.display(r,m,h),words))
            live=a.local(words,replies,m,Counter())
            self.assertTrue(all(live[i,j] for i,j in enumerate(true)))
            self.assertIsNone(a.local(words,replies,3-m,Counter()))
        cover=a.Z[:,a.COVER].sum(1)
        self.assertTrue(all((cover>0)&(cover<6)))

    def test_posterior(self):
        # Two sign choices at one row, plus a swap of two rows.
        source,_=check.sample(4982)
        ids={tuple(v):j for j,v in enumerate(a.RULE.tolist())}
        truth=[ids[tuple(v)] for v in source]
        alt=next(i for i in range(2,24) if source[i][:3]!=source[1][:3])
        live=np.zeros((24,1344),np.uint8)
        live[np.arange(24),truth]=1
        live[0,truth[0]^1]=1
        live[1,truth[alt]]=1
        live[alt,truth[1]]=1
        correct=[]
        for c in itertools.product(*(np.flatnonzero(v) for v in live)):
            if all(np.all(np.bincount(z,minlength=8)==3) for z in a.ROLE[list(c)].T):
                correct.append(c)
        work=Counter()
        dist,models,total=a.inference(live,work,10,20)
        self.assertEqual(sorted(map(tuple,models)),sorted(correct))
        self.assertAlmostEqual(math.exp(total),4.)
        self.assertEqual(dist[0,truth[0]],.5)
        _,models,_=a.inference(live,work,10,2)
        self.assertIsNone(models)
        self.assertEqual(work['count_aborted'],1)
        bad=live.copy()
        bad[alt]=0
        bad[alt,truth[1]]=1
        bad[1,truth[alt]]=0
        self.assertIsNone(a.inference(bad,Counter(),6,20))

    def test_fourier_and_measure(self):
        z=2*a.Z.astype(float)-1
        for j in range(0,1344,37):
            self.assertTrue(np.array_equal(z@z[j]/256,a.FOURIER@a.FOURIER[j]/4))
        self.assertAlmostEqual(a.STYLED,float(bound.styled()),places=13)
        self.assertAlmostEqual(a.INSTALL*a.STYLED,.56,places=13)
        self.assertEqual(bound.binomial_success(0),1)
        self.assertLess(bound.binomial_success(25),bound.binomial_success(24))

    def test_static_and_changed(self):
        for rules,m,h in [([7],0,1),(check.sample(209012)[0],1,0)]:
            result=check.trial(rules,m,h)
            self.assertTrue(result['caps']['32']['same'])
            self.assertEqual(result['work']['moves'],576)


if __name__=='__main__':
    unittest.main()
