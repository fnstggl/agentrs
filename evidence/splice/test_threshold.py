"""Threshold optimization and a minimal post-lock anti-monotonicity witness."""
import unittest
from itertools import product
import numpy as np
from .threshold import optimize,support,TABLES,DECODER,answers,choose
from .obscured import draw,artifact,refit


class Threshold(unittest.TestCase):
    def test_objective(self):
        rng=np.random.default_rng(812)
        for n in range(1,7):
            bits=list(product((0,1),repeat=n))
            rng.shuffle(bits)
            weights=rng.integers(-13,14,size=(len(bits),64))
            x=np.array([sum(b<<j for j,b in enumerate(q)) for q in bits])
            got=optimize(n,x,weights)
            best=np.zeros(64,int)
            for q in product((0,1),repeat=n):
                z=np.array(bits)@q
                for cut in range(sum(q)+2):
                    best=np.maximum(best,weights[z>=cut].sum(0))
            np.testing.assert_array_equal(best,got[0])

    def test_antitone(self):
        _,rows,goals=draw('test-pair','iid3',12)
        ids,dec=support(rows[:16])
        self.assertEqual(ids.tolist(),[7868,7922,11494,12223])
        public=[w for w,y in rows[16:]]
        later=answers(ids,dec,public)
        q=answers(ids,dec,goals)
        self.assertTrue(np.all(later[1]<=later[0]))
        self.assertEqual(np.flatnonzero(later[1]!=later[0]).tolist(),[8])
        self.assertEqual(np.count_nonzero(q[1]>q[0]),6)
        self.assertEqual((int(q[1,36]),int(q[0,36])),(1,0))
        for i in (0,1):
            paid=rows[:16]+list(zip(public,later[i].tolist(),strict=True))
            t,label=support(paid)
            self.assertEqual(len(t),2)
            for ix in choose(paid,t,label):
                out=refit(artifact(TABLES[ix].tolist()),paid,goals)
                self.assertEqual(out,q[i].tolist())
        r,p=np.unique(later@(1<<np.arange(16)),return_inverse=True)
        m=np.zeros((len(r),64),int)
        np.add.at(m,p,2*q-1)
        score=int((q==0).sum()+optimize(16,r,m)[0].sum())
        self.assertEqual(score,244)

    def test_limits(self):
        for a in (np.array([0.,1.]),np.array([0,-1]),np.array([0,5])):
            with self.assertRaises(ValueError):
                optimize(2,a,np.zeros((2,64),int))
