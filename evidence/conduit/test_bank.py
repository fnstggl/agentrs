import unittest
import numpy as np
from . import bank,guide
from .review.design import solve_counted
from .effects import init
from .buy import collect
from .host import response


class Conditional(unittest.TestCase):
    def test_fit(self):
        t=collect([1,list(range(30))],1,'density',555)
        x,y=t['x'][:16],t['y'][:16]
        for k in ('free','block','long'):
            g=bank.generate(x,y,k)
            m,s,a=guide.affinity(x,y,init(7))
            v=bank.score(g['offers'],m,s,a)
            spec,w=bank.pick(x,y,g,init(7),'guided')
            self.assertEqual(w['error'],min(g['errors']))
            for i in (0,1,w['index'],len(v)-1):
                p=g['offers'][i]
                self.assertAlmostEqual(v[i],guide.feature(p,m,s,a))
                self.assertEqual(g['errors'][i],int(np.sum(response([m,p],1,x)!=y)))
            self.assertEqual(w['index'],min(range(len(v)),key=lambda i:(g['errors'][i],-v[i])))
        a,b=solve_counted(x,y)
        self.assertEqual(a,bank.pick(x,y,g,None,'center')[0])
        for key in ['errors','evals','negatives','restarts','accepted','proved']:
            self.assertEqual(g['work'][key],b[key])

    def test_no_change(self):
        t=collect([0,[21]],1,'uniform',33)
        for kind in ('free','block','long'):
            b=bank.generate(t['x'],t['y'],kind)
            self.assertEqual(b['mode'],0)
            self.assertEqual(b['offers'],[[21]])
