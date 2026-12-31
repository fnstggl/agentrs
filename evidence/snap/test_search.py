import unittest
import numpy as np
from . import search,grade,buy,host,active
from .records import RULES
from .compile import emit


class Search(unittest.TestCase):
    def test_rollout(self):
        x=np.random.default_rng(33).integers(256,size=(151,12))
        for k in RULES:
            s=host.device(288,k)[0]
            a=search.pack(s)
            self.assertEqual(s,search.unpack(a))
            self.assertTrue(np.array_equal(search.simulate([a],x)[0],grade.bits(emit(s)['raw'],x)))

    def test_constrained(self):
        from itertools import combinations
        colors=np.array([[int(j in v)for j in range(8)]for v in combinations(range(1,8),4)])
        for k in RULES:
            t=buy.unit(2100000+712,k,'local')
            x,y=t['x'],t['y']
            bank,loss,w=search.pool(x,y,3,120,force=True)
            self.assertEqual(w['cases'],720)
            self.assertEqual(search.unpack(bank[0]),search.simple(x,y,'divider')[0])
            for row,u in zip(bank[1:],loss[1:]):
                self.assertEqual(row[10:].sum(),4)
                repeated=np.tile(row,(35,1))
                repeated[:,10:]=colors
                err=(search.simulate(repeated,x)!=y).sum((1,2))
                self.assertEqual(min(err.min(),128-err.max()),u)

    def test_future(self):
        t=buy.unit(2100000+389,'Nearest','cover')
        x,y=t['x'],t['y']
        before=active.choose(x[:12],y[:12])
        y[12][1]^=1
        self.assertEqual(before,active.choose(x[:12],y[:12]))
        self.assertEqual(4,len(before[1]['forecast']))

    def test_duplicate(self):
        t=buy.unit(2100000+442,'Capture','plain')
        x,y=t['x'],t['y']
        a,z,_=search.pool(x,y,6,100,force=True)
        i,f,r=search.posterior(a,z,x,y)
        v,g,s=search.posterior(np.vstack([a]*97),np.tile(z,97),x,y)
        for p,q in ((i,v),(f,g),(r,s)):
            self.assertTrue(np.array_equal(p,q))

    def test_fixed_stream(self):
        t=buy.unit(2100445,'Capture','plain')
        # One candidate per chain exposes every position on the matched stream.
        x,y=t['x'],t['y']
        v=np.zeros((32,4),int).tolist()
        def bank(y):
            a,_,_=search.pool(x,y,8,1,2,13827,True)
            return a[1:,2:10]
        self.assertTrue(np.array_equal(bank(y),bank(v)))
        w=[search.pool(x,u,12,128,2,13827,True)[2]for u in (y,v)]
        self.assertEqual(w[0]['sites'],w[1]['sites'])

    def test_invalid(self):
        a=np.zeros((1,18),'i4')
        a[0,5]=256
        self.assertRaises(ValueError,search.simulate,a,[[1]])
        self.assertRaises(ValueError,search.simulate,a[0],[[1]])
        self.assertRaises(ValueError,search.simulate,a,[[256]])
