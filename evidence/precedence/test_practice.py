import unittest,tempfile
from pathlib import Path
import numpy as np
from . import practice,forecast,train
from .records import measure


class Forecast(unittest.TestCase):
    def test_channel(self):
        for n in (5,18,23):
            for k in range(n+1):
                self.assertAlmostEqual(forecast.counts(n,k).sum(),1.)
        x=practice.orders(8,0,4)
        ab=practice.pairs(8,0,4)
        u=practice.probes(ab)
        y=practice.reply(8,0,x,0)
        z=practice.reply(8,0,u,1)
        f=forecast.likelihood(y,z)
        self.assertTrue((f>0).all())
        np.testing.assert_array_equal(f,forecast.likelihood(1-y,1-z))
        v=forecast.features(x,y,ab,20)
        np.testing.assert_array_equal(v,forecast.features(x[:],y,ab,20))
        order=np.random.default_rng(47).permutation(20)
        np.testing.assert_array_equal(v,forecast.features(order[x],y,order[ab],20))
        np.testing.assert_array_equal(v[0],forecast.features(x[:1],y[:1],ab[:1],20)[0])

    def test_grad(self):
        r=np.random.default_rng(1020)
        p=forecast.initialize(163)
        x=r.normal(size=(12,80))
        w=r.random((12,4))
        value,grad=forecast.lossgrad(x,w,p)
        for i in range(len(p)):
            t=p[i].flat[0]
            p[i].flat[0]=t+1.e-6
            a=forecast.lossgrad(x,w,p)[0]
            p[i].flat[0]=t-1.e-6
            b=forecast.lossgrad(x,w,p)[0]
            p[i].flat[0]=t
            self.assertAlmostEqual((a-b)/2.e-6,grad[i].flat[0],places=6)
        self.assertTrue(np.isfinite(value))

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            train.advance(822,100,path/'split')
            a=train.advance(822,200,path/'split')
            b=train.advance(822,200,path/'full')
            for m in train.MODES:
                for q,r in zip(a[m],b[m]):
                    self.assertEqual(train.signature(*q),train.signature(*r))
            self.assertNotEqual(train.signature(*a['shift'][0]),train.signature(*a['true'][0]))
