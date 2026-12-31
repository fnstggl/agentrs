import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from . import train,practice_port,judgment as j


class Train(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=train.batch(887,101,6)

    def test_pairwise_loss(self):
        r=np.random.default_rng(331)
        for _ in range(9):
            p=r.random(9)
            p/=sum(p)
            z=r.integers(2,size=9)
            v=r.normal()
            y=int(r.integers(2))
            actual=(z==y).astype(float)
            pred=(2*z-1)*v*.5
            d=pred-actual
            full=np.sum(p[:,None]*p*(d[:,None]-d)**2)
            w=p@z
            self.assertAlmostEqual(full,2*w*(1-w)*(v-(2*y-1))**2)

    def test_fit(self):
        v=self.data
        s=train.apply(j.initial(),v)
        weights=j.model(s)
        for i,t in enumerate(weights[:2]):
            z=s[i]
            grad=z[:,:j.WIDTH]@t-z[:,j.WIDTH]+j.RIDGE*max(1.,z[0,0])*t
            self.assertLess(np.max(abs(grad)),1.e-9)
        self.assertFalse(np.array_equal(weights[0],weights[1]))

    def test_prices(self):
        a=practice_port.meters(91,5,4)
        x,u,_=train.design(91,5,4)
        self.assertRaises(ValueError,a,u)
        a(x)
        a(u)
        self.assertRaises(ValueError,a,u)
        self.assertEqual(self.data['tag']['moves'],448*6)

    def test_future_and_reordering(self):
        v=self.data
        x,u,_=train.design(887,101,6)
        y=practice_port.meters(887,101,6)(x)
        f=v['f']
        for order in ([5],[5,4,3,2,1,0]):
            p,s=[],[]
            for idx in order:
                row=j.proposals(x[idx].tolist(),y[idx].tolist(),u[idx],True)
                p.append(row[2])
                s.append(row[3])
            a=j.features(x[order],y[order],u[order],np.stack(p),np.asarray(s))
            self.assertTrue(np.allclose(f[order],a[0],atol=1.e-13,rtol=0))
        self.assertNotEqual(train.apply(j.initial(),v).tobytes(),
                            train.apply(j.initial(),dict(v,outcome=1-v['outcome'])).tobytes())

    def test_resume(self):
        # Run a small independent replica through an interruption after the
        # validation batch. Model state after the same update must be bit exact.
        with TemporaryDirectory() as temp:
            root=Path(temp)
            old=train.batch
            def small(h,b):
                return old(h+332,b,4)
            with patch.object(train,'batch',small),patch.object(train,'N',4),patch.object(
                    train,'path',lambda name:root/(name+'.json.gz')):
                with patch.object(train,'CACHE',root/'one'):
                    train.run(0,0)
                    train.run(0,1)
                    a=train.load(0,1)
                    self.assertTrue((train.checkpoint(0,0).parent/'replay-0.json').exists())
                with patch.object(train,'CACHE',root/'two'):
                    train.run(0,1)
                    b=train.load(0,1)
            self.assertEqual(a.tobytes(),b.tobytes())
