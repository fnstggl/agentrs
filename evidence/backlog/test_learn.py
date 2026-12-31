import unittest
from pathlib import Path
import tempfile
import numpy as np
from . import learn,practice,proposals,train,infer,grade
from .compile import emit


class Trial(unittest.TestCase):
    def test_proposals(self):
        x,y,more=practice.begin(18429,0)
        u,v=more()
        for width in [2,3]:
            options=proposals.offer(x[:2],y[:2],width)
            if width==2:
                credit=proposals.reward(u[:2],v[:2],options)
            for i,row in enumerate(options):
                for j,denial in enumerate(proposals.rules(width)):
                    weights=row[j,:14].astype(int).tolist()
                    w=[list(denial)+[0]*(3-width),[1,2,3 if width==3 else 0]]
                    read=[2,1,int(width==3)]
                    m=infer.matrix(x[i],y[i],w,read).astype(float)
                    a=m[:,1:]
                    r=np.linalg.solve(a.T@a+np.diag([25]+[40]*12),10*a.T@y[i].ravel())
                    s=np.clip(np.sign(r)*np.floor(abs(r)+.5),-2,2).astype(int)
                    self.assertEqual(weights,[0]+s.tolist())
                    raw=emit([-1,weights,w,read])['raw']
                    f=grade.predict(raw,x[i],y[i])
                    np.testing.assert_array_equal(f.ravel(),m@weights)
                    h=row[j,32]
                    ll=np.log1p(f*y[i]*h/10).mean()
                    self.assertAlmostEqual(ll,row[j,14],places=13)
                    if width==2:
                        q=grade.predict(raw,u[i],v[i])
                        self.assertAlmostEqual(credit[i,j],np.log1p(q*v[i]*h/10).mean(),places=13)

    def test_gradient_and_blind(self):
        z,y,_=proposals.batch(40337,0)
        a=learn.features(z)
        w=learn.initial(773)
        co,grad=learn.objective(w,a,y)
        self.assertGreater(co,0)
        for d in np.random.default_rng(300).normal(size=(4,*w.shape)):
            lo=learn.objective(w-1e-6*d,a,y)[0]
            hi=learn.objective(w+1e-6*d,a,y)[0]
            self.assertAlmostEqual((hi-lo)/2e-6,np.sum(grad*d),places=6)
        p=learn.predict(w,z,True)
        z[...,:13]+=4.27
        np.testing.assert_array_equal(p,learn.predict(w,z,True))

    def test_interruption(self):
        with tempfile.TemporaryDirectory() as path:
            a=Path(path)/'partial'
            b=Path(path)/'straight'
            i=31851
            train.train(i,blocks=1,root=a)
            resumed=train.train(i,blocks=3,root=a)
            clean=train.train(i,blocks=3,root=b)
            self.assertEqual([v['report'] for v in resumed],[v['report'] for v in clean])
            self.assertEqual(train.load(i,3,a).tobytes(),train.load(i,3,b).tobytes())
            self.assertEqual(resumed,train.train(i,blocks=3,root=a))
            p=a/str(i)/'1.state'
            p.write_bytes(bytes(p.stat().st_size))
            with self.assertRaises(ValueError):
                train.train(i,blocks=3,root=a)
