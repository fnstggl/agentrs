from pathlib import Path
import tempfile
import unittest
import numpy as np
from . import binding as b,retune,practice,proposals,infer


class TestBinding(unittest.TestCase):
    def test_exact(self):
        x,y,more=practice.begin(73524,3)
        u,v=more()
        d=b.design(u[:1],v[:1])
        for m in (2,3):
            bank=proposals.offer(x[:1],y[:1],m)
            z=b.evidence(x[:1],y[:1],bank,m)
            for j,a in enumerate(proposals.rules(m)):
                w=[list(a)+[0]*(3-m),[1,2,3 if m==3 else 0]]
                c=[2,1,m-2]
                if m==2:
                    np.testing.assert_array_equal(infer.matrix(u[0],v[0],w,c)[:,1:],d[0,j])
                design=infer.matrix(x[0],y[0],w,c)
                for k in range(1,14):
                    vals=np.tile(bank[0,j,:14],(4,1))
                    vals[:,k]=b.CHOICES
                    p=np.prod(1+.1*(vals@design.T)*y[0].ravel(),axis=1)
                    if k==1:
                        p[1:3]=0
                    np.testing.assert_allclose(p/p.sum(),z[0,j,k-1,:4],atol=2e-13)

    def test_gradient(self):
        x,y,more=practice.begin(8421,4)
        z=b.evidence(x,y,proposals.offer(x,y,2),2)
        w=b.start(234)[0,0]
        u,v=more()
        d=b.design(u,v)
        a=v.reshape(100,1,96)
        np.testing.assert_array_equal(b.forward(w,z)[0],b.average(z))
        r=np.random.default_rng(12897)
        w[9]=r.normal(size=b.WIDTH)*.1
        np.testing.assert_allclose(b.forward(w,z)[0],-b.forward(w,b.flip(z))[0],atol=1e-14)
        val,g=b.objective(w,z,d,a)
        for h in r.normal(size=(3,*b.SHAPE)):
            diff=b.objective(w+1e-6*h,z,d,a)[0]-b.objective(w-1e-6*h,z,d,a)[0]
            self.assertAlmostEqual((g*h).sum(),diff/2e-6,places=8)

    def test_interrupt(self):
        with tempfile.TemporaryDirectory() as root:
            g=65428
            logs=[dict(stats=proposals.batch(g,i)[2]) for i in range(3)]
            p,q=Path(root)/'one',Path(root)/'two'
            retune.run(g,logs,1,p)
            first=retune.run(g,logs,3,p)
            second=retune.run(g,logs,3,q)
            self.assertEqual([v['new']for v in first],[v['new']for v in second])
            logs[2]['stats']['feedback']='different'
            with self.assertRaises(ValueError):
                retune.run(g,logs,3,p)
