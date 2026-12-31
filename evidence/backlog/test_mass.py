import unittest
import tempfile
from pathlib import Path
import numpy as np
from . import mass,reweight,proposals,infer


class Weight(unittest.TestCase):
    def test_integral(self):
        rng=np.random.default_rng(25799)
        x=2*np.arange(16)[:,None]%28+rng.integers(2,size=(16,12))
        y=rng.choice([-1,1],x.shape)
        bank,weights,b=mass.calculate([x],[y],3)
        for j,rule in enumerate(proposals.rules(3)):
            d=infer.matrix(x,y,[list(rule),[1,2,3]],[2,1,1])
            score=0.
            for k in range(1,14):
                grid=[-2,2] if k==1 else [-2,-1,1,2]
                score+=np.log(np.mean([np.prod(1+q*d[:,k]*y.ravel()/10) for q in grid]))
            self.assertAlmostEqual(10*b[0,j,0],score,places=11)

    def test_likelihood(self):
        g=61240
        state=mass.start(g)
        data,info=reweight.examples(g,0,dict(stats=proposals.batch(g,0)[2]),state[:,0])
        a,blind,u=data
        rng=np.random.default_rng(33166)
        w=state[0,0]
        self.assertTrue((mass.forward(w,blind)[0]==-np.log(6.)).all())
        w[45]=rng.normal(size=mass.WIDTH)*.2
        loss,grad=mass.objective(w,a,u)
        p=np.exp(mass.forward(w,a)[0])
        self.assertAlmostEqual(loss,-np.log((p*np.exp(u)).sum(1)).mean())
        for v in rng.normal(size=(4,*w.shape)):
            hi=mass.objective(w+1e-6*v,a,u)[0]
            lo=mass.objective(w-1e-6*v,a,u)[0]
            self.assertAlmostEqual((hi-lo)/2e-6,(v*grad).sum(),places=7)

    def test_restart(self):
        g=62144
        logs=[dict(stats=proposals.batch(g,i)[2]) for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'part',Path(tmp)/'full'
            reweight.run(g,logs,1,a)
            one=reweight.run(g,logs,3,a)
            two=reweight.run(g,logs,3,b)
            self.assertEqual([r['new'] for r in one],[r['new'] for r in two])
            self.assertEqual([r['credit'] for r in one],[r['credit'] for r in two])
