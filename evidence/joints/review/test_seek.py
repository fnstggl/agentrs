"""One-step Bayes checks and chronology integrity tests on a synthetic prefix."""
import numpy as np
import unittest
if __package__:
    from . import seek_choices as c, seek_rates as diagnostic
else:
    import seek_choices as c, seek_rates as diagnostic
m,s=c.m,c.s


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.menu=m.Menu()
        cls.prob=m.priors({'late':[.01,.02,.03,.04,.4,.48,.02],
                           'uniform':[1/7]*7,'late_shuffled':[.06,.02,.35,.35,.02,.1,.1]})

    def test_conditional(self):
        # Directly compute E[Var(Z|new reply)] on both possible branches.
        for buys,y in (([0,1,41,6,83,6],[0,1,0,1,1,0]),([0,1],[1,1])):
            z=self.menu.bits[buys]
            p,gain,now=m.forecast(self.menu,self.prob,m.sufficient(z,y))
            for i in (0,1,7,193,550):
                rows=self.menu.bits[buys+[i]]
                values=[m.terminal(self.menu,self.prob,m.sufficient(rows,y+[u]))[1]
                        for u in (0,1)]
                after=p[:,i]*values[1]+(1-p[:,i])*values[0]
                self.assertTrue(np.allclose(now-after,gain[:,i],atol=1e-13,rtol=0))

    def test_unlabelled(self):
        p,gain,risk=m.forecast(self.menu,self.prob,(0,0,np.zeros(m.M,dtype=int)))
        # With a fair first sign all replies are marginally uninformative
        # about clean basis bits. Calibration can still change later values.
        self.assertLess(np.abs(p-.5).max(),1e-13)
        self.assertLess(abs(gain).max(),1e-24)
        self.assertTrue((risk>0).all())
        self.assertEqual(self.menu.words[:2],s.START)
        self.assertEqual(self.menu.info['initial'],912)
        self.assertEqual(self.menu.size,556)

    def test_calibration(self):
        buys,y=[0,1,11,12,34],[0,0,0,1,0]
        z=self.menu.bits[buys].astype(int)
        r=np.asarray(s.HEADS,float)/20
        hazard=r.T[z]
        w=self.prob[0,m.INDEX,None]*np.where(np.array(y)[:,None,None],hazard,1-hazard).prod(0)
        w/=w.sum()
        p,gain,risk=diagnostic.calibration(self.menu,self.prob[0],m.sufficient(z,y))
        def loss(v):
            f=v.sum(axis=0)/v.sum()
            return f@np.mean((r-f@r)**2,axis=1)
        self.assertAlmostEqual(risk,loss(w))
        for choice in (0,7,13,215,500):
            mask=self.menu.bits[choice].astype(int)
            plus=w*r.T[mask]
            self.assertAlmostEqual(p[choice],plus.sum())
            expect=plus.sum()*loss(plus)+(1-plus.sum())*loss(w-plus)
            self.assertAlmostEqual(gain[choice],risk-expect)

    def test_conditional_symmetry(self):
        z=self.menu.bits[[0,1,2,100,455,3]]
        y=np.array([0,1,1,0,1,0])
        p,u,r=m.forecast(self.menu,self.prob,m.sufficient(z,y))
        p2,u2,r2=m.forecast(self.menu,self.prob,m.sufficient(z,1-y))
        self.assertLess(np.max(abs(p+p2-1)),1e-13)
        self.assertLess(np.max(abs(u-u2)),1e-13)
        self.assertLess(np.max(abs(r-r2)),1e-13)


if __name__=='__main__':
    unittest.main()
