import unittest
import numpy as np
from lab.joints import fit,LEVELS
from .forecast import Planner,posterior,prior,head_grid,design
from .design import fixed


class Direct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Planner()
        cls.x,cls.y = fixed('blind')[:16],[1,0,1,1]*4
        cls.pi = dict(late=[.01,.02,.01,.01,.44,.50,.01])
        cls.z = design(cls.model.tokens,cls.x)

    def compare(self,repeat):
        a,y,z = self.model,self.y,self.z
        w = posterior(z,y,prior('seeker',self.pi))
        ids = np.array([0,17,500,1100,1174,1793,2145,2146])
        h = head_grid(z,y)
        sim = a.sample(w,z,repeat)
        idx,levels,replies = sim
        delta,_,heads = a.changes(ids,z,y,h,sim,repeat)
        for j,i in enumerate(ids):
            old = fit(z[:,i],y)
            changes = []
            for k,world in enumerate(idx):
                future = z[:,i] if repeat else a.basis[a.sampling[k],i]
                new = fit(np.r_[z[:,i],future],y+replies[k].astype(int).tolist())
                np.testing.assert_allclose(heads[k,j],new,atol=1e-13)
                truth = LEVELS[levels[k],a.goals[:,world].astype(int)]
                bit = a.goals[:,i].astype(int)
                changes.append(np.mean((new[bit]-truth)**2-(old[bit]-truth)**2))
            self.assertAlmostEqual(delta[j],np.mean(changes),places=12)

    def test_repeated(self):
        self.compare(True)

    def test_basis(self):
        self.compare(False)

    def test_no_early_overrun(self):
        with self.assertRaises(ValueError):
            self.model.choose_plan(self.x+[[]],self.y+[0],self.pi,'plan')

    def test_control(self):
        a = self.model.choose_plan(self.x,self.y,self.pi,'plan')['info']
        b = self.model.choose_plan(self.x,self.y,self.pi,'future')['info']
        c = self.model.choose(self.x,self.y,self.pi,'live')[0]
        self.assertEqual(a['scenarios'],b['scenarios'])
        self.assertEqual(a['baseline'],c)
