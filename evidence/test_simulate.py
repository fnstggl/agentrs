import unittest
from unittest.mock import patch
import numpy as np
from lab.simulate import branch,Model
from lab.worlds.bench import Console,World,press,READ,STOP
from lab.rollout import collect,panel
from lab.cost import Meter
from lab.heads import model


class Toy:
    def __init__(self):
        self.draws=0
    def draw(self,rng):
        self.draws+=1
        return int(rng.integers(2))
    def outcomes(self,state,action,latent):
        # Each outcome is probability, next latent observation state, paid price.
        p=.25 if latent==0 else .75
        return [(p,state+1,.1),(1-p,state,.1)]
    def value(self,state,latent):
        return float(state==2)


class Sim(unittest.TestCase):
    def test_latent(self):
        rng=np.random.default_rng(74)
        t=Toy()
        m=Meter()
        values=[]
        for i in range(32):
            out=branch(t,0,['a','a'],m,rng,cap=96)
            self.assertEqual(len(out.leaves),4)
            self.assertAlmostEqual(sum(p for p,*_ in out.leaves),1.)
            p=.25 if out.latent==0 else .75
            self.assertAlmostEqual(out.net,p*p-.2)
            values.append(out.net)
        self.assertEqual(t.draws,32)
        self.assertEqual(len(set(values)),2)
        self.assertEqual(m.bill().simulations,96)
        self.assertEqual(m.bill().steps,0)
        with self.assertRaises(ValueError):branch(t,0,['a'],m,rng,cap=96)

    def test_learned(self):
        w=model(341)
        rng=np.random.default_rng(8721)
        m=Meter()
        trace=collect(w,panel(9401,128,2),m,rng,True)
        learner=Model(w)
        before=w['out0'].copy()
        learner.fit(trace,m,epochs=10)
        self.assertFalse(np.array_equal(before,learner.w['out0']))
        np.testing.assert_array_equal(w['out0'],before)
        actual=m.bill().steps
        v=Console(World(),2).reset()
        with patch.object(Console,'step',side_effect=AssertionError):
            s=learner.start(v)
            out=branch(learner,s,[press(2),READ],m,rng,cap=64)
            self.assertEqual(len(out.leaves),2)
            self.assertAlmostEqual(sum(q[0] for q in out.leaves),1.)
            self.assertTrue(-.036<=out.net<=.966)
            self.assertEqual(out.leaves[0][1].view.items[2][1][-1],1)
            self.assertEqual(out.leaves[0][1].view.items[6][1][-1],0)
            self.assertEqual(out.leaves[1][1].view.items[6][1][-1],1)
            self.assertEqual(m.bill().simulations,2)
            self.assertEqual(m.bill().steps,actual)
