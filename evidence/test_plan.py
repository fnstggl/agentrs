import unittest
import numpy as np
from lab.plan import ordinary,Codebook,Forecasts
from lab.cost import Meter
from lab.oracle import plan
from lab.bounds import wiring
from lab.worlds.pairs import twins
from lab.worlds.coupled import actuators
from lab.worlds.exceptions import mixed
from lab.worlds.bench import STOP,Console
from lab.simulate import Model
from lab.heads import model
from lab.rollout import panel,collect


class Search(unittest.TestCase):
    def test_over_exact(self):
        for worlds in [twins(78),twins(3,locked=True),actuators(9),tuple(wiring()),tuple(mixed(13))]:
            for horizon in range(1,4):
                true,options=plan(worlds,horizon)
                m=Meter()
                result=ordinary(Codebook(worlds),m,beam=8,horizon=horizon,cap=20000)
                self.assertAlmostEqual(true,result.value)
                self.assertEqual(options,result.best)
                self.assertGreater(m.bill().simulations,0)
                self.assertLessEqual(m.bill().simulations,20000)
                self.assertEqual(m.bill().steps,0)

    def test_bounded(self):
        ws=twins(12)
        search=Codebook(ws)
        m=Meter()
        with self.assertRaises(ValueError):ordinary(search,m,cap=2)
        self.assertEqual(m.bill().simulations,2)
        small=ordinary(search,Meter(),beam=1,horizon=2)
        self.assertGreaterEqual(small.value,.5)
        with self.assertRaises(ValueError):Codebook([ws[0],twins(8)[0]])

    def test_simulated(self):
        w=model(84)
        m=Meter()
        rng=np.random.default_rng(902)
        t=collect(w,panel(501,96,2),m,rng,True)
        sim=Model(w).fit(t,m)
        v=Console(twins(392)[0],2).reset()
        search=Forecasts(sim,v,rng,count=3)
        acts=m.bill().steps
        r=ordinary(search,m,beam=3,horizon=2,cap=2000)
        self.assertTrue(r.best and r.best<=set(v.legal))
        self.assertTrue(0<=r.value<=1)
        self.assertEqual(m.bill().steps,acts)


    def test_marginal(self):
        from lab.plan import marginal
        from lab.worlds.bench import READ
        from dataclasses import replace
        for i in range(32):
            ws=twins(i,hidden=False)
            first=marginal(Console(ws[0],2).reset())
            self.assertIn(first,plan(ws,2)[1])
            b=Console(ws[0],2)
            b.reset()
            self.assertEqual(marginal(b.step(first)[0]),READ)
            self.assertEqual(marginal(Console(replace(ws[0],fees=(5,510,20)),2).reset()),STOP)
