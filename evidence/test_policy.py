import unittest
from dataclasses import replace
import numpy as np
from lab.policy import Margins,investigate,features,Buyer
from lab.forks import trials,visit
from lab.rollout import panel
from lab.cost import Meter
from lab.worlds.bench import Console,press,READ,STOP
from lab.worlds.pairs import twins
from lab.heads import model
from lab.run import episode,replay


class Values(unittest.TestCase):
    def test_information(self):
        a,b=twins(92,hidden=False)
        box=Console(a,2)
        v=box.reset()
        post,_=box.step(press(1))
        self.assertEqual(features(v,post,READ),features(v,replace(post,items=post.items[::-1]),READ))
        other=Console(b,2)
        self.assertEqual(v,other.reset())
        self.assertEqual(features(v,post,READ),features(v,other.step(press(1))[0],READ))
        est=Margins()
        est.fit([(features(v,post,READ),.5)]*40)
        g=investigate(est,v,post)
        self.assertEqual(set(g),set(v.legal))
        self.assertEqual(g[STOP],0.)
        y=replace(post,prices=post.prices[:6]+(530,20,0))
        self.assertAlmostEqual(investigate(est,v,y)[READ]-g[READ],-.5)

    def test_fork_real(self):
        w=model(22)
        est=Margins()
        box=panel(887,1,2)[0]
        before=box.reset()
        meter=Meter()
        rows=visit(box,Buyer(w,est),meter,np.random.default_rng(4),forced=press(2))
        self.assertEqual(box.observe(),before)
        self.assertEqual(len(rows),16)
        self.assertGreaterEqual(meter.bill().fits,18)
        self.assertEqual(episode(box,Buyer(w,est))['cases']>0,True)
        r=episode(box,Buyer(w,est))
        self.assertTrue(replay(r,Buyer(w,est)))
