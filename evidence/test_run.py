import unittest
import numpy as np
from lab.run import episode, replay, fit, proof
from lab.isolate import Pipe
from lab.cost import Meter
from lab.port import FixturePort
from lab.schema import load,Step,Decision
import control_power
import control_rig as rig


class Run(unittest.TestCase):
    def test_frozen(self):
        m=Meter()
        w=fit(10,m)
        h=rig.build(12,9057)
        prob=control_power.forward(w,h.visible)[0]
        a=prob.argmax(1)
        hit=rig.assess(h,a)[1]
        seen=[]
        with Pipe(w) as brain:
            for j in range(12):
                port=FixturePort(h,j)
                r=episode(port,brain,emit=seen.append)
                self.assertEqual(r['quality'],hit[j])
                row=load(r['steps'][0],Step)
                self.assertEqual(row.pre.legal.index(row.decision.command),a[j])
                self.assertEqual(row.decision,load(seen[-1]['prediction'],Decision))
                np.testing.assert_allclose(prob[j],seen[-1]['prob'],atol=1e-14)
                replay(r,brain)
        self.assertEqual(m.bill().updates,1000)
        r['counters']['traffic']+=1
        with Pipe(w) as brain:
            with self.assertRaises(ValueError):replay(r,brain)
        r['counters']['traffic']-=1
        r['table'][0]^=1
        with self.assertRaises(ValueError):
            with Pipe(w) as brain:replay(r,brain)

    def test_meter(self):
        r=proof()
        self.assertTrue(r['replayed'])
        self.assertEqual(r['bill']['fits'],32000+10*512+2)
        self.assertEqual(r['bill']['fees'],30*r['bill']['readings'])
        self.assertEqual(r['bill']['replays'],5*512+1)
        self.assertEqual(r['bill']['updates'],1000)
        self.assertGreater(r['bill']['cpu_ns'],0)
