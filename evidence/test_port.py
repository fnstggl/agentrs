import unittest
import numpy as np
import control_rig as rig
import control_power
from lab.port import FixturePort
from lab.isolate import Pipe
from lab.schema import dump


class PortTest(unittest.TestCase):
    def test_all_interventions(self):
        h=rig.build(128,907)
        for k in range(7):
            x,y=rig.intervene(h,np.full(128,k))
            for i in range(128):
                p=FixturePort(h,i)
                v=p.reset()
                self.assertEqual(v,p.observe())
                self.assertEqual([c[1][1:] for c in v.items],
                                 [tuple(q) for q in np.c_[h.visible.x[i],h.visible.y[i]].T])
                post,paid=p.step(v.legal[k])
                self.assertEqual(tuple(a[-1] for _,a in post.items),tuple(np.r_[x[i],y[i]]))
                self.assertEqual(paid,30*(k<6))
                with self.assertRaises(ValueError):p.step(v.legal[k])

    def test_separation(self):
        w=control_power.init(np.random.default_rng(5))
        h=rig.build(1,67)
        p=FixturePort(h,0)
        v=p.reset()
        with Pipe(w) as brain:
            self.assertTrue(brain.isolated)
            d,probs=brain.choose(v)
            d.check(v)
            np.testing.assert_allclose(probs,control_power.forward(w,h.visible)[0][0],atol=1e-14)
            post,paid=p.step(d.command)
            artifact=brain.export(post)
            p.commit(artifact)
            with self.assertRaises(ValueError):p.commit(artifact)
        self.assertNotIn('wire',dump(v))

    def test_invalid(self):
        h=rig.build(1,45)
        p=FixturePort(h,0)
        v=p.reset()
        with self.assertRaises(ValueError):p.step((5,()))
        with self.assertRaises(ValueError):p.commit([0]*64)
        p.step(v.legal[0])
        for bad in ([0]*63,[True]*64,[0.1]*64,{'code':'0'}):
            with self.assertRaises(ValueError):p.commit(bad)
