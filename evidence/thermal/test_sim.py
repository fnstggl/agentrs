import unittest
import numpy as np
from lab.graph import Program
from . import host,sim
from .compile import build,encode


class Test(unittest.TestCase):
    def test_parity(self):
        for h in range(70111,70118):
            weights,cases=host.draw(h)
            x=host.stream(h,'sim',11,16)
            data=[[encode(a) for a in w] for w in x]
            g=[p for p,b in cases.values()]
            g+=sim.proposals(sim.BASE)[::47].tolist()
            output,cells=sim.forecast(g,weights,x,True)
            self.assertLessEqual(np.max(np.abs(cells)),6)
            for i,z in enumerate(g):
                direct=[host.clean(z,weights,w) for w in x]
                np.testing.assert_array_equal(output[i],direct)
                machine=Program.load(build(z,weights).dump())
                self.assertEqual(direct,[machine.run(w) for w in data])

    def test_channel(self):
        h=70100
        w,g=host.draw(h)
        x=host.public(h)[0]
        for noisy in (False,True):
            err=host.noise(h,noisy)
            a,b=[host.instrument(p,w,c,err) for p,c in list(g.values())[:2]]
            self.assertEqual(a(x[0]),b(x[0]))
        self.assertEqual(sim.losses(np.zeros((3,2,2)),True).tolist(),[0,0,0])
        self.assertTrue(np.all(sim.losses(np.full((4,3,8),3),True)>=1e6))

    def test_safety(self):
        x=np.zeros((8,8,8),int)
        w=[2]*8
        for graphs in (np.zeros((1,8,2),int),np.full((2,8,3),8),np.full((1,8,3),256)):
            with self.assertRaises(ValueError):
                sim.forecast(graphs,w,x)
        with self.assertRaises(ValueError):
            sim.forecast([sim.BASE],w,x+2)

    def test_complete(self):
        p=sim.proposals(sim.BASE)
        for g,i in zip(p,sim.DEST):
            self.assertNotIn(i,g[i,:2])
            self.assertNotEqual(*g[i,:2])
            self.assertEqual(int((g!=sim.BASE).any(1).sum()),1)
        self.assertEqual(len(set(map(bytes,p))),672)


if __name__=='__main__':
    unittest.main()
