import unittest
import numpy as np
import control_power
from dataclasses import replace
from lab.privacy import audit
from lab.isolate import Pipe
from lab.split import Manifest
from lab.cost import Meter,reconcile
from lab.schema import Bill


class Boundary(unittest.TestCase):
    def test_opposite(self):
        w=control_power.init(np.random.default_rng(35))
        with Pipe(w) as p:
            self.assertEqual(audit(p),128)
            with self.assertRaises(ValueError):audit(p,leak=True)

    def test_failed_work(self):
        m=Meter()
        m.add("training",updates=1,calls=2,steps=4,readings=2,fees=60)
        m.add("deployment",replays=1,simulations=3,proposals=1,rejected=1,calls=1,stored=180)
        m.add("judging",fits=1,traffic=233,peak_kib=2)
        b=m.bill()
        self.assertEqual(b,Bill(steps=4,fees=60,updates=1,readings=2,replays=1,simulations=3,
                                 proposals=1,rejected=1,calls=3,stored=180,traffic=233,fits=1,peak_kib=2))
        reconcile(m.rows,b)
        with self.assertRaises(ValueError):reconcile(m.rows[1:],b)
        with self.assertRaises(ValueError):m.add("training",steps=-1)

    def test_split(self):
        a=Manifest.make("practice","train","def generate(x): return x+1",b"one",b"p",100)
        b=Manifest.make("trial","dev","def project(y): return y*2",b"two",b"d",200)
        Manifest.check([a,b])
        ren=Manifest.make("renamed","dev","def f(y):\n return y + 1 # copy",b"new",b"p2",300)
        for other in (ren,replace(b,source=a.source),replace(b,truth=a.truth),
                      replace(b,seed=a.seed),replace(b,appearance=a.appearance)):
            with self.assertRaises(ValueError):Manifest.check([a,other])
        with self.assertRaises(ValueError):Manifest.check([replace(b,split="confirm")])
