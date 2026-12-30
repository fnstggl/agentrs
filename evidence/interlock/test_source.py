import unittest
from . import host
from lab import interlock as model
import numpy as np


class World(unittest.TestCase):
    def test_collision_and_expression(self):
        for kind in ('latch','reset'):
            twin = []
            for side in (0,1):
                w = host.Device(0,kind,side)
                # Start sees only the last frame. A single earlier event
                # yields different outcomes even with all current inputs fixed.
                u,v = w.witness()
                self.assertEqual(u[-1],v[-1])
                self.assertNotEqual(w.answer(u),w.answer(v))
                g = w.reference()
                vm = model.Program.load(model.compile_vm(g))
                for x in [u,v]+w.test():
                    self.assertEqual(vm.run(x)[-1],w.answer(x))
                twin.append(w)
            self.assertEqual(twin[0].initial(),twin[1].initial())
            self.assertTrue(any(twin[0].answer(x)!=twin[1].answer(x) for x in twin[0].test()))

    def test_generic(self):
        words = host.offers(80,1)
        pool=model.all_programs()
        for i in range(0,len(pool),73):
            p=model.Program.load(model.compile_vm(pool[i]))
            self.assertEqual([p.run(x)[-1] for x in words],
                             model.simulate(pool[i:i+1],words)[0].tolist())
