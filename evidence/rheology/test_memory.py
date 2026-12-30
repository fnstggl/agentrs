"""Physical ambiguity, realizability, anti-leakage and the single-load sentinel."""
import unittest
from itertools import product
import numpy as np
from lab.graph import Program
from .host import system,reading,anchors,goals


class DeviceTests(unittest.TestCase):
    def test_same_virgin_and_unloading_need_not_imply_pressure_equivalence(self):
        a=[(0,1,4,1),(0,3,4,1)],0
        b=[(0,1,6,1),(0,3,2,1)],0
        self.assertTrue(all(reading(a,w)==reading(b,w)
                         for x in range(1,17) for w in ([[x,1]],[[16,1],[16-x,1]])))
        self.assertTrue(any(reading(a,[[x,1],[y,2]])!=reading(b,[[x,1],[y,2]])
                         for x in range(17) for y in range(x)))

    def test_single_load_marginals(self):
        # Unit-play component = virgin response to maximum minus wiped loop drops.
        from .sentinel import rebuild
        for h in range(4):
            parts,_=system(h,'slide')
            def query(word):
                y=np.zeros(len(parts),int)
                for x in word:
                    for j,(_,a,b,_) in enumerate(parts):
                        y[j]=min(x+b,max(x-a,y[j]))
                return int(y@np.array([w for _,_,_,w in parts]))
            fit=rebuild(query)
            self.assertTrue(all(fit(w)==query(w) for w in product((0,4,9,16),repeat=5)))

    def test_initial_collision(self):
        for kind in ('snap','slide'):
            d=system(0,kind)
            self.assertEqual([reading(d,w) for w in anchors()],[0,1000])
            # Reset and unloading agree on last x,p.
            self.assertTrue(any(abs(reading(d,[[x,1]])-reading(d,[[24,1],[x,1]]))>40
                                for x in range(1,24)))

    def test_compiler(self):
        from lab.path_memory import dictionary,encode,design,compile_graph
        words=goals(9)[:4]
        matrix=design(words)
        self.assertEqual(matrix.shape,(4,569))
        for i in range(569):
            vm=Program.load(compile_graph([(i,1.)]))
            scale=vm.run(encode(anchors()[1]))[-1]
            self.assertGreater(scale,0)
            np.testing.assert_allclose([vm.run(encode(w))[-1]/scale for w in words],matrix[:,i])
        self.assertEqual(len(set(dictionary())),569)
