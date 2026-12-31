"""Cross arbitrary local equations with the real D01 emitter on constructed inputs."""
import numpy as np
import unittest
from lab.allot_rule import grammar,truth,emit,grid
from lab.allot import execute
from .discover import simulate


class Equations(unittest.TestCase):
    def test_equivalence(self):
        self.assertEqual(len({truth(r) for r in grammar()}),len(grammar()))
        self.assertEqual(len(grammar()),150)

    def test_literal(self):
        rng = np.random.default_rng(892)
        x = [[rng.integers(256,size=int(j)).tolist() for j in pair]
             for pair in rng.integers(0,7,(31,2))]+[[[],[]]]
        w = rng.integers(-64,65,(2,8))
        mask = np.zeros((len(x),8,6),np.uint8)
        active = np.zeros((len(x),6),np.uint8)
        for i,row in enumerate(x):
            left,right = [(((np.array(c,dtype=int)[:,None]>>np.arange(8))%2)*2-1)@v
                          for v,c in zip(w,row)]
            mask[i,:len(left),:len(right)] = left[:,None]<=right
            active[i,:len(right)] = 1
        data = simulate(mask,active,grammar())
        for i,r in enumerate(grammar()):
            p = emit(r,w.tolist())
            self.assertLessEqual(len(p.ops),256)
            np.testing.assert_array_equal(data[:,i],execute(p.dump(),x))
            if i%17==0:
                self.assertEqual(data[0,i],grid(r,mask[0,:,:len(x[0][1])]))

    def test_reject(self):
        with self.assertRaises(ValueError):
            emit((1,2,3,4,0),[[1]*8]*2)
