"""Compare minimum distances with full Cartesian enumeration."""
import unittest
from itertools import product
import numpy as np
from lab.paired_edits import signals,SHORT,evaluate,execute,WIRES
from .distance import shortest


class Distance(unittest.TestCase):
    def exhaustive(self,v,p,y):
        n = len(v)
        rows = np.array([list(a)+[-1,-1] for a in product(range(n),repeat=4)])
        candidates = shortest(v,y,p)
        distance = np.array([(v!=v[i]).any((1,2)) for i in p[:4]])
        cost = distance[np.arange(4),rows[:,:4]].sum(1)
        for wires,result in zip(WIRES,candidates['witness']):
            rows[:,4:] = wires
            mask = evaluate(v,y,rows).min(1)==0
            if not mask.any():
                self.assertIsNone(result)
            else:
                self.assertEqual(result['cost'],int(cost[mask].min()))
                z = execute(v,np.array([result['edit']]))[0]
                np.testing.assert_array_equal(result['sign']*z,y)

    def test_all(self):
        rng = np.random.default_rng(15496350)
        v = signals(rng.integers(-3,4,size=(5,8,6)),SHORT)[:6]
        for j,w in enumerate(WIRES):
            goal = np.array([*rng.integers(len(v),size=4),*w])
            parent = np.array([*rng.integers(len(v),size=4),-1,2]).tolist()
            y = execute(v,goal[None,:])[0]
            self.exhaustive(v,parent,y if j%2==0 else -y)

    def test_duplicate_signals(self):
        v = np.array([[[0]*8],[[9]*8],[[-9]*8],[[-9]*8],[[9,-9]*4]],dtype=np.int16)
        for w in WIRES:
            y = execute(v,np.array([[0,1,0,3,*w]]))[0]
            self.exhaustive(v,[4,1,2,3,1,0],y)
        self.exhaustive(v,[3,2,3,2,0,0],np.zeros((1,8),dtype=int))
        self.exhaustive(v,[0,1,2,3,1,0],np.full((1,8),55))

    def test_bitset_boundaries(self):
        rng = np.random.default_rng(15596350)
        v = rng.integers(-9,10,size=(3075,3,8),dtype=np.int16)
        for n in (63,64,65,128,3075):
            p = [n-2,2,n-1,1,0,2]
            y = execute(v,np.array([p]))[0]
            result = shortest(v[:n],-y,p)
            j = WIRES.tolist().index([0,2])
            self.assertEqual(result['witness'][j]['cost'],0)
            self.assertEqual(result['witness'][j]['edit'],p)
