import itertools
import numpy as np
import unittest
from .network import counts, FLOOR
from .practice import example
from .exception import episode
from .smooth import soft
from .interface import OPEN


def enumeration(x,y):
    result = np.zeros((13,13,6))
    total = 0.
    for appeal in (False,True):
        accum = np.zeros_like(result)
        weight = 1.
        for w,display in zip(x,y,strict=True):
            paths = []
            for seq in itertools.product((0,1),repeat=8):
                density = 1.
                leaders = []
                leader = before = w[0]
                for c,h,bit in zip(w[1:],seq,display,strict=True):
                    leaders.append(leader)
                    targets = {leader,before} if appeal else {leader}
                    if c==0 or c==leader:
                        p = 0.
                    elif 0 in targets:
                        p = 1.
                    else:
                        p = 1-.5**len(targets-{c})
                    density *= (p if h else 1-p)*(1-FLOOR if bit==h else FLOOR)
                    if not density:
                        break
                    before = c
                    if h:
                        leader = c
                if density:
                    paths.append((density,leaders))
            z = sum(d for d,_ in paths)
            weight *= z
            for d,leaders in paths:
                for i,a in enumerate(leaders):
                    b,c = w[i:i+2]
                    bit = display[i]
                    accum[c,a,bit+2*(a!=b)] += d/z
                    if a!=b:
                        accum[c,b,bit+4] += d/z
        result += weight*accum
        total += weight
    return result/total


class Smoothing(unittest.TestCase):
    def test_paths(self):
        x = list(map(list,OPEN))+[[5,4,0,4,1,5,3,0,3],[1,3,7,7,4,2,3,8,1]]
        y = [[0]*8,[1]+[0]*7,[0,0,0,1,1,1,0,1],[0,1,1,0,1,0,1,1]]
        a = soft([x],[y],13)[0].numpy()
        np.testing.assert_allclose(a,enumeration(x,y),atol=1e-6)
        self.assertFalse(np.array_equal(a,counts([x],[y],13)[0].numpy()))
        np.testing.assert_array_equal(a,soft([x],[1-np.asarray(y)],13)[0].numpy())

    def test_invariant(self):
        x,y = episode(0,20)
        p = np.array([0]+list(range(12,0,-1)))
        u,z = episode(1,22)
        for n in [4,8,12,16,32]:
            a = soft([x[:n]],[y[:n]],13)[0].numpy()
            b = soft([u[:n],p[x[:n]].tolist()],[z[:n],y[:n]],13)[1].numpy()
            np.testing.assert_array_equal(a,b[p][:,p])
            self.assertAlmostEqual(float(a[:,:,:4].sum()),8*n,delta=.0001)
            self.assertAlmostEqual(float(a[:,:,4:].sum()),float(a[:,:,2:4].sum()),delta=.0001)
            self.assertEqual(soft([x[:n]],[y[:n]],13).shape,(1,13,13,6))
        self.assertRaises(ValueError,soft,[x],[y[:16]])

    def test_paired(self):
        pairs = [(example(1,i),episode(1,i)) for i in range(42)]
        self.assertTrue(all(a[0]==b[0] and a[1][:2]==b[1][:2] for a,b in pairs))
        self.assertTrue(any(a==b for a,b in pairs))
        self.assertTrue(any(a!=b for a,b in pairs))
