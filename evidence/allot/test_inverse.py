"""Validate the search kernels exclusively off-panel."""
import unittest
import numpy as np
from . import design,inverse,host
from lab.allot import build,execute


def loss(counts,y):
    d = np.column_stack([np.ones(len(y)),counts])
    r = np.diag([.0243,.3888])
    target = np.array([8.,2.5])
    t = np.abs(y)
    head = np.linalg.solve(d.T@d+r,d.T@t+r@target)
    q = head-target
    diff = np.maximum(np.abs(q)-[2.,.5],0)
    return np.sum((d@head-t)**2)+q@r@q+8*diff@diff


class Inverse(unittest.TestCase):
    def test_kernel(self):
        rng = np.random.default_rng(86162)
        y = -rng.uniform(6,27,32)
        x = [[rng.integers(256,size=int(n)).tolist() for n in r] for r in rng.integers(7,size=(32,2))]
        w = rng.integers(-64,65,(60,2,8)).tolist()
        w[:3] = [[[0]*8,[0]*8],[[64]*8,[-64]*8],[[-64]*8,[64]*8]]
        kinds = [0,1,2]*20
        s,d = inverse.profile(x,y,kinds,w)
        for j,k in enumerate(kinds):
            law = ('Aligned','Queue','Flexible')[k]
            expected = [host.matches(dict(k=law,v=w[j]),t) for t in x]
            self.assertEqual(d[j].tolist(),expected)
            self.assertAlmostEqual(s[j],loss(expected,y),places=7)
            if j<9:
                self.assertEqual(execute(build(law,w[j]).dump(),x).tolist(),expected)

    def test_selection(self):
        x = design.schedule('blind')
        for n in (16,32):
            d = x[:n]
            s = host.site(123,'Queue')
            y = [host.clean(s,t) for t in d]
            m,b = inverse.fit(d,y)
            self.assertEqual((m,b),inverse.fit(d,y))
            self.assertEqual(m['protected'],m[b['choice']])
            for k,a in b['trials'].items():
                paid,moves,same,accept,reject,epochs,rounds,dup = a['work']
                self.assertEqual(paid,4096+moves-same+1)
                self.assertEqual(moves,same+accept+reject)
                self.assertLessEqual(epochs,40)
                self.assertGreaterEqual(rounds,epochs)
                self.assertLessEqual(dup,epochs*384)
                self.assertLessEqual(a['losses'][1],a['losses'][0])
                self.assertLessEqual(a['losses'][2],a['losses'][1])
                costs,_ = inverse.profile(d,y,[inverse.DYNAMIC.index(k)+1]*4,a['weights'])
                np.testing.assert_allclose(costs,a['losses'])
            for j,(k,v,c) in m.items():
                z = execute(build(k,v).dump(),d)
                self.assertAlmostEqual(c,loss(z,y),places=7)

    def test_malformed(self):
        for a in ([-1],[False],[256],[1]*7):
            with self.assertRaises(ValueError):
                inverse.pack([[a,[]]],[0.])
        with self.assertRaises(ValueError):
            inverse.profile([[[],[]]],[5.],[2],[[[65]*8,[0]*8]])
