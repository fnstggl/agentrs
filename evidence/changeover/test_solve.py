"""Synthetic numerical checks. No campaign labels."""
import unittest
import numpy as np
from .design import balanced,bank,dictionaries
from .solve import profiles,partitions,solve,STEPS
from lab.changeover import execute


def direct(d,y):
    a = np.column_stack([np.ones(len(y)),d.T]).astype(float)
    target = np.array([10.,3.5,3.5,3.5])
    r = .046875
    b = np.linalg.solve(a.T@a+r*np.eye(4),a.T@np.abs(y)+r*target)
    return np.sum((a@b-np.abs(y))**2)+r*np.sum((b-target)**2)+9*np.sum(
        np.maximum(0,np.abs(b-target)-2)**2)


class Solver(unittest.TestCase):
    def test_profile(self):
        rng = np.random.default_rng(71380)
        for n in (16,32):
            t = rng.integers(0,9,size=(64,n),dtype=np.int8)
            t[4]=t[3]
            t[5]=0
            y = -rng.uniform(8.,40.,size=n)
            triples = np.vstack([[[3,4,5],[0,3,4],[5,5,5]],rng.integers(64,size=(256,3))])
            np.testing.assert_allclose(profiles(t,y,triples),
                                       [direct(t[z],y) for z in triples],rtol=1e-7)
            with self.assertRaises(ValueError):
                profiles(t,y,[[1,2,64]])
            with self.assertRaises(ValueError):
                profiles(t,y[:-1],[[1,2,3]])

    def test_bins(self):
        rows = partitions().tolist()
        self.assertEqual(len(rows),2100)
        self.assertTrue(all([r.count(i) for i in range(3)]==[4,3,3] for r in rows))
        self.assertEqual(len(set(tuple(i==j for i in r for j in r) for r in rows)),2100)

    def test_search(self):
        x = balanced()[0][:16]
        y = -np.linspace(10.,27.,16)
        trial = solve(x,y)
        for i,k in enumerate(('Immediate','Confirm')):
            data = trial['bill'][k]
            w = data['work']
            self.assertEqual(w[:4],[1,0,32767,0])
            self.assertEqual(w[4]%(3*40950),0)
            self.assertEqual(w[5]*40950,w[4]*2)
            self.assertEqual(w[6]+w[9],1080000)
            self.assertEqual(w[10],40000)
            self.assertLessEqual(w[4],30*3*40950)
            self.assertTrue(all(len(set(t))==3 for t in data['ids']))
            t = dictionaries(x,bank())[i].T
            np.testing.assert_allclose(data['scores'],[direct(t[z],y) for z in data['ids']])
            self.assertTrue((np.diff(data['scores'])<=0).all())
        for s,m in trial['models'].items():
            v = execute(m['raw'],x)
            k,z = m['kind'],m['recipe']
            self.assertAlmostEqual(m['loss'],direct(v.T,y),places=5)
            if s in STEPS:
                t = dictionaries(x,np.array(z,np.int8))[int(k=='Confirm')]
                np.testing.assert_array_equal(t,v)
        self.assertEqual(trial,solve(x,y))
