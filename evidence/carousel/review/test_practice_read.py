"""Independent small contact, time-order, credit and regression checks."""
from itertools import combinations
import os
import unittest
import numpy as np
if __package__:
    from . import practice_read as q
else:
    import practice_read as q


def direct(table,actions,w):
    edges=list(combinations(range(6),2))
    current=list(range(0,12,2))
    stopped=set()
    for c in w[:5]:
        x=[(p+(table[j,c-1] if c and j not in stopped else 0))%13 for j,p in enumerate(current)]
        stay=set()
        wait=set()
        for code in actions:
            if code:
                i,j=edges[(code-1)//2]
                if x[i]==x[j]:
                    (stay if code%2 else wait).update((i,j))
        current=[p if j in stay else x[j] for j,p in enumerate(current)]
        stopped=wait-stopped
    return sum(int((p-w[5])%13<4) for p in current)


class Practice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=staticmethod(q.read_kernel(os.environ.get('CAROUSEL_MOTION','practice_motion.so')))

    def test_simultaneous(self):
        rng=np.random.default_rng(9203741)
        x=rng.integers(0,8,(2,24,6),dtype=np.int8)
        x[...,5]=rng.integers(0,13,(2,24))
        t=rng.integers(-1,2,(2,1,6,7),dtype=np.int8)
        t[0,0,:,0]=[1,-1,0,0,0,0]
        x[0,:2]=[[0,0,0,1,1,1],[0,0,1,0,1,1]]
        choices=np.vstack((np.column_stack((np.arange(31),np.zeros(31))),q.PAIR)).astype('i1')
        for i in range(0,len(choices),63):
            a=choices[i:i+63]
            e=np.tile(a[None],(2,1,1))
            native=self.engine(t,e,x)
            for b in (0,1):
                expect=np.array([[direct(t[b,0],pair,w) for w in x[b]] for pair in a])
                np.testing.assert_array_equal(native[b],expect)
            if i==0:
                self.assertEqual(native[0,2,:2].tolist(),[3,2])
        t[0,0,0,0]=2
        with self.assertRaisesRegex(ValueError,'bounds'):
            self.engine(t,e,x)

    def test_temporal(self):
        h,b=5,3
        x,y=q.inputs(h,b)
        entry,links,feat,z=q.propose(self.engine,h,b,x,y[:,:16])
        # Moving every late site may affect forecasts, with no change to features.
        altered=x.copy()
        altered[:,16:,5]=(x[:,16:,5]+5)%13
        other,links2,feat2,z2=q.propose(self.engine,h,b,altered,y[:,:16])
        for name in ['feature','starts','anchors','prefix','shift','links']:
            self.assertEqual(entry[name],other[name])
        self.assertNotEqual(entry['forecast'],other['forecast'])
        self.assertNotEqual(entry['pre'],other['pre'])
        np.testing.assert_array_equal(feat,feat2)
        np.testing.assert_array_equal(links,links2)
        # Late labels have no path into proposal. They must still alter the target.
        self.assertTrue((q.outcomes(z,y[:,16:])!=q.outcomes(z,(y[:,16:]+1)%7)).any())
        self.assertTrue((q.outcomes(z,y[:,16:])!=q.outcomes(z2,y[:,16:])).any())
        with self.assertRaisesRegex(ValueError,'forecast'):
            q.compare({'forecast':entry['forecast']},other,'prefix')

    def test_regularizer(self):
        r=np.random.default_rng(29124)
        design=r.normal(size=(4,63,39))
        reward=r.normal(size=(4,63))
        alternate=reward[::-1].copy()
        s={k:np.zeros((39,41)) for k in ('joint','single')}
        q.accumulate(s,design,reward,alternate)
        estimated=q.solve(s)
        for k,span in [('joint',slice(31,63)),('single',slice(1,31))]:
            a=design[:,span].reshape(-1,39)
            b=np.column_stack([v[:,span].ravel() for v in (reward,alternate)])
            # Compare to augmented least squares and verify ridge stationarity.
            X=np.vstack((a,np.eye(39)))
            Y=np.vstack((b,np.zeros((39,2))))
            sol=np.linalg.lstsq(X,Y,rcond=None)[0]
            np.testing.assert_allclose(estimated[k],sol,rtol=1e-10,atol=1e-12)
            delta=a.T@(a@estimated[k]-b)+estimated[k]
            self.assertLess(float(np.abs(delta).max()),1e-11)


if __name__=='__main__':
    unittest.main()
