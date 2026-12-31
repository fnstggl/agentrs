import unittest
import numpy as np
if __package__:
    from . import cells,slab
else:
    import cells,slab


class Limits(unittest.TestCase):
    def test_intervals(self):
        rng=np.random.default_rng(4829)
        for n in range(1,14):
            a=rng.integers(-27,27,n)
            b=a+rng.integers(0,55,n)
            misses=min(int(((a>x)|(b<x)).sum()) for x in range(-28,82))
            for k in range(1,n+1):
                self.assertEqual(slab.lower(a,b,k),min(k,misses))

    def test_plane(self):
        # Any three affine heads on two factors must have a zero bound.
        r=np.random.default_rng(63812)
        u=r.integers(-10000,10001,(2,60))
        f=r.integers(-12,13,(3,2))@u+r.integers(0,50000,(3,1))
        v=f+r.integers(-10240,10241,f.shape)
        self.assertEqual(slab.certificate(v,8,1000,12)[0],0)

    def test_nonplanar(self):
        # Four noncoplanar vertices give an unavoidable miss. Repetition
        # forces the same count for each duplicate block.
        u=np.repeat(np.column_stack([np.zeros(3,int),np.eye(3,dtype=int)*200000]),3,axis=1)
        self.assertEqual(slab.certificate(u,6,4000,15)[0],3)
        self.assertEqual(slab.certificate(u,6,0,15)[0],0)

    def test_normalization(self):
        r=np.random.default_rng(83405)
        u,v=[r.normal(size=(n,128))*140 for n in (6,8)]
        table,size,tail=cells.profile(np.rint(u*64),np.rint(v*64),16)
        self.assertEqual(size,48)
        mass=np.exp(-((u[:,None]+v)**2).sum(2)/51200)
        mass/=mass.sum()
        for i,j,lo,hi in table:
            self.assertTrue(lo<=cells.MASS*mass[i,j]<=hi)
            mass[i,j]=0
        self.assertLessEqual(mass.sum(),tail/cells.MASS)


if __name__=='__main__':
    unittest.main()
