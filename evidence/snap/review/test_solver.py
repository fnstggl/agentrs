"""Kernel checks on invented orders. Compile solver_checks.cpp separately."""
import ctypes as ct
import itertools
import math
import os
import unittest

import numpy as np

if __package__:
    from . import solver, solver_fixtures as fixtures
else:
    import solver
    import solver_fixtures as fixtures


def dist(q,p):
    return (q%16-p%16)**2+(q//16-p//16)**2


def winners(sites,words,c):
    raw=[]
    for seq in words.tolist():
        w=0
        for q in seq:
            w=min(range(8),key=lambda i:(dist(q,sites[i])-c*(i==w),sites[i]))
            raw.append(w)
    return np.array(raw)


def bridge():
    test=ct.CDLL(os.environ.get('SNAP_CHECK_LIB','work/.cache/snap/solver_checks.so'))
    ptr=ct.c_void_p
    test.inspect_geometry.argtypes=[ct.c_int]+[ptr]*3+[ct.c_int]+[ptr]*4
    test.inspect_geometry.restype=None
    test.inspect_channel.argtypes=[ptr]*3
    test.inspect_channel.restype=None
    return test


class TestSolver(unittest.TestCase):
    def test_channel(self):
        rng=np.random.default_rng(5124)
        bank=rng.integers(2,size=(128,4),dtype='i4')
        for base in (bank,np.zeros_like(bank),np.tile([[1,0,1,0]],(128,1)).astype('i4')):
            future=2*rng.integers(2,size=(128,192),dtype='i4')-1
            future[:,:4]=2*base-1
            out=np.empty(8,'f8')
            bridge().inspect_channel(base.ctypes.data,future.ctypes.data,out.ctypes.data)
            entropy=quality=0.
            for o in itertools.product((0,1),repeat=4):
                prob=np.prod(np.where(base==o,.95,.05),axis=1)
                p=prob.mean()
                entropy-=p*math.log2(p)
                yes=prob@(future==1)
                no=prob@(future==-1)
                quality+=np.maximum(yes,no).mean()/128
            initial=np.maximum((future==1).mean(0),(future==-1).mean(0)).mean()
            info=entropy+4*(.95*math.log2(.95)+.05*math.log2(.05))
            gain=quality-initial
            np.testing.assert_allclose(out,[*(.05+.9*base.mean(0)),initial,gain,info,gain+.004*info],
                                       rtol=1e-12,atol=1e-12)

    def test_geometry(self):
        # Deliberately non-sorted, with distance ties.
        sites=[0,246,99,60,10,177,204,119]
        allowed=set(range(256))
        prior=0.
        for i,q in enumerate(sites):
            if i:
                self.assertIn(q,allowed)
                prior-=math.log(len(allowed))
            allowed={z for z in allowed if dist(q,z)>=(9 if i else 16)}
        rng=np.random.default_rng(2451)
        paths=rng.integers(256,size=(192,12),dtype='i4')
        h=np.array(sites,'i4')
        n_checked=0
        for n,c in ((16,0),(32,16),(16,5),(16,11)):
            x=rng.integers(256,size=(n,4),dtype='i4')
            x[:2]=solver.OPEN
            y=rng.integers(2,size=x.shape,dtype='i4')
            if c==11:
                x[2:]=0
                y[:n//2]=1
                y[n//2:]=0
            votes=rng.integers(-384,385,size=2304,dtype='i4')
            if c==11:
                votes[:]=384
            out=np.empty(4,'i4')
            term=np.empty(142,'f8')
            bridge().inspect_geometry(n,x.ctypes.data,y.ctypes.data,h.ctypes.data,c,
                                      paths.ctypes.data,votes.ctypes.data,term.ctypes.data,out.ctypes.data)
            expected=[]
            for credit in (0,16):
                paid=winners(sites,x,credit)
                for mask in range(0,256,2):
                    if mask.bit_count()==4:
                        error=np.count_nonzero(((mask>>paid)&1)!=y.ravel())
                        expected.extend([19.**-error,19.**-(4*n-error)])
            np.testing.assert_allclose(term[:140],expected,rtol=1e-12,atol=0)
            self.assertAlmostEqual(term[140],math.log(sum(expected)/140))
            self.assertAlmostEqual(term[141],prior)
            paid=winners(sites,x,c)
            goal=winners(sites,paths,c)
            scores={}
            for mask in range(0,256,2):
                flip=int(np.count_nonzero(((mask>>paid)&1)!=y.ravel())>n*2)
                scores[mask,flip]=int(votes@(2*(((mask>>goal)&1)^flip)-1))
            self.assertEqual(max(scores.values()),out[0])
            self.assertEqual(scores[out[1],out[2]],out[0])
            n_checked+=out[3]
        self.assertGreaterEqual(n_checked,256)

    def test_replay(self):
        a=fixtures.orders(7162,4,True)
        b=fixtures.orders(7162,4,True)
        self.assertEqual(a,b)
        x,y=a['x'][:16],a['y'][:16]
        first=solver.solve(x,y)
        self.assertEqual(first,solver.solve(x,y))
        fixtures.valid(first[0])
        for u,v in ((x[:15],y[:15]),(x[:-1]+[[256,0,0,0]],y),(x,y[:-1]+[[True]*4])):
            with self.assertRaises(ValueError):
                solver.solve(u,v)


if __name__=='__main__':
    unittest.main()
