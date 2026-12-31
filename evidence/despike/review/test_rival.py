"""Public arithmetic checks independent of any development run."""
import ctypes as C
import itertools
import math
import os
import unittest

import numpy as np

if __package__:
    from . import rival as r,rival_buyer as buyer,rival_fixtures as fx
else:
    import rival as r,rival_buyer as buyer,rival_fixtures as fx


class Rival(unittest.TestCase):
    def test_winning_sets(self):
        # Any minimal positive set has exactly three of five in each of
        # two groups, or two of three in each of three groups.
        for g,total,together in ((3,300,60),(5,270,54)):
            width=15//g
            points=np.arange(15)
            minimal=list(itertools.combinations(points,6))
            a=np.zeros((len(minimal),15),dtype=int)
            a[np.arange(len(a))[:,None],minimal]=1
            take=np.median(np.median(a.reshape(len(a),g,width),axis=2),axis=1)>0
            c=a[take].T@a[take]
            self.assertEqual(int(take.sum()),total)
            for i,j in itertools.combinations(range(15),2):
                self.assertEqual(c[i,j],together if i//width==j//width else 36)

    def test_conditional(self):
        lib=C.CDLL(os.environ.get('DESPIKE_CHECK_LIB','work/.cache/despike/rival_check.so'))
        lib.check_cdf.argtypes=[C.c_int,C.c_int,C.c_void_p]
        lib.check_cdf.restype=C.c_int
        for g in (3,5):
            width=15//g
            for d in range(g+1):
                available=32-d*width
                f=np.empty((d+1,available+1),'f8')
                self.assertEqual(1,lib.check_cdf(g,d,f.ctypes.data))
                bins=np.zeros((d+1,available+1),dtype='i8')
                for mask in range(1<<(available-17)):
                    z=mask
                    votes=0
                    while z:
                        votes+=int((z%(1<<width)).bit_count()>width//2)
                        z>>=width
                    j=mask.bit_count()
                    for a in range(d+1):
                        if a+votes>g//2:
                            bins[a,j]+=1
                external=[math.comb(17,i) for i in range(18)]
                direct=[np.convolve(row[:available-16],external) for row in bins]
                expected=np.array(direct)/[math.comb(available,i)for i in range(available+1)]
                np.testing.assert_allclose(f,expected,atol=1.e-14,rtol=0)

    def test_complete_score(self):
        # Compare every emitted terminal score against an independent scalar
        # median, forcing the opposite orientation in half the fits.
        for g in (3,5):
            target,sign=fx.example(g,41801)
            x,noise=fx.fixed(41801,'spread')
            y=fx.direct(target,x)
            y=((7-y if sign else y)+noise)%8
            a,b=r.check(x,y.tolist())
            for rev in (0,1):
                specs,hits,work=r.raw_beam(a,b,rev,g,([3,6,17]if g==3 else[16,18,20,22,17]))
                self.assertEqual(work['group_count'],math.comb(32,15//g))
                for model,v in zip(specs,hits,strict=True):
                    self.assertEqual(len(set(itertools.chain(*model))),15)
                    paid=fx.direct(model,x)[2:]
                    self.assertEqual(v,np.count_nonzero((7-paid if rev else paid)==y[2:]))

    def test_information(self):
        rng=np.random.default_rng(42830)
        f=rng.integers(8,size=(13,5,4),dtype='u1')
        p=rng.random((13,2))
        p/=p.sum()
        all_replies=np.array(list(itertools.product(range(8),repeat=4)))
        direct=[]
        for v in f.transpose(1,0,2):
            prob=np.where(np.concatenate([v,7-v])[:,None]==all_replies,.95,.05/7).prod(-1)
            mass=p.T.ravel()
            expected=mass@prob
            direct.append(np.sum(mass[:,None]*prob*np.log2(prob/expected)))
        np.testing.assert_allclose(direct,buyer.information(f,p),atol=2.e-12,rtol=0)
        self.assertLess(abs(buyer.information(np.zeros((1,1,4),'u1'),np.array([[1.,0.]]))[0]),1.e-11)

    def test_simple_replay(self):
        def run():
            return r.buyer(lambda word:[7-i for i in word[-5:-1]])
        a=run()
        self.assertEqual(a,run())
        s,w=r.solve(a['x'][:16],a['y'][:16])
        self.assertEqual((s,w['sign'],w['stop']),([[1]],1,True))
        with self.assertRaises(ValueError):
            r.solve(a['x'][:15],a['y'][:15])
        a['x'][12][0]=8
        with self.assertRaises(ValueError):
            r.solve(a['x'],a['y'])


if __name__=='__main__':
    unittest.main()
