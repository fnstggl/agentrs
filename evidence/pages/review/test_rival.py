"""Engineering checks on independent assignments, frequencies and display noise."""
import ctypes as ct
import itertools
import math
import os
import unittest
import numpy as np

if __package__:
    from . import rival as r, rival_buyer as buyer, rival_fixtures as fx
else:
    import rival as r, rival_buyer as buyer, rival_fixtures as fx


def brute(law,word,reply,flip):
    styles=sorted(set(q//8 for q in word))
    codes=np.array(list(itertools.product(range(4),repeat=len(styles))))
    errors=[]
    for colors in codes:
        groups=[[v for c,v in zip(colors,styles)if c==i]for i in range(4)]
        raw=fx.render([law,0,groups],[word])[0]
        errors.append(np.count_nonzero((raw^flip)!=reply))
    return styles,codes,np.array(errors)


class Rival(unittest.TestCase):
    def test_local_bounds(self):
        bridge=ct.CDLL(os.environ.get('PAGES_CHECK_LIB','work/.cache/pages/rival_check.so'))
        i,p=ct.c_int,ct.c_void_p
        bridge.prefix_costs.argtypes=[i,p,p,i,i,p,p]
        bridge.prefix_costs.restype=None
        gen=np.random.default_rng(39471)
        palette=gen.permutation(28).astype('i4')//7
        x=gen.integers(224,size=(8,6),dtype='i4')
        x[:2]=r.OPEN
        x[2]=[1,9,8,15,4,6]
        y=gen.integers(2,size=x.shape,dtype='i4')
        for law,flip in ((2,1),(3,0)):
            report=np.empty((29,3),'i4')
            bridge.prefix_costs(len(x),x.ctypes.data,y.ctypes.data,flip,law,
                                palette.ctypes.data,report.ctypes.data)
            tables=[brute(law,word,reply,flip) for word,reply in zip(x.tolist(),y)]
            assigned=set()
            for key,score,bound in report.tolist():
                if key>=0:
                    assigned.add(key)
                target=least=0
                for styles,codes,errors in tables:
                    ok=np.ones(len(errors),bool)
                    for j,v in enumerate(styles):
                        if v in assigned:
                            ok&=codes[:,j]==palette[v]
                    selected=errors[ok]
                    if len(selected)==1:
                        target+=int(selected[0])*round(4096*math.log(19))
                    else:
                        target+=round(-4096*math.log(np.mean(19.**(-selected))))
                    least+=int(selected.min())
                self.assertEqual((score,bound),(target,least))
            self.assertEqual(assigned,set(range(28)))

    def test_equalities(self):
        # For all assignments of six distinct styles check the five
        # comparison channels of the alternating-height word.
        word=[8*j+7*(j%2) for j in range(6)]
        for c in itertools.product(range(4),repeat=6):
            groups=[[i for i,v in enumerate(c)if v==j]for j in range(4)]
            v=fx.render([2,0,groups],[word])[0]
            q=fx.render([3,0,groups],[word])[0]
            self.assertEqual(v.tolist(),q.tolist())
            for t in (1,2,4):
                self.assertEqual(v[t],int(c[t-1]!=c[t]))
            for t in (3,5):
                self.assertEqual(v[t],int(not v[t-1] or c[t-1]!=c[t]))
        marker=[7,8,16,25,39,42]
        ref=fx.render([0,0,[]],[marker])
        self.assertEqual([int((fx.render([1,k,[]],[marker])!=ref).sum()) for k in range(1,6)],
                         [3,3,3,0,1])

    def test_response_information(self):
        gen=np.random.default_rng(1373)
        models=np.vstack((r.SIMPLE[[0,1,6]],buyer.prior(gen)[[32,433,450]]))
        u=gen.integers(224,size=(16,6),dtype='i4')
        p=gen.random((len(models),2))
        p/=p.sum()
        independent=np.stack([fx.render(r.spec(row),u.tolist())for row in models])
        np.testing.assert_array_equal(r.predict(models,u),independent)
        weights=p.T.ravel()
        raw=np.concatenate([independent,1-independent])
        out=np.array(list(itertools.product((0,1),repeat=6)))
        result=[]
        for f in raw.transpose(1,0,2):
            cond=np.prod(np.where(f[:,None]==out,.95,.05),axis=2)
            mix=weights@cond
            result.append(np.sum(weights[:,None]*cond*np.log2(cond/mix)))
        np.testing.assert_allclose(buyer.gains(models,p,u),result,atol=1.e-12,rtol=0)

    def test_simple_and_incomplete(self):
        # The true support can collapse to one simple mode, or be
        # unidentifiable on all-constant histories.
        seq=r.OPEN+[[0]*6]*14
        y=fx.render([0,0,[]],seq).tolist()
        s,w=r.solve(seq,y)
        self.assertEqual(s,[0,0,[]])
        self.assertFalse(w['least_complete'])
        with self.assertRaises(ValueError):
            r.solve(seq[:-1],y[:-1])
        with self.assertRaises(ValueError):
            r.solve(seq[:-1]+[[224]*6],y)
        gen=np.random.default_rng(989310)
        x=r.OPEN+gen.integers(224,size=(14,6)).tolist()
        a,b=r.checked(x,gen.integers(2,size=(16,6)).tolist())
        z,q=r.beam(a,b,1,2,1,512,32)
        z2,q2=r.beam(a,b,1,2,1,512,32)
        np.testing.assert_array_equal(z,z2)
        self.assertEqual(q,q2)


if __name__=='__main__':
    unittest.main()
