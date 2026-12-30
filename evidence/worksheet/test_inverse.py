"""Exact enumerator checks on independently generated smoke workbooks."""
from functools import lru_cache
from itertools import permutations
from math import factorial,perm
import json
import unittest

import numpy as np
from worksheet import host
if __package__:
    from . import inverse
else:
    import inverse


def fixture(seed=22222200):
    rng=np.random.default_rng(seed)
    x=rng.integers(4,size=(32,8,8))
    x[0]=0
    x[1]=3
    tests=rng.choice(list(permutations(range(8),2)),7,replace=False).tolist()
    leaves=rng.permutation(8).tolist()
    return x,tests,leaves


def replay(x,model):
    return np.asarray(host.render((*model,0),x.tolist()))


def enumerate_small(x,y,law):
    """Slow literal backtracking on a strongly constrained eight-sheet fixture."""
    pairs=list(permutations(range(8),2))
    compare=[0]*56
    bad=[0]*8
    for s,(sheet,reply) in enumerate(zip(x.tolist(),y.tolist(),strict=True)):
        for i,(row,v) in enumerate(zip(sheet,reply,strict=True)):
            bit=1<<(8*s+i)
            for j,u in enumerate(row):
                if u!=v:
                    bad[j]|=bit
            for h,(a,b) in enumerate(pairs):
                rhs=row[b] if law=="current" else next((r[b] for r in sheet[:i][::-1] if r[b]),0)
                if row[a]<rhs:
                    compare[h]|=bit
    @lru_cache(maxsize=1024)
    def leaves(rows):
        return tuple(j for j,w in enumerate(bad) if rows&w==0)
    @lru_cache(maxsize=128)
    def stumps(rows):
        out=[]
        for t,pass_mask in enumerate(compare):
            for l in leaves(rows&pass_mask):
                for r in leaves(rows&~pass_mask):
                    if l!=r:out.append((t,l,r))
        return out
    def halves(rows,root):
        for t,pass_mask in enumerate(compare):
            if t==root:continue
            a,b=rows&pass_mask,rows&~pass_mask
            if not stumps(max((a,b),key=int.bit_count)):continue
            for i,l,r in stumps(a):
                if i==root or i==t:continue
                for j,p,q in stumps(b):
                    if j==root or j==t or j==i:continue
                    if len({l,r,p,q})==4:yield (t,i,j),(l,r,p,q)
    all_rows=(1<<y.size)-1
    for root,pass_mask in enumerate(compare):
        l=list(halves(pass_mask,root))
        if not l:continue
        for (b,k,m),v in halves(all_rows^pass_mask,root):
            for (a,i,j),u in l:
                ts=(root,a,b,i,j,k,m)
                if len(set(ts))==7 and len(set(u+v))==8:
                    yield law,tuple(pairs[t] for t in ts),u+v


def signature(model):
    return model[0],tuple(map(tuple,model[1])),tuple(model[2])


class Inverse(unittest.TestCase):
    def test_literal_search(self):
        x,p,v=fixture()
        x=x[:8]
        for law in inverse.KINDS:
            source=(law,p,v)
            y=replay(x,source)
            candidates,s=inverse.candidates(x,y)
            self.assertTrue(s["complete"])
            self.assertFalse(s["truncated"])
            expected=set()
            for source_law in inverse.KINDS:
                alternatives=set(enumerate_small(x,y,source_law))
                self.assertEqual(s["laws"][source_law]["count"],len(alternatives))
                expected.update(alternatives)
            self.assertIn(signature(source),expected)
            self.assertEqual(s["count"],len(expected))
            self.assertEqual(set(map(signature,candidates)),expected)
            for model in candidates:
                np.testing.assert_array_equal(replay(x,model),y)
            json.dumps([s,candidates],allow_nan=False)

    def test_large_unconstrained_and_contradiction(self):
        x=np.array(host.OPEN)
        y=x[:,:,0].copy()
        result,s=inverse.candidates(x,y,limit=512)
        self.assertEqual(s["count"],2*perm(56,7)*factorial(8))
        self.assertTrue(s["complete"] and s["truncated"])
        self.assertEqual(len(set(map(signature,result))),512)
        self.assertEqual(set(m[0] for m in result),set(inverse.KINDS))
        for _,tests,leaves in result:
            self.assertEqual(len(set(map(tuple,tests))),7)
            self.assertEqual(sorted(leaves),list(range(8)))
        y[0,1]=2
        result,s=inverse.candidates(x,y)
        self.assertEqual((result,s["count"],s["complete"]),([],0,True))

    def test_exhaustion_and_sampling(self):
        x,p,v=fixture(22222202)
        model=("current",p,v)
        y=replay(x,model)
        for cap in (8,16,32):
            xx,yy=x[:cap],y[:cap]
            out,cost=inverse.candidates(xx,yy,limit=9)
            self.assertTrue(cost["complete"] and cost["truncated"])
            self.assertGreater(cost["count"],9)
            self.assertEqual(len(set(map(signature,out))),9)
            self.assertEqual((out,cost),inverse.candidates(xx,yy,limit=9))
            partial,bill=inverse.candidates(xx,yy,limit=9,budget=1)
            self.assertFalse(bill["complete"])
            self.assertIsNone(bill["count"])
            self.assertIsNone(bill["laws"]["current"]["count"])
            self.assertLessEqual(bill["counted"],cost["count"])
            for m in out+partial:
                np.testing.assert_array_equal(replay(xx,m),yy)

    def test_validation(self):
        x,p,v=fixture()
        y=replay(x,("history",p,v))
        for a,b in ((x[0],y),(x,y.ravel()),(x.astype(float),y),(x+1,y),(x,y-1)):
            with self.assertRaises(ValueError):inverse.candidates(a,b)
        with self.assertRaises(ValueError):inverse.candidates(x,y,limit=0)
        with self.assertRaises(ValueError):inverse.candidates(x,y,budget=0)


if __name__=="__main__":
    unittest.main()
