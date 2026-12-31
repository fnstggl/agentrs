"""Synthetic, disjoint checks of the conventional particle filter."""
from itertools import product
from collections import defaultdict
from math import exp
import json
import unittest
import numpy as np

if __package__:
    from . import rival as r
    from .rival_fixtures import PARTITIONS,bound,price,run
else:
    import rival as r
    from rival_fixtures import PARTITIONS,bound,price,run


def collate(keys):
    names={}
    return tuple(names.setdefault(i,len(names))for i in keys)


def evidence(size):
    """Exact prior over observed partitions of the first size routes."""
    table=defaultdict(float)
    for seq in product(range(4),repeat=size):
        p=1.
        left=[6]*4
        for j,k in enumerate(seq):
            p*=left[k]/(24-j)
            left[k]-=1
        table[collate(seq)]+=p
    return table


class FilterTests(unittest.TestCase):
    def test_matching(self):
        rng=np.random.default_rng(510)
        dynamic=np.asarray([[m,*(rng.permutation(24)//6)] for m in (2,3)for _ in range(16)])
        models=np.vstack([dynamic,r.controls()])
        for n in (8,12,16):
            words=rng.integers(96,size=(128,n))
            tx=r.fares(models,words)
            manual=[[price(r.spec(v),w) for w in words.tolist()]for v in models]
            np.testing.assert_array_equal(tx,manual)
        measured=r.fares(models,[[1]*6+[7,8]])
        self.assertTrue(set(measured[:16,0])<={4,5})
        self.assertTrue(set(measured[16:32,0])<={2,3})
        self.assertTrue(set(measured[32:,0])<={7,8})

    def test_local_likelihood(self):
        # Both clocks, varying schedules and a deliberately impossible zero.
        table=evidence(6)
        self.assertAlmostEqual(sum(table.values()),1.)
        rng=np.random.default_rng(45258)
        x=np.asarray(r.OPEN+rng.integers(24,size=(12,8)).tolist(),'u1')
        y=np.asarray([8,4,2,3,0,3,5,6,5,3,4,4,6,5],'u1')
        lower=r.bounds(x,y)
        for m in (2,3):
            for front in (list(range(6)),[4,3,1,0,2,5]):
                order=front+list(range(6,24))
                v,p,loss,work=r.provisional(x,y,m,order,6,4096,17)
                self.assertEqual(work['cuts'],0)
                self.assertEqual(len(v),len(table))
                self.assertLessEqual(int(lower[m-2]),min(loss))
                seen=set()
                for a,w,e in zip(v,p,loss):
                    s=r.spec(a)
                    misses=sum(price(s,seq)!=z for seq,z in zip(x.tolist(),y.tolist()))
                    self.assertEqual(e,misses)
                    prefix=tuple(a[1:7])
                    seen.add(prefix)
                    self.assertAlmostEqual(exp(w)*72**misses,table[prefix],places=11)
                self.assertEqual(seen,set(table))

    def test_billing_and_pruning(self):
        x=np.array(r.OPEN+[[0,4,8,12,16,20,24,28]]*3,'u1')
        y=np.array([8,4,2,3,4],'u1')
        args=(x,y,3,list(range(24)),8,8,1701)
        v,p,e,stats=r.provisional(*args)
        self.assertTrue(stats['dropped']>0 and stats['kept']==len(v))
        self.assertTrue(np.isfinite(p).all())
        self.assertEqual(stats['confirmation_orders'],len(x)*len(v))
        self.assertTrue(np.array_equal((r.fares(v,x)!=y).sum(1),e))
        v2,p2,e2,stats2=r.provisional(*args)
        self.assertEqual(stats,stats2)
        for u,w in [(v,v2),(p,p2),(e,e2)]:np.testing.assert_array_equal(u,w)
        with self.assertRaises(ValueError):
            r.provisional(x,y,2,[0]*24,8,8,1701)

    def test_caps_and_bound(self):
        self.assertEqual(PARTITIONS,96197645544)
        self.assertAlmostEqual(float(bound(7,14)),.33931427113653223)
        self.assertAlmostEqual(float(bound(8,14)),.42113888496453644)
        for k in (7,8):
            self.assertEqual(bound(k,3,1),1)
            self.assertEqual(bound(k,0,2),.5)
        for n in (16,32):
            ans=[-8]*n
            # Repeating only long delays leaves all clocks compatible
            # except at the second mandatory response.
            ambiguous=r.OPEN+[[3]*8]*(n-2)
            self.assertFalse(r.solve(ambiguous,ans)[1]['skip'])
            tape=r.OPEN+[[0]*8]*(n-2)
            s,w=r.solve(tape,ans)
            self.assertEqual(s,[0,0,[]])
            self.assertTrue(w['skip'])
            self.assertFalse(w['support_complete'])
            self.assertEqual((s,w),r.solve(tape,ans))
            with self.assertRaises(ValueError):
                r.solve(tape,ans[:-1]+[2])
            with self.assertRaises(ValueError):
                r.solve(tape[:-1]+[[96]*8],ans)

    def test_end_to_end(self):
        result=run(54301,3)
        self.assertEqual([a['n']for a in result['release']],[16,32])
        self.assertTrue(result['release'][-1]['choices']['projected']['identity'])
        json.dumps(result,allow_nan=False)


if __name__=='__main__':
    unittest.main()
