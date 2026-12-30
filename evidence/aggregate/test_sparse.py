from collections import Counter
from itertools import product
from random import Random
import unittest
import numpy as np
from aggregate import sparse as s
if __package__:
    from .meter_bound import bounds
else:
    from meter_bound import bounds


def unit(kind,q,w):
    a,b,c=q
    if kind=="plain":
        return (w[-1]>>a)&1
    if kind=="select":
        return (w[-1]>>(a if w[-1]>>b&1 else c))&1
    if not w[-1]>>c&1:
        return 0
    return next((v>>a&1 for v in reversed(w) if v>>b&1),0)


def answer(spec,w):
    kind,picks,flip=spec
    y=sum(unit(kind,q,w) for q in picks)
    return 8-y if flip else y


def fixture(kind,seed):
    rng=Random(seed)
    spec=(kind,tuple(rng.sample(s.TRIPLES,8)),rng.randrange(2))
    words=[(0,)*4,(4095,)*4]+[tuple(rng.randrange(4096) for _ in range(4)) for j in range(30)]
    return spec,[(w,answer(spec,w)) for w in words]


def second(kind,i,j):
    # Independent finite count over at most six active switches.
    L,R=s.TRIPLES[i],s.TRIPLES[j]
    indices=sorted(set((*L,*R)))
    options=[sum((v<<k) for k,v in zip(indices,values)) for values in product((0,1),repeat=len(indices))]
    if kind!="store":
        return sum(unit(kind,L,[v])*unit(kind,R,[v]) for v in options)/len(options)
    def update(q,z,v):
        a,b,c=q
        return v>>a&1 if v>>b&1 else z
    states=Counter({(0,0):1})
    for _ in range(8):
        total=0
        later=Counter()
        for (x,y),n in states.items():
            for v in options:
                z,g=update(L,x,v),update(R,y,v)
                later[z,g]+=n
                if z and g and v>>L[2]&1 and v>>R[2]&1:
                    total+=n
        states=later
    return total/len(options)**8


class Sparse(unittest.TestCase):
    def test_structural_separation(self):
        x=np.array([(0,1<<a|1<<b,1<<a,1<<c) for a,b,c in s.TRIPLES],np.uint16)
        self.assertTrue(np.array_equal(s.dictionary("store",x),np.eye(len(x),dtype=np.int16)))
        self.assertEqual(bounds()["distinct_mixed"],len(x))
        # Select decompositions can differ on both wiring orders yet
        # realize the same pair of plain sources for every final mask.
        for v in range(4096):
            a=unit("select",(0,1,2),(v,))+unit("select",(2,1,0),(v,))
            self.assertEqual(a,(v&1)+((v>>2)&1))

    def test_moments(self):
        ids=[0,1,10,110,120,121,220,600,777,1096,1319]
        for kind in s.KINDS:
            mat=s.moments(kind,np.array(ids))
            for ix,i in enumerate(ids):
                for j in ids:
                    self.assertEqual(mat[ix,j],second(kind,i,j))

    def test_counts_and_caps(self):
        for k in s.KINDS:
            spec,rows=fixture(k,17202)
            for n in (16,32):
                result,bill=s.solve(rows[:n])
                self.assertEqual(result[2],spec[2])
                self.assertEqual(len(set(result[1])),8)
                self.assertTrue(all(q in s.TRIPLES for q in result[1]))
                error=sum((answer(result,w)-y)**2 for w,y in rows[:n])
                self.assertEqual(error,bill["loss"])
                self.assertEqual(error==0,bill["fit"])
                self.assertEqual(n,bill["probes"])
                self.assertFalse(bill["complete"])
                self.assertTrue(bill["fit"])
        with self.assertRaises(ValueError):
            s.solve(rows,11)

    def test_coding_and_rejection(self):
        _,rows=fixture("store",17203)
        first,bill=s.solve(rows[:16])
        changed,cost=s.solve([(w,8-v) for w,v in rows[:16]])
        self.assertEqual(changed,(*first[:2],1-first[2]))
        self.assertEqual(bill,cost)
        v,y=rows[-1]
        wrong=rows[:14]+[(v,y),(v,(y+1)%9)]
        out,stats=s.solve(wrong)
        self.assertFalse(stats["fit"])
        self.assertTrue(stats["methods"]["select"]["inconsistent_final_mask"])
        with self.assertRaises(ValueError):
            s.solve(rows[:2]+[((4096,0,0,0),1)])

    def test_micro_dictionary(self):
        # Exhaustive comparison on a small forced 8-of-12 system.
        rng=Random(719)
        x=np.array([[rng.randint(0,1) for k in range(19)] for j in range(12)],np.int16)
        y=x[2:10].sum(0).astype(np.int32)
        _,inv,mu=s.evidence(x,y)
        bank,bill=s.sparse(x,y,1,inv,mu)
        self.assertTrue(bank)
        self.assertEqual(bill["best_loss"],0)
        from itertools import combinations
        feasible={ids for ids in combinations(range(len(x)),8) if np.array_equal(x[list(ids)].sum(0),y)}
        self.assertEqual({tuple(sorted(p)) for p in bank},feasible)


if __name__=="__main__":
    unittest.main()
