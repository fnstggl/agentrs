"""Independent finite checks and numerical challenges for the acquisition solver."""
from collections import Counter,defaultdict
from itertools import combinations,product
from random import Random
import unittest

import numpy as np

if __package__:
    from . import challenge as c
    from . import challenge_synthetic as s
else:
    import challenge as c
    import challenge_synthetic as s


def paired_events(a,b):
    # State tracks selected formats and whether the two stored flags still
    # refer to exactly the same event. Integrate independent fair flags.
    state={(-1,-1,False):1.}
    lookup=[{z for z in range(10) if rule>>z&1} for rule in (a,b)]
    value=0.
    for n in range(1,19):
        new=defaultdict(float)
        for (u,v,same),p in state.items():
            for x in range(10):
                next_a=x in lookup[0] if u<0 else x==u and a>=1024
                next_b=x in lookup[1] if v<0 else x==v and b>=1024
                marker=(next_a and next_b) or (same and not next_a and not next_b)
                new[(x if next_a else u,x if next_b else v,marker)]+=p/10
        state=new
        if n>=12:
            value+=sum((1+int(t))*p for (u,v,t),p in state.items() if min(u,v)>=0)/28
    return value


def grouped(words,y):
    # Enumerate classes of observationally identical supports on a few
    # questions. Include the correct ordered multiplicities and duplicate sets.
    total=0.; first=np.zeros(2); second=np.zeros((2,2))
    for law,prior,m in (('Plain',2,1),('Solo',1,1),('Choose',1,3),('Revise',1,3)):
        classes=Counter(tuple(s.raw(law,[t],0,w) for w in words) for t in c.TRIPLES)
        for case in product(classes,repeat=m):
            responses=np.mean(case,axis=0)
            weight=prior*np.prod([classes[t]/120 for t in case])
            for bit,z in zip(y,responses[:-2],strict=True):
                weight*=z if bit else 1-z
            total+=weight
            q=responses[-2:]
            first+=weight*q
            second+=weight*np.outer(q,q)
    mu=first/total
    return mu,second/total-np.outer(mu,mu)


def history():
    b=c.Belief()
    for w,y in (([1,0,3],0),([4,9,3,11,5],1),([19,3,2],0)):
        b.observe(c.mask_answer(w),y)
    return b


class Tests(unittest.TestCase):
    def test_joint_information(self):
        a=[[0,1,2],[3,4,5],[6,7,8]]
        b=[[0,2,3],[1,4,5],[6,7,8]]
        for k in ('Choose','Revise'):
            def count(sets,w):
                return sum(s.raw(k,sets,j,w) for j in range(3))
            for i in range(10):
                self.assertEqual(count(a,[2*i+1]),count(b,[2*i+1]))
            self.assertEqual([count(t,[0,3]) for t in [a,b]],[0,1])
            family=[a[0],a[0],a[1]]
            for mask in c.TRIPLES:
                w=[2*j+1 for j in range(10) if j not in mask]
                self.assertEqual(3-count(family,w),family.count(list(mask)))
                self.assertEqual(count(family,w),count(family,w+[w[-1]]*5))

    def test_gram(self):
        matrix,_=c.gram()
        for a,b in [(0,1024),(1,1),(1,1025),(23,15),(1023,1023),(1023,1031),
                    (32,1057),(1024+43,1024+85),(2047,2047),(2047,1023)]:
            self.assertAlmostEqual(matrix[a,b],paired_events(a,b),places=12)

    def test_moments(self):
        words=[[1,0,3],[4,9,3,11,5],[19,3,2],[15,5,4],[9,0,8,3]]
        first,cov=grouped(words,[0,1,0])
        mu,second,_=history().moments()
        p=np.stack([c.mask_answer(x) for x in words[-2:]])
        np.testing.assert_allclose(p@mu,first,atol=2e-12)
        np.testing.assert_allclose(p@second@p.T,cov,atol=2e-12)

    def test_utility(self):
        b=history()
        mu,cov,_=b.moments()
        _,K=c.gram()
        q,order,d,p,score,bill=c.design(mu,cov,np.arange(10,dtype=np.int32),4,b.work)
        expected=0.
        for a,chance in [(0,1-p),(1,p)]:
            future=history()
            future.observe(d,a)
            expected+=chance*(future.moments()[1]*K).sum()
        self.assertAlmostEqual(score,float((cov*K).sum()-expected),places=11)
        # Verify that the selected flags maximize utility for the winning
        # order by explicit enumeration of every legal nonzero flag pattern.
        vectors=[]
        for flags in range(1,65536):
            length=(flags.bit_length()+1)//2
            if length+(((flags>>1)^flags)&0x5555).bit_count()<=8:
                vectors.append(c.mask_answer(c.order_word(order,flags)))
        self.assertEqual(len(vectors),bill[-1])
        mat=np.stack(vectors)
        probs=mat@mu
        active=(probs>1.e-13)&(probs<1-1.e-13)
        val=mat[active]@cov
        best=np.max(np.sum((val@K)*val,axis=1)/(probs[active]*(1-probs[active])))
        self.assertAlmostEqual(score,best,places=10)
        self.assertEqual(c.mask_answer(q).tolist(),d.tolist())

    def test_unpruned_pair(self):
        # Arbitrary non-buyer tape. Check every two-slot replacement with
        # the full 2,048 x 2,048 kernel, bypassing the native lower bound.
        rng=Random(90521)
        x=[[]]+[[rng.randrange(20) for _ in range(rng.randint(0,8))] for _ in range(15)]
        sets=[[0,2,4],[1,4,8],[2,5,7]]
        y=[1^s.raw('Revise',sets,rng.randrange(3),w) for w in x]
        rules,bill=c.fit(x,y)
        self.assertTrue(bill['converged'])
        self.assertEqual(c.fit(x,[1-v for v in y])[0],rules)
        belief=c.Belief()
        for w,t in zip(x[1:],y[1:]):
            belief.observe(c.mask_answer(w),1-t)
        K,_=c.gram()
        h=K[:,c.BASE]@belief.moments()[0]
        codes=np.array(list(map(s.member,rules)))
        for a,b in combinations(range(6),2):
            fixed=np.delete(codes,[a,b])
            line=K.diagonal()-12*h+2*K[fixed].sum(axis=0)
            full=line[:,None]+line[None,:]+2*K
            self.assertLessEqual(full[codes[a],codes[b]]-full.min(),2.e-12)
        self.assertEqual(bill['pair_pruned']+bill['pair_direct'],bill['pair_candidates'])


if __name__=='__main__':
    unittest.main()
