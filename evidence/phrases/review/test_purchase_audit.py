import unittest
from collections import Counter
from itertools import product

if __package__:
    from . import purchase_audit as p
else:
    import purchase_audit as p


class Readback(unittest.TestCase):
    def test_witness_and_spaces(self):
        r=[set(),{2},{1}]
        self.assertEqual(p.quote('optimal',r,[1,2]*2),[4,1,3,2])
        self.assertEqual(p.quote('suffix',r,[1,2]*2),[4,1,3,4])
        for k in p.MODES:
            self.assertEqual(p.quote(k,r,[1,2,0,2,1]),[4,1,4,4,1])

    def test_masks_exhaustive(self):
        # Every directed graph on two letters with loops, all 5-letter
        # binary words. Only exercise local predicates, not the row-size prior.
        edges=list(product([1,2],repeat=2))
        wire=[p.address(a,b) for a,b in edges]
        examples=[]
        for b in range(16):
            r=[set(),set(),set()]
            for j,(a,c) in enumerate(edges):
                if b>>j&1:
                    r[a].add(c)
            examples.append((r,dict(zip(wire,[(b>>j)&1 for j in range(4)]))|{576:0}))
        for mode in p.MODES:
            for w in product([1,2],repeat=5):
                quotes=[p.quote(mode,r,w) for r,_ in examples]
                for target in {tuple(y) for y in quotes}:
                    terms=p.predicates([w],[target],mode)
                    for (_,table),obs in zip(examples,quotes):
                        valid=all(mask>>sum(table[k]<<j for j,k in enumerate(keys))&1
                                  for keys,mask in terms)
                        self.assertEqual(valid,tuple(obs)==target)

    def test_balance_and_quota(self):
        x=[[1,j] for j in range(1,14)]
        d=[[4,1] for _ in x]
        for mode in p.MODES:
            flags,_=p.restrict(x[:-1],d[:-1],mode)
            self.assertEqual(flags[0].tolist(),[1]*12+[0]*12)
            self.assertIsNone(p.restrict(x,d,mode))
            self.assertIsNone(p.restrict([[0,1]],[[4,1]],mode))

    def test_tournament(self):
        matrices,laws=p.sample(p.np.random.default_rng(781),
                               p.beliefs([[1,2],[2,3]],[[4,1],[4,4]]))
        self.assertTrue(matrices[:,1,2].all())
        self.assertFalse(matrices[:,2,3].any())
        words=[[1,2,1,2,0,3],[0,1,2,3,2,1]]
        expected=[]
        for m,k in zip(matrices,laws):
            r=[set(row.nonzero()[0]) for row in m]
            expected.append([p.quote(k,r,w) for w in words])
        self.assertEqual(expected,p.tournament(matrices,laws,words).tolist())

    def test_tampering(self):
        # Synthetic all-singleton control. Recompute the seals for each
        # mutation so a well-formed but false claim cannot pass by digest.
        def control(which):
            x=p.OPEN.copy()+p.fixed()['tour'].copy()
            y=[[4]*28 for _ in x]
            work=[{} for _ in x]
            if which=='answer':
                y[15][8]=3
            if which=='excess':
                x[8]=[25]*28
            if which=='policy':
                x[7]=x[3]
            if which=='log':
                work[3]['bogus']=1
            log=[dict(before=p.digest([x[:j],y[:j],w,work[j]]),work=work[j])
                 for j,w in enumerate(x)]
            prices={'16':p.prices(16),'32':p.prices(32)}
            if which=='fee':
                prices['16']['actions']-=1
            data=dict(x=x,y=y,log=log,prices=prices,sha=p.digest([x,y]))
            core=dict(g=438800,k='Line',cost={})
            t=dict(**core,**data)
            repeat=dict(**core,actions=int(which=='replay'),sha=t['sha'],replay=p.digest(data))
            p.check_tape(t,repeat,'tour',Counter())
        control(None)
        for c in ('answer','log','fee','policy','excess','replay'):
            with self.subTest(c=c),self.assertRaises(ValueError):
                control(c)


if __name__=='__main__':
    unittest.main()
