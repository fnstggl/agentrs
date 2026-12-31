"""Small exact-support checks for the independent rival."""
from itertools import permutations,product
from math import factorial
import random
import unittest

if __package__:
    from . import rival as r, rival_examples as f
else:
    import rival as r, rival_examples as f


class Cover(unittest.TestCase):
    def test_exact_multiplicities(self):
        # Force unanimous top five, then tally three pairwise comparisons
        # of the remaining three items. Every signature has one ranking.
        ranks=[list(range(5))+list(p) for p in permutations(range(5,8))]
        x=[[1]*3,[2]*3,[1,1,255],[2,2,255]]
        x+=[[(255<<i)&255]*3 for i in range(1,5)]
        x+=([[96]*3,[160]*3,[192]*3]*3)[:8]
        def profile(r):
            return (int(r.index(5)<r.index(6)),int(r.index(5)<r.index(7)),int(r.index(6)<r.index(7)))
        choices=[profile(v) for v in ranks]
        allowed=[t for t in product(range(6),repeat=6) if
                 all(sum(choices[i][j] for i in t)==3 for j in range(3))]
        y=[f.rotate(f.tally(0,ranks,q),3) for q in x]
        model,w=r.solve(x,y)
        self.assertEqual(w['exhausted'],1)
        self.assertEqual(w['surviving_ranks'],6)
        self.assertEqual(w['classes'],6)
        self.assertEqual(w['leaves'],len({tuple(sorted(t)) for t in allowed}))
        self.assertAlmostEqual(w['mass']*factorial(6),len(allowed),places=8)
        self.assertEqual(w['medoid_error'],0)
        self.assertGreaterEqual(w['estimate']+1e-10,w['medoid_estimate'])
        self.assertEqual(model[0],0)

    def test_alias(self):
        a,b=[0,1,2,3,4,5,6,7],[1,0,3,2,4,5,6,7]
        p,q=[a,b]+[a]*4,[a[:2]+b[2:],b[:2]+a[2:]]+[a]*4
        for mask in range(1,256):
            self.assertEqual(f.tally(0,p,[mask]),f.tally(0,q,[mask]))
        self.assertNotEqual(f.tally(1,p,[12,7,7]),f.tally(1,q,[12,7,7]))

    def test_protocol(self):
        rows=f.ranks_at(27344)
        for m in (0,1):
            for ranks in (rows,[rows[0]]*6,[list(range(8))]*6):
                top=f.tally(m,ranks,[255])
                adaptive,slot=r._test(top)
                self.assertEqual(int(f.tally(m,ranks,adaptive)[slot]==0),m)
                for two in ([[255]*3,adaptive],[[1,1,255],[2,2,255]],
                            [[1,255,255],[2,255,255]]):
                    x=r.OPEN+two
                    self.assertEqual(r._law(x,[f.tally(m,ranks,q) for q in x]),m)

    def test_costed_replay(self):
        ranks=f.ranks_at(71252)
        def ask(q):
            return f.rotate(f.tally(0,ranks,q),4)
        a=r.buyer(ask)
        self.assertEqual(f.seal(a),f.seal(r.buyer(ask)))
        self.assertEqual(a['work']['actions'],160)
        self.assertEqual(a['work']['readings'],256)
        self.assertEqual(a['work']['settings'],768)
        for n,(event,order) in enumerate(zip(a['events'],a['x'],strict=True)):
            self.assertEqual(event['before'],f.seal([a['x'][:n],a['y'][:n],order]))
        y=a['y'][:]
        y[3]=[0]*8
        with self.assertRaises(ValueError):
            r.solve(a['x'],y)

    def test_stress_chain(self):
        _,x,y=f.stress(271115,0)
        model,w=r.solve(x,y)
        self.assertFalse(w['exhausted'])
        self.assertEqual(w['chain'],1)
        self.assertEqual(w['chain_exact'],1)
        self.assertEqual(w['medoid_error'],0)
        self.assertGreaterEqual(w['pair_updates'],3328)
        self.assertTrue(all(f.tally(*w['medoid'],q)==reply for q,reply in zip(x,y)))


if __name__=='__main__':
    unittest.main()
