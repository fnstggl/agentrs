"""Synthetic challenges for the proposal reader and its native rank evaluator."""
import math
import random
import unittest

import numpy as np
from reserve.review import bench_search
if __package__:
    from . import guided_bank as b,guided_read as g
else:
    import guided_bank as b,guided_read as g

h=b.h


class Checks(unittest.TestCase):
    def setUp(self):
        rng=random.Random(138453)
        self.models=[h.model(mode,([(rng.randrange(10),) for _ in range(24)]
               if mode=='single' else rng.sample(h.PAIRS,24)))
               for mode in b.KINDS for _ in range(7)]
        self.x=list(h.OPEN)+[[rng.randrange(25) for _ in range(14)] for _ in range(30)]

    def test_physical_and_paid(self):
        for n,source in [(16,self.models[0]),(32,self.models[9]),(32,self.models[-1])]:
            x=self.x[:n]
            y=[list(h.display(h.play(w,source),1)) for w in x]
            decisions,counts=b.run(self.models,x,y)
            data=bench_search.observations(x,y)
            for j,m in enumerate(self.models):
                physical=h.evaluate(x,m)
                self.assertEqual(physical,decisions[j].tobytes())
                mistakes=sum(a!=z for a,z in zip(physical,h.evaluate(x,source)))
                objective=mistakes if m[0]=='single' else bench_search.objective(m,data)
                self.assertEqual([objective,mistakes],counts[j].tolist())
            flipped=[[1-z for z in word] for word in y]
            self.assertTrue(np.array_equal(b.facts(x,y),b.facts(x,flipped)))
            self.assertTrue(np.array_equal(counts,b.run(self.models,x,flipped)[1]))

    def test_representative(self):
        x=b.proxy.proxies()
        pred,_=b.run(self.models,x)
        scores=[int.from_bytes(h.evaluate(x,m),'little') for m in self.models]
        gaps=np.arange(len(scores))//5
        weights=[math.exp(-1.8*j) for j in gaps]
        expected=[sum((v^u).bit_count()*p for u,p in zip(scores,weights))/sum(weights) for v in scores]
        np.testing.assert_allclose(b.risks(pred,gaps),expected,atol=1.e-8,rtol=0)
        self.assertEqual(b.main_choice(self.models,gaps,False),min(range(5),key=expected.__getitem__))
        self.assertEqual(b.main_choice(self.models,gaps,True),0)

    def test_scores(self):
        guide=np.random.default_rng(12535).normal(size=(24,24))
        guide=guide+guide.T
        for m in self.models[7:]:
            value=sum(guide[i,k] for i,p in enumerate(m[1]) for k,q in enumerate(m[1])
                      if i!=k and set(p).intersection(q))/24
            self.assertAlmostEqual(b.affinity(m,guide),value)
        self.assertEqual(b.alt_choice(self.models,[0]*len(self.models),False,np.zeros_like(guide)),0)

    def test_corruption(self):
        code=b.CODES[:24]
        for entries in ([[1,0,0,code],[1,0,0,code]],[[2,0,0,'A'*24]],
                        [[0,0,0,'Z'*24]],[[1,3,0,code],[2,0,0,code]]):
            with self.assertRaises(ValueError):
                b.programs(entries)
        x=self.x[:16]
        y=[[0]*14 for _ in range(16)]
        wrong=dict(prefix=b.r.digest([x,y]),bank=[[1,0,0,code]])
        with self.assertRaisesRegex(ValueError,'bank deficit'):
            g.select({},0,'random',dict(x=x,y=y),16,wrong)
        with self.assertRaisesRegex(ValueError,'proposal arrays'):
            b.guide({},0,'random',x,y,dict(prior='noise',logits='bad',guide='bad'))
        with self.assertRaises(ValueError):
            b.run(self.models,[[25]])
        with self.assertRaises(ValueError):
            b.run(self.models,[[0],[1]],[[0],[2]])


if __name__=='__main__':
    unittest.main()
