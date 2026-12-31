"""Positive and adversarial fixtures for observability and the flow solver."""
from itertools import combinations,product
import unittest
import numpy as np
if __package__:
    from . import choice_math as cm,flow_example as fe
    try:
        from . import flow
    except ImportError:
        from .. import flow
else:
    import choice_math as cm,flow,flow_example as fe


class Check(unittest.TestCase):
    def test_static_twins(self):
        record=cm.static_examples()
        self.assertEqual(record['mandatory'],154)
        self.assertNotEqual(*record['replies'])

    def test_sticky_contrasts(self):
        rng=np.random.default_rng(408562401)
        p=[rng.permutation(8).tolist() for _ in range(6)]
        pairs=list(combinations(range(8),2))
        ask=lambda w:cm.answer(p,w)
        for n in (1,2,3):
            for cmp in combinations(pairs,n):
                actual=cm.contrast(ask,cmp)
                expected=sum(all(row.index(a)<row.index(b) for a,b in cmp) for row in p)
                self.assertEqual(actual,expected)
        self.assertEqual(cm.contrast(ask,[(0,1),(1,2),(2,0)]),0)

    def test_intersection(self):
        p=list(range(8))
        masks=cm.domains([p,p])
        cm.verify(masks,(1<<7)-1)
        with self.assertRaises(ValueError):
            cm.verify(masks,1|(1<<7))

    def test_eligibility(self):
        q=[[1],[2,1],[0,1],[3],[3],[0,4,5]]
        self.assertEqual(flow.eligible(q),[247,253,206])
        with self.assertRaises(ValueError):
            flow.extend(q,252,[0,0,6,0,0,0,0,0])

    def test_forecast(self):
        rows=[[0,1,2,3,4,5],[1,0,2,3,4,5]]+[list(range(8)) for _ in range(4)]
        log=dict(starts=0,updates=0,subsets=0)
        fit=flow.optimise(rows,log)
        z=[]
        for a,b in product(((6,7),(7,6)),repeat=2):
            truth=[rows[0]+list(a),rows[1]+list(b),*rows[2:]]
            z.append(fe.quality(truth,fit)[0])
        self.assertAlmostEqual(log['expected'],sum(z)/len(z))
        self.assertAlmostEqual(log['expected'],log['bayes_bound'])

    def test_control_and_sticky(self):
        for c in range(8):
            p=list(range(c,8))+list(range(c))
            _,result,_=fe.trial([p]*6,c)
            self.assertEqual(result[16]['score'],1)
            tape,_,_=fe.trial([p]*6,c,True)
            self.assertTrue(all(2<=h.bit_count()<=5 for w in tape['x'][4:] for h in w))
            self.assertTrue(all(h&g not in (0,h,g)
                                for w in tape['x'][4:] for h,g in zip(w,w[1:])))
        fake=[[1]*3,[2]*3,[255]*3,[255]*3]
        values=[[6]+[0]*7,[0,6]+[0]*6,[0,6]+[0]*6,[6]+[0]*7]
        self.assertIsNone(flow.solve(fake,values)[0])

    def test_static(self):
        rng=np.random.default_rng(315094702)
        for _ in range(5):
            order=[rng.permutation(8).tolist() for _ in range(6)]
            fe.trial(order,int(rng.integers(8)))


if __name__=='__main__':
    unittest.main()
