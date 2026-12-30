from itertools import product
from unittest import TestCase
from lab.returns import Assignments,Exhausted
from .access import separator,equivalent_count,reconstruct
from .inverse import Belief,build,solve


class Synthesis(TestCase):
    def test_shared_returns(self):
        b=Belief(2,2)
        self.assertEqual(b.observe([0,0],0),[12,4])
        self.assertEqual(b.count(),12)
        self.assertEqual(b.forecast([0]),[8,4])
        self.assertEqual(b.forecast([0,0,0]),[8,4])
        vals=[b.export(i)[0] for i in range(12)]
        self.assertEqual(len(set(map(tuple,vals))),12)
        self.assertEqual({(v[0],v[2]) for v in vals},{(0,0),(1,0),(0,1)})
        self.assertEqual(separator(b)[0],[0])

    def test_empty(self):
        rows=[[[1],1],[[1,0],0],[[0,0],1]]
        out=solve(2,2,rows,[[1,0]])
        self.assertTrue(out['complete'])
        self.assertEqual(out['count'],0)
        self.assertIsNone(out['witness'])
        self.assertEqual(out['forecasts'],[[0,0]])

    def test_static(self):
        with self.assertRaises(ValueError):
            equivalent_count([9],2,1,False)
        rows=[[[0],1],[[0,0],0]]
        self.assertEqual(solve(2,2,rows,[],False)['count'],0)
        self.assertEqual(solve(2,2,rows,[],True)['count'],4)

    def test_oversize(self):
        out=solve(4,24,[],[[0]])
        self.assertEqual(out['count'],4**96)
        self.assertEqual(out['forecasts'],[[4**95]*4])
        self.assertGreater(out['count'],2**64)
        for bad in [[-1],[1.5],[False],[],[2]]:
            with self.assertRaises(ValueError):
                solve(2,2,[],[bad])

    def test_stop(self):
        for order in (list(range(6)),list(range(5,-1,-1))):
            r=solve(3,2,[[[1,0],2]],[[0,1]],limit=2,order=order)
            self.assertEqual([r[k] for k in ('complete','count','witness','forecasts')],[False,None,None,None])
        no=Assignments(6,3,capacity=2)
        with self.assertRaises(Exhausted):
            no.separate(1,1)

    def test_prefix_and_identity(self):
        rows=[[[0,0],1],[[1],2],[[0,0,1],0],[[1,1,0],2]]
        logs=[]
        for end in (0,1,2,0):
            b=Belief(3,2)
            for w,y in rows+[[[0,1,1],end]]:
                b.observe(w,y)
            logs.append((b.log,b.count(),b.meter()))
        self.assertEqual(logs[0],logs[-1])
        self.assertTrue(all(v[0][:-1]==logs[0][0][:-1] for v in logs))
        self.assertGreater(len({v[1] for v in logs}),1)

    def test_reachable(self):
        for table in product(range(2),repeat=6):
            p=build(table,2,3)
            candidate,rows=reconstruct(2,3,lambda word:p.run(word)[-1])
            self.assertLessEqual(len(rows),6)
            b=Belief(2,3)
            for w,y in rows:
                b.observe(w,y)
            self.assertEqual(b.count(),equivalent_count(table,2,3))
            self.assertTrue(b.space.includes(b.root,candidate))
            self.assertIsNone(separator(b))
            self.assertEqual(candidate,b.export()[0])
