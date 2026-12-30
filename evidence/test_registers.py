import unittest
from random import Random
from collections import Counter
from lab import registers as R
from lab.reg_controls import markov,last,bank
from lab.graph import Program

class Registers(unittest.TestCase):
    def test_agreement(self):
        r=Random(8)
        words=[[r.randrange(16) for _ in range(19)] for _ in range(13)]
        graphs=[tuple(tuple(r.randrange(4) for _ in range(16)) for _ in range(i))
                for i in range(5)]
        for graph,states in zip(graphs,R.predictors(graphs,words)):
            lookup=[r.randrange(4) for _ in range(1<<len(graph))]
            p=Program.load(R.export(graph,lookup))
            for w,s in zip(words,states):
                self.assertEqual(list(R.states(graph,w)),s.tolist())
                self.assertEqual(p.run(w),[lookup[x] for x in s])
    def test_refit(self):
        d=[[[0,1,0,1],[3,2,3,2]]]
        self.assertEqual(R.refit(R.BASE,d),[3,2])
        self.assertEqual(last(markov(d),[0,1,0]),3)
        bill=Counter()
        bank([d],bill)
        self.assertEqual(bill['evaluations'],28922)
    def test_conservation(self):
        c=Counter()
        d=[[[1,2],[0,1]]]
        R.search([R.BASE,()],[d],88,3,c)
        self.assertEqual(c['evaluations'],3*396)
        self.assertEqual(c['transitions'],3*396*2*4)
        self.assertGreater(c['rejected'],0)
