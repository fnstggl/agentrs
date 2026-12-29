import unittest
from itertools import product
from lab.witness import solve,possible_labels
from lab.retain import replay,build
from lab.check_field import _answer,_labels,_measure

class TestRepair(unittest.TestCase):
    def test_latent(self):
        original=dict(graph=[[0,1,0,0],[0,1,0,0]],labels=[0,1])
        target=dict(graph=[[2,1,0,0],[0,1,0,0],[0,0,0,0]],labels=[0,1,0])
        rows=[_answer(target,list(w)) for w in product(range(4),repeat=4)]
        g,bank,bill=solve(original,rows)
        self.assertEqual(3,len(g))
        self.assertTrue(_measure(g,_labels(g,rows),target)[1])
        self.assertEqual(g,replay(original,build(original,g)))
        self.assertTrue(possible_labels(g,rows))
        self.assertFalse(possible_labels(original['graph'],rows))
        self.assertEqual(solve(original,rows,bank)[0],g)
        self.assertGreater(bill['expanded'],1)

    def test_relabel(self):
        a=dict(graph=[[0,1,1,1],[1,0,0,0]],labels=[2,1])
        g,_,b=solve(a,[([0,1],[0,0,2])])
        self.assertTrue(b['unchanged'])
        self.assertEqual(g,a['graph'])

    def test_reject(self):
        a=dict(graph=[[0]*4],labels=[0])
        with self.assertRaises(ValueError):
            solve(a,[([1],[0,1]),([1],[0,2])])
        _,_,b=solve(a,[([1],[0,1])],limit=1)
        self.assertTrue(b['fallback'])
