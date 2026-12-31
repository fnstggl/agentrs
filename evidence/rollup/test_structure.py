import unittest
from itertools import combinations
from lab.compose_log import schedule
from .source import systems
from .structure import support,possible,key,parts


def traverse(t):
    """Place a node when all of its children have been placed."""
    parents = {}
    def visit(t,path):
        if type(t) is list:
            parents[path] = len(t)-1
            for j,x in enumerate(t[1:]):
                visit(x,path+(j,))
    visit(t,())
    out = set()
    def walk(remaining,done,unary):
        if not remaining:
            if len(set(unary))==2:
                out.add(unary)
            return
        for p in remaining:
            if all(p+(i,) not in remaining for i in range(parents[p])):
                window = parents[p]==1
                walk(remaining-{p},done+int(not window),unary+(done,) if window else unary)
    walk(set(parents),0,())
    return out


class Syntax(unittest.TestCase):
    def test_commutation(self):
        self.assertEqual(key(['min',1,2]),key(['min',2,1]))
        self.assertNotEqual(key(['sub',1,2]),key(['sub',2,1]))
        self.assertEqual(len(parts(['add',['lag',1],['lag',1]])),2)

    def test_orders(self):
        for g in range(16):
            for k in ('branch','path'):
                t = systems(g)[k][0]
                self.assertEqual(possible(t),traverse(t))
                info = support(t)
                _,forest,stages = schedule()
                self.assertEqual(info['slots'],[i for i in range(len(stages))
                    if forest[i][-1]==info['duplicate'] and tuple(sorted(stages[i])) in info['allowed']])
                self.assertTrue(possible(t)<=set(combinations(range(7),2)))

    def test_ineligible(self):
        self.assertEqual(possible(['add',['lag',1],['delta',2]]),set())
        self.assertEqual(possible(['lag',['add',['delta',2],1]]),{(0,1)})
