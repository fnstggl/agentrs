"""Reduced complete checks of the interval and squared-error inequalities."""
from fractions import Fraction as F
from itertools import combinations,product
import unittest
if __package__:
    from . import interval_bound as b
else:
    import interval_bound as b


def simulate(edges,posted,word):
    state=0
    y=[]
    for v in word:
        d=v^state
        fires=any((e&d)==e for e in edges)
        if fires or not posted:
            state=v
        y.append(int(fires))
    return y


def impurity(u,v):
    return F(u*v,u+v) if u+v else F(0)


class Checks(unittest.TestCase):
    def test_bin_floor(self):
        for n,m in product(range(1,13),repeat=2):
            for d in range(min(n,m)+1):
                price=min(impurity(n-i,j)+impurity(i,m-j)
                          for i,j in product(range(n+1),range(m+1)) if d<=i+j<=n+m-d)
                self.assertEqual(price,b.bin_floor(n+m,min(n,m),d))

    def test_packing(self):
        self.assertEqual(len(b.separate([(0,1),(1,2),(1,3)])),1)
        self.assertEqual(len(b.separate([(0,3),(1,1),(2,3),(3,3)])),2)
        # On Posted a mistake can alter later references without
        # further mistakes. Overlapping witnesses cannot be summed.
        self.assertEqual(list(b.clauses([1,2,4,1],[0,1,0,0],True)),
                         [(0,0,1,0),(0,1,2,1),(1,2,6,0),(1,3,3,0)])

    def test_small_all(self):
        words=list(product(range(8),repeat=3))
        universe=(3,5,6)
        policies=[(edges,post) for k in range(1,4) for edges in combinations(universe,k)
                  for post in [False,True]]
        replies={(e,p):[simulate(e,p,w) for w in words] for e,p in policies}
        for (graph,posted),bits in replies.items():
            bounds=b.forcing(words,bits,posted,graph,universe)
            self.assertGreater(min(bounds.values()),0)
            for (other,law),test in replies.items():
                if other==graph and law==posted:
                    continue
                errors=sum(a!=v for y,z in zip(bits,test) for a,v in zip(y,z))
                key='opposite_rule' if law!=posted else (
                     'extra' if set(other)-set(graph) else 'missing')
                complement='complement_'+('opposite_rule' if law!=posted else 'same_rule')
                self.assertGreaterEqual(errors,bounds[key])
                self.assertGreaterEqual(3*len(words)-errors,bounds[complement])

    def test_no_information(self):
        words=[[0]*5]
        self.assertEqual(min(b.forcing(words,[[0]*5],False,[3]).values()),0)


if __name__=='__main__':
    unittest.main()
