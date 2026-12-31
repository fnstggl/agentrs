"""Reduced instances and deliberately corrupt practice records."""
import unittest
from itertools import product
from collections import Counter

if __package__:
    from . import practice_audit as p
else:
    import practice_audit as p


def brute(edges,fill,w):
    accepted=[]
    answers=[]
    for role in w:
        jobs=accepted+[role]
        ok=bool(role and all(any(v not in pick and len(set(pick))==len(pick)
                                for pick in product(*(edges[j-1] for j in jobs)))
                             for v in ([-1] if fill else range(4))))
        answers.append(int(ok))
        if ok:
            accepted=jobs
    return answers


class Practice(unittest.TestCase):
    def test_matching(self):
        edges=[(0,1),(1,2),(0,2),(2,3)]
        for fill in (True,False):
            for word in product(range(5),repeat=4):
                self.assertEqual(p.simulate(edges,fill,word),brute(edges,fill,word))
        self.assertEqual(p.simulate(edges,True,[1,2,2,4]),[1,1,1,1])
        self.assertEqual(p.simulate(edges,False,[1,2,3,4]),[1,1,0,1])

    def test_sign(self):
        (x,y),meta=p.regenerate(0,5)
        inverted=[[bit^1 for bit in w] for w in y]
        self.assertEqual(p.targets([x,y]),p.targets([x,inverted]))
        y[-1][3]^=1
        with self.assertRaisesRegex(ValueError,'incidence'):
            p.describe([x,y],meta,Counter())

    def test_changed_history(self):
        data,_=p.regenerate(3,7)
        d=p.digest(data)
        block=dict(part='train',h=3,units=[d],sha=p.digest([data]),prices=p.bill(32),
                   cpu=.1,wall=.2,kib=40)
        p.partition(block,3,'train',[7],None,Counter(),set())
        data[1][2][5]^=1
        block.update(units=[p.digest(data)],sha=p.digest([data]))
        with self.assertRaisesRegex(ValueError,'lock'):
            p.partition(block,3,'train',[7],None,Counter(),set())

    def test_unchanged_pair(self):
        self.assertEqual(p.related([[1,1,1,4,4],[5,6,0,6,5],[3,2,3,1,2]]),{(1,4),(5,6)})
        (x,y),_=p.regenerate(2,1)
        x[-1]=x[-2].copy()
        with self.assertRaisesRegex(ValueError,'sampling'):
            p.targets([x,y])

    def test_large(self):
        self.assertEqual(p.larger(),[14,14,17,14,14,18,17,14])


if __name__=='__main__':
    unittest.main()
