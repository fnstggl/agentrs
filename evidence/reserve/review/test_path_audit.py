"""Counterexamples against incorrect first-offer and contraction arithmetic."""
from itertools import combinations_with_replacement,product
import unittest
import numpy as np

if __package__:
    from . import path_audit as p
else:
    import path_audit as p


def brute(edges,fill):
    possible=0
    for choices in product((0,1),repeat=len(edges)):
        trial=[e for e,take in zip(edges,choices) if take]
        if len(trial)<=possible:
            continue
        if all(any(len(set(assign))==len(trial) and fail not in assign
                   for assign in product(*trial)) for fail in ([-1] if fill else range(4))):
            possible=len(trial)
    return possible


class Path(unittest.TestCase):
    def test_rank(self):
        # Distinct role edges can repeat when a role occurs more than once.
        edges=[(a,b) for a,b in p.PAIRS if b<4]
        for many in combinations_with_replacement(edges,5):
            for fill in (False,True):
                self.assertEqual(p.rank(many,fill),brute(many,fill))

    def test_offer(self):
        e=list(range(24))
        focus=7
        costs={k:0 for k in [focus]+list(range(24,45))}
        aid=np.zeros((24,24))
        aid[focus,1]=aid[1,focus]=2.0
        zero=p.offer(e,focus,costs,aid,[0.,0,20,64,5],.35)
        self.assertEqual(zero[0],[8,7,7,1/22,1/22])
        self.assertEqual(zero[1],zero[2])
        aid[focus,2]=aid[2,focus]=-1.5
        live=p.offer(e,focus,costs,aid,[.45,0,20,64,5],.35)
        self.assertEqual(live[0][1:3],[7,7])
        self.assertNotEqual(live[0][3],live[0][4])

    def test_sign_and_roles(self):
        x=[[0]*14,[1,2,3,4,5,5,3,7,4,2,1,0,0,0]]
        y=[[0]*14,[1,1,1,1,1,1,0,0,1,1,0,0,0,0]]
        z=p.features(x,y)
        self.assertTrue(np.array_equal(z,p.features(x,[[1-v for v in w] for w in y])))
        rename=[[25-r if r else 0 for r in w] for w in x]
        self.assertTrue(np.array_equal(z,p.features(rename,y)[::-1,::-1]))
        self.assertEqual(z.shape,(24,24,60))
        self.assertEqual(z[2,4,26],0.)
        self.assertAlmostEqual(z[2,4,33],np.log(2),places=6)

    def test_witness(self):
        x=[[0],[1,11,3,13,0]]
        y=[[1],[0,1,0,1,1]]
        encoded='ABCDEFGHIJABCDEFGHIJABCD'
        p.singleton_ok([[0,0,0,encoded]],x,y)
        y[1][1]=0
        with self.assertRaisesRegex(ValueError,'acceptance'):
            p.singleton_ok([[0,0,0,encoded]],x,y)


if __name__=='__main__':
    unittest.main()
