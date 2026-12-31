"""Small fixtures for the separate verifier. Requires VERIFY_THREE_LIB."""
from itertools import product
import unittest
import numpy as np
if __package__:
    from . import held_check as h
else:
    import held_check as h


class Check(unittest.TestCase):
    def test_population(self):
        for one,two in [((9,1023),(9,7)),((25,7),(17,11)),((21,11),(45,13))]:
            mass=0
            for n in (1,2,3):
                mass+=sum(h.p.answer(*one,w)*h.p.answer(*two,w)
                          for w in product(range(20),repeat=n))/20**n
            self.assertAlmostEqual(h.interaction(one,two,1,3),mass/3)

    def test_all_ordered_routes(self):
        rng=np.random.default_rng(941)
        for n in (1,6,16,32):
            data=rng.integers(0,2,(n,5),dtype='i1')
            data[:,2]=data[:,1]
            labels=data[:,0]
            a=h.c.moments(data,labels,1)[0]
            expected=np.zeros(5)
            for t in product(range(5),repeat=3):
                counts=(data[:,t]==labels[:,None]).sum(axis=1)
                expected[t[0]]+=np.prod(counts/3.)/125.
            np.testing.assert_allclose(a[1],expected,rtol=2.e-14,atol=0)
            np.testing.assert_array_equal(a[0],(data==labels[:,None]).all(axis=0)/5)
            self.assertFalse(h.c.moments(np.zeros_like(data),[1]*n,1).any())

    def test_repair(self):
        # Squared error under an identity metric. One wrong vote in the start.
        prior=np.full(h.N,0.)
        prior[:6]=1./6
        record=dict(start=list(range(6)),edits=[],v=list(range(6)),comparisons=6*7,loss=0.)
        g=np.eye(h.N)
        h.exercise(record,1,g,prior,prior,np.arange(7),h.Counter())
        record['start'][3]=6
        with self.assertRaisesRegex(ValueError,'proposal start'):
            h.exercise(record,1,g,prior,prior,np.arange(7),h.Counter())

    def test_cut_control(self):
        before=[[9,1023],[25,7],[9,7]]
        idx,arms=h.intervene(before)
        self.assertEqual(idx,[1,2])
        self.assertEqual(arms['restore'],before)
        for w in product(range(6),repeat=3):
            self.assertEqual([h.p.answer(*t,w) for t in before],
                             [h.p.answer(*t,w) for t in arms['sham']])
        word=[1]+[2]*11
        self.assertEqual(sum(h.p.answer(*t,word) for t in before),3)
        self.assertEqual(sum(h.p.answer(*t,word) for t in arms['cut']),1)

    def test_nominations(self):
        w=np.full((4,25),1/25.)
        w[0,21:25]+=.01
        roles=h.assignments(w)
        self.assertEqual(roles['initial'],(2,[0,1]))
        self.assertEqual(roles['same_initial'],(2,[10,11]))
        self.assertEqual(roles['fresh'],roles['live'])


if __name__=='__main__':
    unittest.main()
