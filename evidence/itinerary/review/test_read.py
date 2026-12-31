"""Artificial pages for the independent itinerary readers."""
from collections import Counter
from itertools import product,permutations
import unittest
import numpy as np
if __package__:
    from . import read_pages as p, read_buy
else:
    import read_pages as p, read_buy


class Pages(unittest.TestCase):
    def test_digit(self):
        cols=np.array(list(product(range(4),repeat=4)))
        pages=np.zeros((256,1,25),int)
        pages[:,0,1:5]=cols
        code=p.inputs(pages)[:,0]
        self.assertEqual(len(set(code)),256)
        np.testing.assert_array_equal(np.array(p.TABLE).reshape(-1,4)[code],cols)

    def test_two_pages(self):
        a=[0]+[2]*24
        b=[0]+p.IDENTITY
        c=[0]+[3]*24
        x=[[a,b],[b,b],[b,c]]
        scripts=p.trials(x)
        for law,answer in ((0,[0,1]),(1,[2,2])):
            item=p.encode([law,[2,3,1]*6])
            q=p.execute(item,[scripts],Counter())[0].reshape(-1,2)
            self.assertEqual(q.tolist(),[answer,[0,1],[3,3]])
        self.assertEqual(p.forecast([0,[]],x).tolist(),[[0,1]]*3)
        self.assertEqual(p.forecast([-1,[]],x).tolist(),[[0,0]]*3)
        self.assertEqual(p.head(np.zeros(4,int),[2,3,3,2]),(2,2))

    def test_alias(self):
        # Every permutation of four has twelfth power identity.
        for col in permutations(range(4)):
            step=np.array(col)
            state=np.arange(4)
            for _ in range(12):
                state=step[state]
            self.assertEqual(state.tolist(),list(range(4)))
        # Consequently 0^12 1^6 and 1^18 agree on all permutation pages.
        # A legal final constant first column breaks that agreement.
        trial=[[[1]+p.IDENTITY,[1]+[0]*4+p.IDENTITY[4:]]]
        for handoff in (0,1):
            self.assertEqual(p.forecast([handoff,[0]*12+[1]*6],trial).tolist(),[[0,0]])
            self.assertEqual(p.forecast([handoff,[1]*18],trial).tolist(),[[1,2]])
        # Over all pages f^15=f^3, so x^15 y^3 and x^3 y^15 agree everywhere.
        for col in product(range(4),repeat=4):
            step=np.array(col)
            a=np.arange(4)
            for _ in range(3):
                a=step[a]
            b=a
            for _ in range(12):
                b=step[b]
            self.assertEqual(a.tolist(),b.tolist())

    def test_negative(self):
        for bad in ([True,[3]*18],[1,[0]],[0,[6]],[-1,[0]]):
            with self.assertRaises(ValueError):
                p.encode(bad)
        a=p.encode([1,[0]*18])
        a['charge']-=1024
        with self.assertRaises(ValueError):
            p.execute(a,[],Counter())
        self.assertTrue(p.eligible(dict(kib=524288,cpu=5.,wall=6.)))
        self.assertFalse(p.eligible(dict(kib=524288,cpu=5.001,wall=4.)))
        self.assertFalse(p.eligible(dict(kib=524289,cpu=3.,wall=3.)))

    def test_study_mutations(self):
        # Only the existing first measured tape. Reject tampered answers or seals.
        if not (p.ROOT/'buy-isolate.json.gz').exists():
            self.skipTest('run as itinerary.review.test_read after installing the reader')
        t=p.read(p.ROOT,'buy-isolate')[0]
        read_buy.verify(t,'isolate')
        t['seals'][5]='00'*32
        with self.assertRaises(ValueError):
            read_buy.verify(t,'isolate')
        t=p.read(p.ROOT,'buy-isolate')[0]
        t['y'][12][0]^=1
        with self.assertRaises(ValueError):
            read_buy.verify(t,'isolate')


if __name__=='__main__':
    unittest.main()
