"""Solver regression cases use no equipment or scored trajectories."""
from math import comb
import unittest
from unittest.mock import patch
import numpy as np

if __package__:
    from . import inverse as t
else:
    import inverse as t


def fixture():
    words=[[[0,1]]*6,[[0,1]]*5+[[24,1]]]
    for k in range(30):
        words.append([[(7*k+9*j+3*k*j)%25,1+(k+j*j)%3] for j in range(6)])
    return words


class Inverse(unittest.TestCase):
    def test_rounding(self):
        for d in (8,16,32,48,64,634,1000,1001,1472):
            y=np.arange(1001)
            # Check all reachable meter readings, including exact ties.
            nums=np.arange(d+1)
            observed=np.rint(nums*1000/d).astype(int)
            _,first,last=t.totals(observed,d,d)
            if d>1000:
                self.assertTrue(np.array_equal(np.unique(observed),y))
            for k in range(d+1):
                self.assertLessEqual(first[0,k],k)
                self.assertLessEqual(k,last[0,k])
                self.assertEqual(round(1000*int(first[0,k])/d),observed[k])
                self.assertEqual(round(1000*int(last[0,k])/d),observed[k])

    def test_worlds(self):
        # No distinction within one paid signature. Every set and assignment
        # of eight independent integer weights remains possible.
        matrix=np.array([[0]*10,[1]*10])
        stats={}
        profiles,groups=t.snap_search(matrix,np.array([0,1000]),stats)
        self.assertEqual(len(groups),1)
        self.assertEqual(len(profiles),57)
        self.assertFalse(stats['capped'])
        self.assertEqual(stats['worlds'],comb(10,8)*8**8)

    def test_weighted_ambiguity(self):
        m=np.eye(8,dtype=int)
        matrix=np.vstack([np.zeros(8,int),np.ones(8,int),m])
        matrix=np.column_stack([matrix,matrix[:,1],matrix[:,4]])
        weights=np.arange(1,9)
        y=np.rint(1000*matrix[:,:8]@weights/36).astype(int)
        stats={}
        answers,groups=t.snap_search(matrix,y,stats)
        self.assertEqual(len(groups),8)
        self.assertEqual(stats['worlds'],4)
        self.assertEqual(len(answers),1)
        self.assertFalse(stats['capped'])
        with patch.object(t,'LIMIT',1):
            t.snap_search(matrix,y,stats)
        self.assertTrue(stats['capped'])

    def test_controls(self):
        for flip in (False,True):
            rows=[[w,abs(1000*flip-round(1000*w[-1][0]/24))] for w in fixture()]
            self.assertEqual(t.fit(rows)[0],[(568,1.)])
            rows[1][1]=rows[0][1]
            with self.assertRaisesRegex(ValueError,'anchors'):
                t.fit(rows)

    def test_fit(self):
        words=fixture()
        for cols in ([0,3,64,152,250,324,456,467],[468,476,491,503,525,540,552,567]):
            weights=np.arange(1,9)
            y=np.rint(1000*t.design(words)[:,cols]@weights/(t.MAX[cols]@weights)).astype(int)
            rows=[[w,int(v)] for w,v in zip(words,y)]
            work=0
            for n in (16,32):
                spec,stats=t.fit(rows[:n])
                self.assertEqual(t.fit(rows[:n]),(spec,stats))
                self.assertTrue(1<=len(spec)<=16)
                self.assertAlmostEqual(sum(w for j,w in spec),1.)
                self.assertTrue(all(w>0 and 0<=j<=568 for j,w in spec))
                self.assertTrue(stats['slide_unknown'])
                work+=stats['words']
            self.assertLessEqual(work,10000000)


if __name__=='__main__':
    unittest.main()
