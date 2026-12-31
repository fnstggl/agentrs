"""Synthetic exhaustive checks of the alternate pulse sampler."""
from itertools import product
import unittest
import numpy as np
if __package__:
    from . import matched_read as q
else:
    import matched_read as q


def scalar(law,column,word):
    x=list(range(0,12,2))
    locked=set()
    for cmd in word[:5]:
        next_site=[(v+(d if cmd and j not in locked else 0))%13
                   for j,(v,d) in enumerate(zip(x,column,strict=True))]
        touch={i for i,v in enumerate(next_site) if next_site.count(v)>1}
        if law==1:
            for i in touch:
                next_site[i]=x[i]
        if law==2:
            locked=touch-locked
        x=next_site
    return sum((t-word[-1])%13 <4 for t in x)


class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table=q.menu(q.replies())
        cls.open=[[0,0,0,0,0,p] for p in (0,9)]

    def test_enumerate_one(self):
        # Observe only command 3. All three other columns are unconstrained.
        x=self.open+[[3 if m>>t&1 else 0 for t in range(5)]+[(5*m)%13]
                     for m in [31,3,7,5,1,4,19,28,2,25,27,17,20,6]]
        answer=[(scalar(2,(1,-1,0,1,1,-1),w)+6)%7 for w in x]
        compatible=[]
        for mode in range(3):
            permitted=[]
            for j,column in enumerate(product((-1,0,1),repeat=6)):
                self.assertEqual(tuple(q.COL[j]),column)
                if all((scalar(mode,column,w)+6)%7==r for w,r in zip(x,answer,strict=True)):
                    permitted.append(j)
            compatible.append(permitted)
        for draws in np.random.default_rng(381767).random((20,5)).tolist():
            sizes,masses,choice,idx=q.sample(self.table,x,answer,draws)
            self.assertEqual(sizes,[[729,729,len(v),729] for v in compatible])
            self.assertEqual(masses,[729**3*len(v) for v in compatible])
            self.assertEqual(choice,np.searchsorted(np.cumsum(masses),draws[0]*sum(masses),'right'))
            selected=compatible[choice]
            self.assertEqual(idx[2],selected[int(draws[3]*len(selected))])
            self.assertEqual([idx[t] for t in [0,1,3]],[int(draws[t+1]*729) for t in [0,1,3]])

    def test_boundary_and_zero_law(self):
        # Columns 0 and 728 carry mass in two laws. The second law has none.
        lookup={(1,0,0):((1<<728)+1,0,(1<<728)+1)}
        x=self.open+[[1,0,0,0,0,0]]*14
        y=[2,1]+[0]*14
        _,_,law,columns=q.sample(lookup,x,y,[.5,.5,0,0,0])
        self.assertEqual((law,columns),(2,[728,0,0,0]))
        _,_,law,columns=q.sample(lookup,x,y,[0,0,0,0,0])
        self.assertEqual((law,columns),(0,[0,0,0,0]))
        with self.assertRaises(ValueError):
            q.sample({(1,0,0):(0,0,0)},x,y,[0]*5)

    def test_exclude_future(self):
        x=self.open+[[1,0,1,0,1,3]]*14
        y=[2,1]+[1]*14
        for bad in (x+x[:1],x[:-1]+[[1,2,0,1,0,0]],x[:-1]+[[0]*6]):
            with self.assertRaises(ValueError):
                q.sample(self.table,bad,y,[.2]*5)
        with self.assertRaises(ValueError):
            q.sample(self.table,x,y+[1],[.2]*5)


if __name__=='__main__':
    unittest.main()
