"""Constructed checks of fallback, replay and sample multiplicities."""
from itertools import islice
import unittest
import numpy as np
if __package__:
    from . import late_check as review
else:
    import late_check as review


class TestLate(unittest.TestCase):
    def test_distinct_and_fallback(self):
        rows=np.array([[0,1,1],[0,1,1],[1,1,1],[0,2,20],[0,1,2],[1,3,1]])
        top,plain,random=review.rank(rows,[2,2,0,5,0,3])
        self.assertEqual(top,[review.labels(rows[i]) for i in (2,5,3,4,0)])
        self.assertEqual(plain,[review.labels(rows[i]) for i in (2,4,0,5,3)])
        self.assertEqual(random,[review.labels(rows[i]) for i in (0,2,3,4,5)])
        exhausted=dict(take=None)
        self.assertNotEqual(review.survivor(random,exhausted,top[0]),
                            review.survivor(random,exhausted,random[0]))
        for m in (top[0],random[0]):
            self.assertEqual(review.survivor(random,dict(take=1),m),random[1])

    def test_distances(self):
        rows=np.array([[0,150,16],[0,150,16],[1,150,16],[0,13,1047],[1,115,9242]])
        mask=review.forms.TRUTH
        matrix=review.distances(rows)
        sums=np.zeros_like(matrix)
        for x,other in enumerate(islice(review.stream(18896350),256)):
            bits=[]
            for m,a,d in rows:
                A,D=mask[:,a],mask[:,d]
                def query(z):
                    if A[x]:
                        return not A[z%8*32+(z&24)+z//32]
                    return D[x] and A[z] and (not m or D[z])
                active=not m or D[x]
                bits.append([A[x],D[x],D[x] and not A[x],A[x] and active,not A[x] and active,
                             bool(m),query(x^31),query((x&224)+other%32)])
            B=np.array(bits)
            sums+=(B[:,None]!=B[None,:]).sum(axis=1)
        np.testing.assert_array_equal(matrix,sums)

    def test_replay_and_contradiction(self):
        x=[[453],[449]]+[review.signed.word(i if i%2 else 256+i) for i in range(30)]
        y=review.signed.replies(review.VM.LINEAR,x)
        u,v=review.substitute(x,y,{24,25})
        self.assertEqual(u[24:26],x[2:4])
        self.assertEqual(v[24:26],y[2:4])
        self.assertEqual(x[:24]+x[26:],u[:24]+u[26:])
        record,matrix=review.histories(x,y,32)
        self.assertEqual(matrix['none'],(x[:16],y[:16]))
        self.assertEqual(record['charges'],review.VM.charges(u))
        self.assertEqual(review.first(review.VM.LINEAR,x,y),0)
        y[26]^=1
        self.assertEqual(review.first(review.VM.LINEAR,x,y),27)


if __name__=='__main__':
    unittest.main()
