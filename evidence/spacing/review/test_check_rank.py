"""Exact inverse and disjointness challenges for the spacing certificates."""
from random import Random
import unittest
import numpy as np

if __package__:
    from . import check_rank as c
else:
    import check_rank as c


class TestRank(unittest.TestCase):
    def test_slack(self):
        for r in (2,4):
            a=np.diag([600]*(4-r)+[3 if r==2 else 6]*r)
            b=np.diag([600]*(4-r)+[4 if r==2 else 7]*r)
            singular=b.copy()
            singular[-1]=singular[-2]
            cases=[a,b,singular,b[:,[1,0,2,3]]]
            self.assertEqual(c.passing(cases,r).tolist(),[False,True,False,True])
            self.assertEqual([c.rational(m,r) for m in cases],[False,True,False,True])

    def test_equivalent_algorithms(self):
        r=Random(49127)
        batch=[[[r.randrange(817) for _ in range(4)] for _ in range(4)] for _ in range(64)]
        for n in (2,4):
            self.assertEqual(c.passing(batch,n).tolist(),[c.rational(m,n) for m in batch])

    def test_columns(self):
        self.assertEqual(c.misses([4,1,4,2,6,5,3]),3)
        self.assertEqual(c.misses([3,1,1,2]),0)
        self.assertEqual(c.misses([15,9]),1)

    def test_repeated_columns(self):
        q=1
        rng=Random(q*100+2)
        ids=rng.sample(range(120),120)
        data=dict(key=q,kind='Touch',pairs=[[ids[i:i+2],[]] for i in range(0,120,2)])
        data['pairs'][0][1]=[[0,1,2,3]]*2
        with self.assertRaises(ValueError):
            c.inspect(data,'pairs',2,np.zeros((120,128),int),np.ones((2,128),int))


if __name__=='__main__':
    unittest.main()
