"""Small sensitivity, tie, restoration and native interaction tests."""
import os
import unittest
import numpy as np
if __package__:
    from .read_guidance import public
    from .read_guided import exchange,dot
    from .read_intervention import swap,pick
    from .read_retained import packed
else:
    from read_guidance import public
    from read_guided import exchange,dot
    from read_intervention import swap,pick
    from read_retained import packed


SPEC=[2,0,[list(range(k,k+6))for k in range(0,24,6)]]


class Guided(unittest.TestCase):
    def test_sign_time(self):
        x=[[1]*8,[3,4]*4,[3,7]*4]
        a,b,c=public(x,[4,8,8])
        self.assertEqual(b.tolist(),[1])
        self.assertEqual(a.shape,(1,26))
        self.assertEqual(c.shape,(1,36))
        self.assertEqual(a[0,18:21].tolist(),[1.,0.,0.])
        np.testing.assert_array_equal(c[0,18:27],np.eye(9)[4])
        for u,v in zip((a,b,c),public(x,[-4,-8,-8])):
            np.testing.assert_array_equal(u,v)
        self.assertFalse(public(x[1:],[8,8])[2][0,18:].any())

    def test_ties(self):
        weights=1-np.eye(24,dtype=int)
        self.assertEqual(pick(SPEC,weights),[(0,6,0),(0,7,0)])
        self.assertEqual(pick([1,1,[]],weights),[(-1,-1,0)]*2)
        with self.assertRaises(ValueError):
            swap(SPEC,0,2)

    def test_cut(self):
        r=np.random.default_rng(50)
        a=r.integers(-8,9,size=(24,24))
        a+=a.T
        np.fill_diagonal(a,0)
        def score(s):
            return int(dot(packed(s)[None],a)[0])
        drops=[]
        for i in range(24):
            for j in range(i+1,24):
                if i//6!=j//6:
                    after=swap(SPEC,i,j)
                    self.assertEqual(swap(after,i,j),SPEC)
                    drops.append((i,j,score(SPEC)-score(after)))
        first=max(drops,key=lambda q:q[-1])
        drops.remove(first)
        second=min(drops,key=lambda q:abs(q[-1]))
        self.assertEqual(pick(SPEC,a),[first,second])

    @unittest.skipUnless(os.environ.get('FARES_READ_LIB'),'review library needed')
    def test_ignoring_bills_in_draw(self):
        q=np.zeros((24,24),dtype='i4')
        q[0,1]=q[1,0]=150
        x=[[3]*8,[3,0]*4]
        a,b,u=exchange(x,[0,0],q,3,50,True,199)
        c,d,v=exchange(x,[-8,-4],q,3,50,True,199)
        np.testing.assert_array_equal(a,c)
        self.assertEqual(u,v)
        self.assertEqual(u[0],300)
        self.assertTrue(np.all((b==2)&(d==0)))
        q[1,0]=0
        with self.assertRaises(ValueError):
            exchange(x,[8,4],q,3,50,True,199)


if __name__=='__main__':
    unittest.main()
