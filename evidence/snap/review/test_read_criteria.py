"""Small controls for signed ranking and functional credit."""
import unittest
import numpy as np
if __package__:
    from .read_advantage import matrix
    from .read_criteria import nominee,stateful,unpack,winner
else:
    from read_advantage import matrix
    from read_criteria import nominee,stateful,unpack,winner


class Criteria(unittest.TestCase):
    def test_unobserved_credit(self):
        self.assertFalse(stateful([8,0,[]]))
        self.assertFalse(stateful([0,16,[[0,0],[1,0]]]))
        self.assertTrue(stateful([0,16,[[0,0],[1,1]]]))

    def test_allowed(self):
        rank=[.2,.6,.5,.5]
        a=np.array([[4,0],[0,16],[0,0],[0,0]])
        self.assertEqual(nominee(a,2,rank,False),(2,[2,3]))
        self.assertEqual(nominee(a,2,rank,True),(1,[1,2,3]))
        self.assertEqual(nominee(a,0,rank,False),(0,[]))

    def test_order(self):
        a=np.array([[0]*768,[1]*768],dtype='u1')
        v=np.zeros(768)
        w=dict(winner=0,utilities=[0.,0.])
        self.assertEqual(winner(w,None,a,v),0)
        with self.assertRaises(ValueError):
            winner(dict(w,winner=1),None,a,v)
        with self.assertRaises(ValueError):
            winner(w,None,a,v+1)
        w=dict(winner=1,utilities=[-1.,1.])
        self.assertEqual(winner(w,None,a,v+1),1)

    def test_nonprior_sites(self):
        z=[0,7]+list(range(8))+[0,1]*4
        self.assertEqual(unpack(z)[2][1],[1,1])
        with self.assertRaises(ValueError):
            unpack(z[:3]+[0]+z[4:])

    def test_mask(self):
        a=matrix([[0,1,2,3]],[[0,0,0,0]],np.ones((6,768)),0.,0)
        self.assertTrue((a[:,4]==0).all())
        self.assertTrue((a[::12,7]==-1).all())
        self.assertTrue((a[:,1]==1).all())


if __name__=='__main__':
    unittest.main()
