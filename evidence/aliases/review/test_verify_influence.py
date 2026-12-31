"""Local arithmetic checks for post hoc influence counts."""
import unittest

if __package__:
    from . import verify_influence as v
else:
    import verify_influence as v


class EqualPair:
    # Two worlds differ on a single active mask.
    full=3

    def fires(self,x):
        return int(x==3)


class TestInfluence(unittest.TestCase):
    def test_tied_cancellation(self):
        probe=[[0,1,3],[1,1],[1,0,3],[1,0],[0]]
        n,constant,[(mask,net,possible,tied)]=v.challenge(probe,'Share',EqualPair())
        self.assertEqual((n,constant,mask,possible,tied),(2,0,3,0,0))
        self.assertGreater(net,0)

    def test_flip(self):
        w=[[0,1,0],[1,1],[0]]
        sample=[w]*32+[[[0]],w,w]
        distances=v.distances([1]+[0]*78,'Share',sample,'1'*32+'011')
        self.assertEqual(distances[:,0].tolist(),[4096,16,16,2])
        self.assertFalse(distances[:,1:].any())
        self.assertEqual(v.indices([False,True,True]),6)


if __name__=='__main__':
    unittest.main()
