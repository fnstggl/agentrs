"""Small counterexamples for count coding and oracle denominators."""
import unittest
import numpy as np
if __package__:
    from .upper_check import collisions, scores
else:
    from upper_check import collisions, scores


class TestUpperCheck(unittest.TestCase):
    def test_votes(self):
        z = np.array([[1,0],[1,0],[1,0],[0,1],[0,1],[0,0]])
        y = np.array([8,8,7,1,0,3])
        self.assertEqual(collisions(z,y),dict(cells=3,forced=2))

    def test_round_then_invert(self):
        # Symmetry forces all sixteen weights to 1/2. A singleton read
        # must report seven after mirroring, even though 8-1/2 rounds to eight.
        x = np.ones((16,17))
        y = np.full(16,8)
        test = np.eye(17)
        a = scores(x,y,test,np.full(17,7),list(range(16)),1)
        self.assertEqual(np.sum(a>=0),32)
        self.assertTrue(np.all(a[a>=0]==16))
        self.assertEqual(np.sum(a<0),16*15)


if __name__=="__main__":
    unittest.main()
