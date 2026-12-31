"""Fixture checks for the frozen display and conditional vote calculation."""
from itertools import product
import unittest
import numpy as np

if __package__:
    from . import flow_gap as a
else:
    import flow_gap as a


class Limits(unittest.TestCase):
    def test_paired(self):
        h=a.tallies([list(range(8))]*6)
        x=np.array([255,254,252,248,240,224])
        expected,fixed,n=a.conditional(x,h[x],h)
        # All voters agree up to the final two items. The sole
        # unresolved menu has an expected three disagreements.
        self.assertEqual(np.flatnonzero(n[1:]).tolist(),[191])
        self.assertAlmostEqual(expected,a.MASSES[192]/2)
        self.assertEqual(n[192],6)
        with self.assertRaisesRegex(ValueError,'evidence'):
            a.conditional(x,h[x][::-1],h)

    def test_shifts(self):
        h=a.tallies([list(range(8))]*6)
        x=np.array([1,2,255,254,252,248,240,224])
        obs=h[x]
        _,fix,n=a.conditional(x,obs,h)
        scores,margin=a.heads(h,obs,x,fix,n)
        self.assertEqual(scores.tolist(),[0]+[12*len(x)]*7)
        self.assertEqual(margin,12*len(x))
        for i in range(8):
            self.assertEqual(np.roll(scores,i).argmin(),i)

    def test_perfect(self):
        self.assertAlmostEqual(a.MASSES.sum(),1.)
        self.assertEqual(a.bounds(np.zeros(50),.1)[0],0.)
        self.assertEqual(a.bounds(np.ones(50),.1)[1],1.)


if __name__=='__main__':
    unittest.main()
