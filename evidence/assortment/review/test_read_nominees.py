"""Small checks of weighted updates and ranking objectives for the paired cover replay."""
import unittest
import numpy as np
if __package__:
    from .read_nominees import objective
    from .read_chain import draw
else:
    from read_nominees import objective
    from read_chain import draw


class Joint(unittest.TestCase):
    def test_objective(self):
        forecast=np.array([[[6,0],[5,1],[0,6]],[[3,3],[3,3],[4,2]]])
        methods=objective(forecast)
        for i in range(3):
            a=forecast[:,i]
            self.assertEqual(methods['medoid'][i],sum(abs(a-forecast[:,k]).sum() for k in range(3)))
            self.assertEqual(methods['mean'][i],abs(a*3-forecast.sum(1)).sum())
            self.assertEqual(methods['first'][i],0)

    def test_rejection(self):
        # Total 3 rejects a raw zero at the lower edge of the multiply-high reduction.
        self.assertEqual(draw(iter([0,2**32-1]),3),2)
        self.assertEqual(draw(iter([2**31]),4),2)


if __name__=='__main__':
    unittest.main()
