"""Direct finite-case checks for the full-support credit calculation."""
from collections import defaultdict
import unittest
import numpy as np

if __package__:
    from .full_reward import gains
else:
    from full_reward import gains


def direct(q,y):
    """Enumerate allowed child representatives, including duplicate histories."""
    def medoid(j,paired):
        groups = defaultdict(list)
        for i,r in enumerate(q):
            groups[r[j],r[1] if paired else 0].append(i)
        count = 0
        for cell in groups.values():
            count += max(sum(int(y[i,t]==y[k,t]) for k in cell for t in range(16))
                         for i in cell)
        return count
    return np.array([[medoid(j,p)-medoid(0,p) for p in (False,True)]
                     for j in range(2,q.shape[1])])


class TestFullReward(unittest.TestCase):
    def test_weighted(self):
        rng = np.random.default_rng(137304)
        for n in (1,4,17):
            q = rng.integers(0,6,size=(n,8),dtype=np.int16)
            q[:,0] = 0
            q[0,1:3] = 32
            y = rng.integers(0,49,size=(n,16),dtype=np.int16)
            y[0,0] = 48
            copies = rng.integers(1,4,size=n)
            q = np.repeat(q,copies,0)
            y = np.repeat(y,copies,0)
            np.testing.assert_array_equal(gains(q,y),direct(q,y))

    def test_negative_and_anchor(self):
        y = np.zeros((4,16),np.int16)
        y[1:,:3] = np.eye(3,dtype=np.int16)
        q = np.zeros((4,3),np.int16)
        q[1:,1:] = 1
        np.testing.assert_array_equal(gains(q,y),[[-1,0]])

    def test_full_shape(self):
        n = 2*12*3**7
        q = np.zeros((n,3),np.int16)
        q[n//2:,2] = 32
        y = np.zeros((n,16),np.int16)
        y[n//2:] = 48
        np.testing.assert_array_equal(gains(q,y),[[8*n,8*n]])


if __name__=='__main__':
    unittest.main()
