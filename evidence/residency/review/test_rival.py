"""Calibration, forced revelation and independent direct likelihood checks."""
from itertools import product
import unittest
from residency.review import rival
from residency.review.rival_check import read,trial


class TestRival(unittest.TestCase):
    def test_controls(self):
        for mode,flip in product((0,1),(0,1)):
            record=rival.active(lambda x:read(mode,[],x,17,flip))
            for n in (16,32):
                p,_=rival.solve(record['x'][:n],record['y'][:n])
                self.assertEqual(p,[mode,[]])

    def test_separation(self):
        for weights in product(range(4,9),repeat=5):
            for c in (16,17,18):
                arrival,recent=(read(m,weights,rival.SEPARATE[:9],c) for m in (2,3))
                self.assertIn(0,arrival[2::2])
                self.assertEqual(recent[2::2],[1]*4)

    def test_changed(self):
        for mode in (2,3):
            result=trial(mode)
            self.assertEqual(result['fits'][32]['errors'],0)


if __name__=='__main__':
    unittest.main()
