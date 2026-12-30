import unittest
from .regression import audit, collision, recover

class Regression(unittest.TestCase):
    def test_replay(self):
        r = audit()
        self.assertEqual(r['refit'], [[2, 0], [2, 0]])
        self.assertEqual(len(r['prefixes']), 5)
        self.assertTrue(r['exact'])

    def test_irreducible(self):
        r = collision()
        self.assertGreater(r['floor'], 0)
        self.assertGreaterEqual(r['errors'], r['floor'])
        self.assertNotEqual(*r['required'])
        self.assertEqual(*r['deployed'])
        self.assertEqual(r['split_floor'], 0)

    def test_cold(self):
        self.assertEqual(recover()['live'], [33, 64, 0])
