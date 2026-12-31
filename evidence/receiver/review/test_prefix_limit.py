"""Logical checks independent of data and receiver fitting."""
import unittest
if __package__:
    from .prefix_limit import lower
else:
    from prefix_limit import lower


class LowerTest(unittest.TestCase):
    def test_reversal(self):
        self.assertEqual(lower([('abc',[0,0,0]),('abc',[1,1,0])]),1)
        self.assertEqual(lower([('abc',[0,0,0]),('abc',[1,1,1])]),0)

    def test_labels_follow_goal_inputs(self):
        self.assertEqual(lower([('abc',[0,1,1]),('cab',[1,0,1])]),0)
        self.assertEqual(lower([('abc',[0,1,1]),('xyz',[0,0,1])]),0)

    def test_global_sign(self):
        # Pairwise agreements on one shared input do not suffice. A single
        # reversal per member leaves at least one violation on this cycle.
        rows = [('ab',[0,0]),('bc',[0,0]),('ca',[0,1])]
        self.assertEqual(lower(rows),1)
        for i in range(3):
            self.assertEqual(lower(rows[:i]+rows[i+1:]),0)


if __name__=='__main__':
    unittest.main()
