"""Adversarial checks using one public held record."""
from copy import deepcopy
from pathlib import Path
import unittest

if __package__:
    from . import pair_review as replay
else:
    import pair_review as replay


class TestPairReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = replay.read(Path('thermal'),0)[1][0]
        replay.replay(cls.row,None)

    def test_purchased_input(self):
        row = deepcopy(self.row)
        row['paid'][2][1][3] += 1
        with self.assertRaisesRegex(ValueError,'draw'):
            replay.replay(row,None)

    def test_choice(self):
        row = deepcopy(self.row)
        row['choices']['live1000']['search'] += 1
        with self.assertRaisesRegex(ValueError,'choice'):
            replay.replay(row,None)

    def test_branch(self):
        row = deepcopy(self.row)
        row['effects'][100] += 0.25
        with self.assertRaisesRegex(ValueError,'effects'):
            replay.replay(row,None)

    def test_artifact(self):
        row = deepcopy(self.row)
        row['grades']['-1']['hash'] = '0'*64
        with self.assertRaisesRegex(ValueError,'deployment'):
            replay.replay(row,None)

    def test_order(self):
        row = deepcopy(self.row)
        row['choices']['linear']['rank']['indices'].reverse()
        with self.assertRaisesRegex(ValueError,'ranks'):
            replay.replay(row,None)


if __name__=='__main__':
    unittest.main()
