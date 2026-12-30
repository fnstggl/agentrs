"""Public lock reconstruction and deletion controls, no training or scoring data."""
import json
import unittest
if __package__:
    from . import value_exact as ve
else:
    import value_exact as ve


class ValueExactTests(unittest.TestCase):
    def test_public_replay(self):
        result = json.loads((ve.ROOT/'value_exact.json').read_bytes())
        actual = ve.evaluate(result['basis'], result['declared'])
        self.assertEqual(ve.digest(actual), ve.digest(result))

    def test_deletions(self):
        law, _ = ve.truth(10, 'range')
        selected = [[33, 4], [57, 3]]
        tag, score, _ = ve.score_family(law, selected, law)
        self.assertEqual(len(tag[-1]), 3)
        for i in (0, 1):
            after = ve.score_family(law, [selected[1-i]], law)
            self.assertEqual(score[1+i], after[1][0])
            self.assertEqual(tag[-1][1+i], after[0][-1][0])

    def test_missing_record(self):
        result = json.loads((ve.ROOT/'value_exact.json').read_bytes())
        result['basis']['locks'].pop('0-keep-16')
        with self.assertRaises(ValueError):
            ve.evaluate(result['basis'], result['declared'])
