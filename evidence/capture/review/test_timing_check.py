"""Small independent fixtures, including tampering and conditional-decision traps."""
from copy import deepcopy
from math import log
import unittest
import numpy as np

if __package__:
    from .timing_check import ambiguity, grade, identify, inquiry, run, votes
else:
    from timing_check import ambiguity, grade, identify, inquiry, run, votes


class TestTimingCheck(unittest.TestCase):
    def test_simultaneous_and_strict(self):
        stream = np.array([[[2, 3, 1, 1], [1, -2, 3, -3], [2, -1, 0, -2], [0, 1, 0, 1]]])
        guard = [[0, 1, 1, 0], [2, 0, 3, 1]]
        copy = [[0, -1, 1, 1], [2, -1, 3, 0]]
        self.assertEqual(run(guard, stream).tolist(), [[3, 3, 1, 1]])
        self.assertEqual(run(copy, stream).tolist(), [[3, -2, -1, -1]])

    def test_binding_weights(self):
        x = ['add', ['add', 2, 0], 1]
        y = ['add', 1, ['add', 0, 2]]
        v = ['min', 4, 5]
        first = [[x, 1, v, 0], [y, 0, v, 1]]
        self.assertEqual(identify(first)[1], 24**2)
        first[0][2] = ['min', 3, 4]
        self.assertEqual(identify(first)[1], 2*24**2)

    def test_negative_restricted_value_and_tampering(self):
        # Split the central explanation away from its three neighbors.
        z = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        mass = (1, 2, 2, 2)
        predictions = np.array([[[0], [0]], [[0], [1]], [[0], [1]], [[0], [1]]])
        h = log(7)-6/7*log(6)
        rec = dict(before=15, denominator=21, value=0, entropy=1,
                   events=[dict(predictions=[[[0], 7, 0, 15]], entropy=0., utility=15),
                           dict(predictions=[[[0], 1, 0, 3], [[1], 6, 1, 10]], entropy=h, utility=13)])
        choose, negative = inquiry(rec, predictions, z, mass)
        self.assertEqual(negative, 1)
        self.assertEqual(choose((1, 2, 3)), (1, 10))
        self.assertEqual(votes(z, mass, (3, 2, 1)), (3, 10))
        for field in ('value', 'weight', 'partition'):
            wrong = deepcopy(rec)
            if field == 'value':
                wrong['value'] = 1
            elif field == 'weight':
                wrong['events'][0]['predictions'][0][1] = 6
            else:
                wrong['events'][1]['predictions'][1][0] = [0]
            with self.assertRaises(ValueError):
                inquiry(wrong, predictions, z, mass)

    def test_conditional_ceiling(self):
        answers = np.array([[1, 0, 0], [1, 1, 1], [1, 2, 0]])
        r = ambiguity(answers, [3, 4, 2], [0, 1, 2], 1)
        self.assertEqual((r['denominator'], r['chosen'], r['best_answer'], r['divided']),
                         (27, 17, 18, 2))

    def test_refit_sign(self):
        x = np.array([[1, -3]])
        r = grade(x, -x, x, -x, dict(sha='test'))
        self.assertEqual((r['errors'], r['sign'], r['last']), ([8, 0], -1, 1))
        r = grade(x, x*0, x, -x, dict(sha='test'))
        self.assertEqual((r['errors'], r['sign'], r['loss']), ([4, 4], 1, 8))


if __name__ == '__main__':
    unittest.main()
