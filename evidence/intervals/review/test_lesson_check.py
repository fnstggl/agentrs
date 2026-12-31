"""Counterexamples and direct checks for the replay, using independent synthetic cases."""
from copy import deepcopy
import unittest
import numpy as np

if __package__:
    from . import lesson_check as reader
else:
    import lesson_check as reader


def scalar(terms, indices, wire):
    a = b = 0
    result = []
    for tick in terms:
        g, p, h, q = [int(tick[i]) for i in indices]
        prev = {-1: 0, 0: a, 1: b}
        a = p if g > prev[wire[0]] else a+p
        prev[2] = a
        b = q if h > prev[wire[1]] else b+q
        result.append(a-b)
    return result


def fake_row(i):
    x = reader.design(i)
    y = reader.observe(i, x)
    row, z, _ = reader.commit(i, x, y[:16])
    row.update(future=y[16:].tolist(), hits=(z == y[16:]).sum((1, 2)).tolist(),
               last=(z[:, :, 7] == y[16:, 7]).sum(1).tolist())
    return row


class TestLessonCheck(unittest.TestCase):
    def test_all_dependencies(self):
        x = reader.design(388001)[:16]
        y = reader.observe(388001, x)
        v = reader.inventory(x)
        terms = np.array([[0, 1, 2, 3], [7, 8, 9, 10], [55, 88, 9, 71]])
        for j, wire in enumerate(reader.WIRES):
            truth = np.array([[scalar(v[:, :, i], ids, wire) for i in range(16)] for ids in terms])
            result = reader.predictions(v, terms, wire)
            np.testing.assert_array_equal(result, truth)
            expected = np.column_stack([np.abs(k*truth-y).sum((1, 2)) for k in (1, -1)])
            np.testing.assert_array_equal(reader.signed_costs(v, y, terms, wire), expected)
            np.testing.assert_array_equal(reader.all_wires(v, y, terms[2])[j], expected[2])
        for wire in ((-1, 2), (1, 0)):
            raw = reader.signed_costs(v, y, reader.RAW, wire)
            np.testing.assert_array_equal(raw, reader.signed_costs(v, y, reader.RAW.copy(), wire))

    def test_tie_and_prefix_independence(self):
        x = reader.design(388002)
        y = np.zeros((16, 8), dtype=np.int16)
        first = reader.commit(388002, x, y)[0]
        self.assertEqual(first['signs'], '+'*256)
        changed = x.copy()
        changed[16:] *= -1
        second = reader.commit(388002, changed, y)[0]
        self.assertNotEqual(first['forecast'], second['forecast'])
        for key in set(first)-{'before', 'x', 'forecast'}:
            self.assertEqual(first[key], second[key])

    def test_tampering_with_rehashed_prefix(self):
        i = 388003
        row = fake_row(i)
        reader.check(i, row)
        for key in ('y', 'forecast', 'errors', 'parent', 'ids', 'steps', 'signs',
                    'before', 'future', 'hits', 'last'):
            bad = deepcopy(row)
            if key in ('y', 'future', 'ids', 'steps'):
                bad[key][0][0] += 1
            elif key in ('parent', 'last', 'hits'):
                bad[key][0] += 1
            elif key == 'signs':
                bad[key] = ('+' if bad[key][0] == '-' else '-')+bad[key][1:]
            else:
                bad[key] = '0'*64
            if key != 'before':
                bad['before'] = reader.stamp({k: v for k, v in bad.items()
                                              if k not in ('before', 'hits', 'last', 'future')})
            with self.assertRaises(ValueError, msg=key):
                reader.check(i, bad)


if __name__ == '__main__':
    unittest.main()
