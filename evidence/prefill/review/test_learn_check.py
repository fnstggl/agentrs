"""Synthetic checks for the smaller-form history reader and its training replay."""
from copy import deepcopy
import unittest
import numpy as np
import torch

if __package__:
    from . import lesson_check as data, learn_check as train
else:
    import lesson_check as data
    import learn_check as train


def fixture(i):
    n = 3+(i//20)%3
    get = data.device(i, n)
    x, w, r, q = data.schedule(i, n)
    y = list(map(get, x))
    llr = data.fields(x, y, n)[..., 0][:, w, :][:, :, r]
    p = np.mean(1/(1+(n-1)*np.exp(-llr)), axis=0)
    row = dict(i=i, slots=n, x=x, y=y, w=w, r=r, q=q, bill=data.accounting(x+q),
               forecast=p.tolist())
    row['before'] = data.sha(row)
    row['future'] = list(map(get, q))
    return row


class TestLearnCheck(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_alternate_weights_and_reversal(self):
        for i in range(22440, 22500):
            row = fixture(i)
            _, y, integer_features = data.check_row(i, row)
            np.testing.assert_allclose(integer_features, train.matrix(row).transpose(2, 0, 1, 3),
                                       atol=2e-14, rtol=0.)
            reversed_row = deepcopy(row)
            for key in ('y', 'future'):
                reversed_row[key] = [6-z for z in reversed_row[key]]
            np.testing.assert_array_equal(data.labels(reversed_row), y)
            np.testing.assert_array_equal(train.matrix(reversed_row), train.matrix(row))

    def test_prefix_forgery(self):
        i = 22008
        row = fixture(i)
        for key in ('i', 'forecast', 'q', 'future', 'bill', 'r', 'y'):
            bad = deepcopy(row)
            if key == 'i':
                bad[key] += 1
            elif key == 'bill':
                bad[key]['ratings'] += 1
            elif key in ('forecast', 'q'):
                bad[key][0][0] += 1
            else:
                bad[key][0] += 1
            bad['before'] = data.sha({k: v for k, v in bad.items() if k not in ('before', 'future')})
            with self.assertRaises(ValueError, msg=key):
                data.check_row(i, bad)

    def test_information_masks_and_directional_loss(self):
        p = train.initial()
        rows = [fixture(24000+i) for i in range(5)]
        x, w, r, labels = train.features(rows)
        for mode in ('live', 'individual', 'blind'):
            train.differential(p, mode, (x, w, r, labels))
        train.differential(p, 'live', (x, w, r, labels*0.))
        hidden = x.clone()
        hidden[:, :, :, [0, 3, 6, 7, 11, 12]] = 42.
        for a, b in zip(train.output(p, 'blind', x), train.output(p, 'blind', hidden)):
            self.assertTrue(torch.equal(a, b))
        individual = train.output(p, 'individual', x)[0]
        hidden[:, 2, 3] = x[:, 2, 3]
        updated = train.output(p, 'individual', hidden)[0]
        self.assertTrue(torch.equal(individual[:, 2, 3], updated[:, 2, 3]))


if __name__ == '__main__':
    unittest.main()
