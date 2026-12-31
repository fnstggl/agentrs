"""Synthetic expression, support, tie and corruption checks."""
from copy import deepcopy
from itertools import product
from random import Random
import unittest

import numpy as np

if __package__:
    from . import nomination as review
    from . import calibration_check as anchor
else:
    import nomination as review
    import calibration_check as anchor


class Nomination(unittest.TestCase):
    def test_tree_against_stack(self):
        r = Random(180061)
        models = [[law, r.sample(range(21), 21)] for _ in range(5) for law in review.LAWS]
        xs = [[2, 7*(i+1)+3, 7*(j+1)+1] for i,j in product(range(21), repeat=2)]
        xs += [[r.randrange(7)]+[r.randrange(7,154) for _ in range(n)]
               for n in range(6) for _ in range(50)]
        expected = [[anchor.evaluate(law, row, w) for w in xs] for law,row in models]
        np.testing.assert_array_equal(review.score(models, xs), expected)
        check = [[6]+[30]*12]
        self.assertEqual(review.score([[s, list(range(21))] for s in review.LAWS],
                                      check).ravel().tolist(), [0,0,6])

    def test_induced_support(self):
        # Fix meanings and probe two occurrences of the same low subtraction key.
        # 6 - (2 - 1) = 5. Left association gives 3. Exactly 1/3 of pending
        # dictionaries place that key at level 0.
        meanings = list(range(7))*3
        details, rows = review.exact(meanings, [[6,30,29], [6,30,29]], [3,5])
        self.assertEqual(sum(len(v) for v in rows.values()), 0)
        self.assertEqual(details['pending']['checks'], review.N+2*review.N//3)
        self.assertEqual(details['priority']['checks'], 2*review.N)
        self.assertEqual(details['immediate']['checks'], 2)

    def test_ties_and_samples(self):
        z = np.array([[1,2],[2,1],[1,2]], dtype='i2')
        self.assertEqual(review.vote(z, [2,5,3], True).tolist(), [10]*3)
        self.assertEqual(review.vote(z, [.2,.5,.3], False).tolist(), [.5]*3)
        observed = [0,1,2,3,4]*3
        rows = review.draw_bank(0, observed, [5]*3+[6]*3, 20)
        self.assertEqual(len({tuple(row) for row in rows}),20)
        self.assertEqual([r%7 for r in rows[0][15:]], [5]*3+[6]*3)
        self.assertEqual([r%7 for r in rows[-1][15:]], [6]*3+[5]*3)

    def test_corruptions(self):
        def ask(w):
            return 6-anchor.evaluate('pending', list(range(21)), w)
        model, flip, tape = anchor.c.identify(ask, all_keys=False)
        x,y = tape['x'],tape['y']
        answer = review.reconstruct(x,y)
        prior,native,models,_ = answer
        self.assertTrue(flip)
        self.assertEqual(native['canonical'],1)
        self.assertEqual(models['conditional'],list(model))
        prefix = review.digest([x,y])
        rec = dict(prefix=prefix, prior=prior, native=native,
                   graphs={k:dict(model=v) for k,v in models.items()})
        review.validate(rec,prefix,answer)
        for path in [('prior','bank'), ('prior','utilities'), ('prior','top'),
                     ('native','proposals'), ('native','decisions','agreement'),
                     ('native','strata',4,'count'), ('graphs','native','model')]:
            bad = deepcopy(rec)
            obj = bad
            for attr in path[:-1]:
                obj = obj[attr]
            obj[path[-1]] = None
            with self.assertRaises(ValueError):
                review.validate(bad,prefix,answer)

    def test_invalid(self):
        for w in ([0,154], [3,0], [6]+[42]*13, [-1], []):
            with self.assertRaises(ValueError):
                review.score([review.BASIC], [w])
        with self.assertRaises(ValueError):
            review.decode([[1]] + [[1, 7*i+5] for i in range(1,16)], [1]*16)


if __name__=='__main__':
    unittest.main()
