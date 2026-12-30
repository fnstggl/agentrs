"""Small interface, null/ablation and calibration fixtures."""
import unittest
import numpy as np
if __package__:
    from . import portable as p, portable_check as review
else:
    import portable as p, portable_check as review


class PortableTest(unittest.TestCase):
    def setUp(self):
        self.prefix = (((0,)*4, 0), ((4095,)*4, 8)) * 8

    def test_anonymous(self):
        for kind in ('select', 'store'):
            items = [('plain', 1, 2, 3), (kind, 4, 5, 6), ('select', 10, 9, 8)]
            self.assertEqual(p.export(items), p.export([(kind, 11, 0, 8)]))
        self.assertEqual(p.export(p.api.raw_flags()), b'')
        with self.assertRaises(ValueError):
            p.bind(p.FORMS['store']+b'0', 'direct', self.prefix)
        with self.assertRaises(ValueError):
            p.bind(b'', 'direct', self.prefix*2)

    def test_empty(self):
        for op in ('wrong', 'direct', 'sham', 'deleted'):
            terms, trace = p.bind(b'', op, self.prefix)
            self.assertEqual((terms, trace), (p.api.raw_flags(), {'attempts': 0}))

    def test_tied(self):
        for kind, payload in p.FORMS.items():
            terms, trace = p.bind(payload, 'direct', self.prefix)
            self.assertEqual(trace, dict(attempts=1320, choice=0, ties=1320, minimum=0.0))
            self.assertEqual(terms[-1], (kind, 0, 1, 2))
            self.assertEqual((terms, trace), p.bind(payload, 'sham', self.prefix))
            wrong, _ = p.bind(payload, 'wrong', self.prefix)
            self.assertEqual(wrong[-1], (kind, 2, 1, 0))
            self.assertEqual(p.bind(payload, 'deleted', self.prefix), (p.api.raw_flags(), trace))

    def test_direction(self):
        # x0 set with enable, then clear x0 and enable, leave output gate on.
        words = [[3, 0, 0, 4], [0, 0, 0, 4]]
        expressions = [['select',0,1,2], ['store',0,1,2], ['store',2,1,0]]
        x = review.columns(words, expressions)
        self.assertEqual(x.tolist(), [[1,1,0], [1,0,0]])
        self.assertTrue(np.array_equal(x, p.api.matrix(p.api.assemble(expressions), 3, words)))
        y = np.asarray([6, 4])
        self.assertTrue(np.allclose(review.fit(x, y), p.api.ridge(x, y)))


if __name__ == '__main__':
    unittest.main()
