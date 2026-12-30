from random import Random
import unittest
if __package__:
    from . import reach_finish as f
    from .reach_counts import census, certificates
    from .test_reach import reply, sample
else:
    import reach_finish as f
    from reach_counts import census, certificates
    from test_reach import reply, sample


class ReachCounts(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(census(0)['impossible'],22848)
        self.assertEqual(census(3)['min_positive'],'5/144')
        self.assertEqual(census(4)['min_positive'],'5/256')

    def test_examples(self):
        data = certificates()
        for case, n in [('sparse',2), ('dead',1), ('silent',1)]:
            bank = data[case]*3
            books, ids, stats = f.finish(bank)
            self.assertEqual(stats['classes'],n)
            self.assertEqual(stats['sheets'],n-1)
            self.assertEqual(len(set(ids)),n)

    def test_finish(self):
        rng = Random(918203)
        for kind,count in [('current',129),('history',17)]:
            bank = [sample(rng, kind) for _ in range(count)]
            books, labels, stats = f.finish(bank+bank)
            self.assertLessEqual(len(books),16)
            self.assertEqual(labels,labels[:count]*2)
            self.assertEqual(len({tuple(reply(t,b) for b in books) for t in bank}),stats['classes'])


if __name__ == '__main__':
    unittest.main()
