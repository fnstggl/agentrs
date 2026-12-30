"""Small stress cases separate from the projection results."""
from collections import Counter, defaultdict
import unittest

if __package__:
    from . import check_projection as review
else:
    import check_projection as review


class TestProjectionCheck(unittest.TestCase):
    def test_probabilities_and_limit(self):
        sizes = [(0, 0, 0), (10, 9, 2)]
        records = [dict(visits=30_000_000, count=n,
                        sha=review.digest([[n-y, y] for y in yes])) for n,*yes in sizes]
        merged = review.combine(sizes, records)
        self.assertEqual(merged, [v * 8 * 3**9 for v in sizes[1]])
        self.assertEqual(review.exact(1, merged), 17 * 8 * 3**9)
        records[0]['visits'] += 1
        with self.assertRaises(ValueError):
            review.combine(sizes, records)
        records[0]['visits'] = 0
        records[1]['sha'] = '0'*64
        with self.assertRaises(ValueError):
            review.combine(sizes, records)

    def test_near_tie_above_float_range(self):
        volume = (8*3**9)*(16*4**12)
        # One point of signed advantage beyond exact binary64 integer range.
        posterior = [2*volume-1, volume] + [0]*255
        low = review.exact(0,posterior)
        high = review.exact(1,posterior)
        self.assertGreater(low, 2**53)
        self.assertEqual(high, low+1)
        counter = Counter()
        tie = review.rank(['000000', '010', '001'], {'000000':1,'010':1,'001':1},
                          {'000000':high,'010':high,'001':high}, 2*volume*256, counter)
        self.assertEqual(tie[0], '010')
        self.assertEqual(counter['length_break'], 1)
        self.assertEqual(counter['stable_order'], 1)

    def test_one_vote_per_vector(self):
        # Three 00 programs, one 10 and one 11. Raw frequency would prefer 00.
        rows = [((0,), 0), ((1,), 1)]
        qs = [(2,0), (2,1)]
        pool = ['012000000','012111000','012222000','012011100','012022110']
        banks = dict(true={'pool':pool}, prior={'pool':pool}, merge={'pool':pool[:1]})
        picks = review.select(rows, qs, banks, [4,4,4], defaultdict(Counter))
        self.assertEqual(picks['true-medoid'], [pool[3], 4, 6])
        self.assertEqual(picks['prior-project'], [pool[4], 8, 8])

    def test_reply_blind_stream(self):
        paid = review.test_pair('copy', 17)[0][:16]
        queries = review.proxy(paid)
        self.assertEqual(queries, review.proxy([(w, 1-y) for w,y in reversed(paid)]))
        self.assertEqual(len(set(queries)), 256)
        self.assertFalse(set(queries) & dict(paid).keys())
        self.assertTrue(all(2 <= len(w) <= 8 for w in queries[:128]))
        self.assertTrue(all(9 <= len(w) <= 14 for w in queries[128:]))

    def test_refit_ties(self):
        table = [0,1,2]*3
        other = [((1,),0), ((1,1),1), ((0,),1)]
        self.assertEqual(review.train(table,other,False), [1,0,1])
        with self.assertRaises(ValueError):
            review.train(table,other,True)


if __name__ == '__main__':
    unittest.main()
