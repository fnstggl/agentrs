"""Arithmetic, alias, fixed-price and adaptive obstruction tests."""
import itertools
import unittest

if __package__:
    from . import phrase_bounds as b, phrase_limits as a
else:
    import phrase_bounds as b, phrase_limits as a


class Phrases(unittest.TestCase):
    def test_shortest(self):
        # Independent flags include every possible prefix of length at most three.
        for f, g, h in itertools.product((False, True), repeat=3):
            m = {1:{2} if f else set(), 2:{3} if g else set(), 3:{2} if h else set()}
            for n in (1,2,3):
                w = [1,2,3][:n]
                self.assertEqual(b.quote(('optimal',m,1), w), b.quote(('suffix',m,1), w))
        for law,n in [('optimal',825604416),('suffix',1183750305)]:
            count, seen, stable = b.transcripts(law)
            self.assertEqual(n, count)
            self.assertTrue(stable)
            self.assertEqual(b.transcripts(law, 100)[1], seen)
            self.assertEqual({v for _,v,_ in seen}, {1,2,3,4})
        b.mask_example()

    def test_all_alias_patterns(self):
        u = set(range(1,13))
        patterns = list(b.patterns(4))
        self.assertEqual(len(patterns), 15)
        for p, q in itertools.product(patterns, repeat=2):
            rows = []
            for i in (1,2,4,8):
                loss = 1+next(j for j,m in enumerate(p) if m&i)
                gain = 13+next(j for j,m in enumerate(q) if m&i)
                rows.append(u-{loss}|{gain})
            self.assertEqual(len(b.centers(rows)), b.same_centers(p,q))
        self.assertEqual(b.family()['quartet'], 1120716721435948)

    def test_fixed(self):
        rows = [[a,b,c]+[0]*25 for a,b,c in itertools.product(range(5), repeat=3)
                if (a,b) not in ((1,1),(1,2)) and (b,c) not in ((1,1),(1,2))]
        p,q = b.hidden_pair(1,1,2)
        for kind in ('optimal', 'suffix'):
            for w in rows:
                self.assertEqual(b.quote((kind,p,1), w), b.quote((kind,q,1), w))
            self.assertNotEqual(b.quote((kind,p,1), [1,1]), b.quote((kind,q,1), [1,1]))
        self.assertEqual(b.price(16)['actions'], 480)
        self.assertEqual(b.price(32)['actions'], 960)

    def test_adaptive(self):
        result = a.audit()
        for row in result['examples'].values():
            self.assertEqual(sum(row['centers']), 378)
            self.assertLessEqual(row['informative'][0], row['centers'][0])
            self.assertLessEqual(row['informative'][1], 2*row['centers'][1])
            self.assertNotEqual(*row['answers'])
        self.assertEqual(result['high_price_structural_recovered'], 96)

    def test_controls(self):
        for sign in (-1, 1):
            for key in [None]+b.GLYPHS:
                env = 'line' if key is None else 'key',key,sign
                self.assertEqual(a.direct(lambda w:b.quote(env,w)), (env,63))

    def test_last_edge(self):
        # No reciprocal edges on 1..23, no self-loops. Require the row 24 argument.
        m = {i: {1+(i+d-1)%23 for d in range(1,12)}|{24} for i in range(1,24)}
        m[24] = set(range(13,25))
        for kind in ('optimal','suffix'):
            env = (kind,m,1)
            self.assertEqual(a.direct(lambda w:b.quote(env,w)), (env,64))


if __name__ == '__main__':
    unittest.main()
