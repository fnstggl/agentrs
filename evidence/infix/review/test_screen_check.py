"""Small independent fixtures for compatibility masks and inquiry commitments."""
from itertools import product
import unittest
if __package__:
    from . import screen_check as s
else:
    import screen_check as s


class Compatibility(unittest.TestCase):
    def test_every_rank_pair(self):
        f = [j%7 for j in range(21)]
        slots = s.slots(f)
        # Only subtraction and capped sum appear, including a repeated physical key.
        word = [3,7*3+7+1,7*2+7+2,7*10+7+1,7*9+7+4,7*3+7+3]
        for style in ('pending','priority'):
            accept = [s.matches(style,slots,word,z) for z in range(7)]
            expected = [0]*7
            for u,v in product(range(6),repeat=2):
                rank = u*6**2+v*6**3
                z = s.q.reduce_word(s.reconstruct(style,f,rank),word)
                expected[z]+=6**5
                self.assertEqual([i for i,m in enumerate(accept) if (m>>rank)&1],[z])
            self.assertEqual([a.bit_count() for a in accept],expected)

    def test_lowest_tie(self):
        f = [j%7 for j in range(21)]
        word = [6,7*3+7+5,7*3+7+4]
        self.assertTrue(s.matches('pending',s.slots(f),word,5)&1)
        self.assertFalse(s.matches('priority',s.slots(f),word,5)&1)

    def test_key_chronology(self):
        words = s.fixed()[:3]
        a = s.tape(words,[1,1,5])
        b = s.tape(words,[1,5,5])
        self.assertEqual(a['keys'][:2],b['keys'][:2])
        self.assertNotEqual(a['keys'][-1],b['keys'][-1])
        with self.assertRaisesRegex(ValueError,'budget'):
            s.tape(words,[1,1])

    def test_invalid_calibration(self):
        with self.assertRaisesRegex(ValueError,'letter counts'):
            s.bank(s.fixed()[:16],[1]*16,15)


if __name__=='__main__':
    unittest.main()
