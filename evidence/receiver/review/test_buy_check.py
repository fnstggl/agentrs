"""Small exhaustive action check, sign and inconsistent evidence fixtures."""
import unittest

import numpy as np

if __package__:
    from . import buy_check as b
else:
    import buy_check as b


class TestBuyer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader=b.Survey()

    def test_all_action_totals(self):
        rows=np.array([0,998])
        support=[(rows,1<<115|1<<562,1<<1900,[])]
        observed=self.reader.votes(support)
        expected=np.zeros(b.ACTIONS,dtype=int)
        words=[b.word(i) for i in range(b.ACTIONS)]
        for i in rows:
            a=b.core.literals(self.reader.codes[i])
            for name,j in [('latch',115),('latch',562),('recheck',1900)]:
                d=b.core.literals(self.reader.codes[j])
                expected+=b.replies([name,a,d],words)
        np.testing.assert_array_equal(expected,observed)

    def test_commissioned(self):
        receipts,_=self.reader.condition(False,(),True)
        self.assertEqual(receipts['prior_units'],4*b.N**2)
        self.assertEqual(receipts['action'],0)
        self.assertEqual(receipts['one_units'],2*b.N**2*148//256)
        signed=dict(receipts,sign=1,splits=0,unions=0,pruned=0,peak_per_mode=1,
                    action_box_pairs=2*b.ACTIONS,conditioning_word_positions=0)
        with self.assertRaises(ValueError):
            b.compare(signed,receipts,1,())
        signed['one_units']=signed['prior_units']-signed['one_units']
        b.compare(signed,receipts,1,())
        signed['action']=1
        with self.assertRaises(ValueError):
            b.compare(signed,receipts,1,())

    def test_impossible(self):
        with self.assertRaises(ValueError):
            self.reader.condition(False,((0,0),(0,1)),False)

    def test_shift(self):
        stats,_=self.reader.condition(True,((0,1),(1,1)),True)
        self.assertEqual((stats['count'],stats['prior_units'],stats['action'],stats['one_units']),
                         (0,b.N*b.N,2,0))


if __name__=='__main__':
    unittest.main()
