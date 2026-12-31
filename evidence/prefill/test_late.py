import unittest
from .late_recover import repair,NUM,BASE
from .late import alternatives
from .inquiry import charges,questions


class KeyTests(unittest.TestCase):
    def test_distinct(self):
        saved = {k:dict(prefix=k,y=[]) for k in set(BASE)|set(NUM)}
        orig = dict(prefix='original')
        out = repair(saved,orig)
        self.assertEqual(len(out),13)
        self.assertEqual(out['32'],orig)
        self.assertEqual(out['swap32'],saved['32'])
        with self.assertRaises(ValueError):
            repair(saved,dict(prefix='32'))
        with self.assertRaises(ValueError):
            repair(out,orig)

    def test_prices(self):
        x = [[1],[1,12]]+questions(8)[:30]
        arms,_ = alternatives(x)
        for a in arms.values():
            self.assertEqual(a[:16],x[:16])
            self.assertEqual(charges(a),charges(x))
        self.assertEqual(arms['32'][:31],x[:31])
        self.assertNotEqual(arms['32'][-1],x[-1])
