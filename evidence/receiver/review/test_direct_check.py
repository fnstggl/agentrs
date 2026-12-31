"""Synthetic checks for the direct-only phase and handoff."""
import unittest
import numpy as np

if __package__:
    from . import direct_check as d
else:
    import direct_check as d


class Direct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader=d.Reader()

    def test_prior_and_bypass(self):
        r=self.reader.early(False,())
        self.assertEqual(r['action'],0)
        self.assertEqual(r['prior_units'],4*d.N*d.N)
        self.assertEqual(r['one_units'],2*d.N*d.N*37//64)
        self.assertEqual(r['ranked_queries'],256)
        route=self.reader.early(True,((0,1),(1,1)))
        self.assertEqual((route['action'],route['one_units'],route['ranked_queries']),(2,0,1))
        with self.assertRaises(ValueError):
            self.reader.early(False,((256,0),))

    def test_matrix(self):
        # A synthetic guard row. Filter rows literally and count each column.
        table=self.reader.r.T
        target=table[345]
        history=()
        available=set(range(256))
        for _ in range(14):
            linear=not any(bit for _,bit in history)
            mass=2*d.N*(len(table)+linear*d.N)
            yes=table.sum(axis=0,dtype=np.int64)*2*d.N
            remaining=min((abs(mass-2*int(yes[i])),i) for i in available)[1]
            info=self.reader.early(False,history)
            self.assertEqual((remaining,mass,int(yes[remaining])),
                             (info['action'],info['prior_units'],info['one_units']))
            bit=int(target[remaining])
            available.remove(remaining)
            table=table[table[:,remaining]==bit]
            history+=((remaining,bit),)
        stat=self.reader.early(False,history)
        self.assertEqual(stat,self.reader.r.condition(False,history,False)[0])
        self.assertEqual(stat['count'],2*d.N*len(table))

    def test_signed_mass_corruption(self):
        r=self.reader.early(False,())
        fake=dict(r,sign=1,conditioning_word_positions=0,peak_per_mode=1,
                  splits=0,pruned=0,unions=0,action_box_pairs=2*d.cold.ACTIONS)
        with self.assertRaises(ValueError):
            d.cold.compare(fake,r,1,())
        fake['one_units']=r['prior_units']-r['one_units']
        d.cold.compare(fake,r,1,())


if __name__=='__main__':
    unittest.main()
