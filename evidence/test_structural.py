import unittest
from lab.structural_test import twins,screen,prefix,truth
from lab.cost import Meter
from word_exact import _compare

class Twin(unittest.TestCase):
    def test_shared(self):
        cases=twins(611)
        self.assertEqual(len(cases),6)
        for name,(old,left,right) in cases.items():
            self.assertEqual(truth(left,prefix()),truth(right,prefix()))
            self.assertEqual(truth(old,prefix()),truth(right,prefix()))
            if name!='keep':
                self.assertFalse(_compare(left,right)['exact'])
        m=Meter()
        rows=screen(611,m)
        self.assertEqual(len(rows),12)
        self.assertTrue(all(r['restored']==r['quality'] for r in rows))
        self.assertTrue(all(not r['covered'] for r in rows if r['name']=='absent'))
        self.assertTrue(any(r['cut']<r['quality'] for r in rows))
        self.assertTrue(all(not r['changed'] for r in rows if r['name']=='keep'))
        self.assertGreater(m.bill().proposals,0)
