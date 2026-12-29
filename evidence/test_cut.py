import unittest
from lab.causal import cut
from lab.attain import Adaptive
from lab.worlds.pairs import twins
from lab.cost import Meter


class Cuts(unittest.TestCase):
    def test_equivalent_cost(self):
        m=Meter()
        for seed in range(4):
            z=cut(twins(seed,hidden=False),seed%2,Adaptive(),2,m)
            self.assertTrue(z['matched'])
            self.assertTrue(z['target']['comparison'])
            self.assertFalse(z['sham']['comparison'])
            self.assertEqual(z['target']['fee'],5)
            self.assertEqual(z['sham']['fee'],5)
            self.assertNotEqual(z['proposed'],z['substitute'])
            for k in ('target','sham'):
                self.assertEqual(z[k]['before'],z[k]['restored'])
                self.assertEqual(z[k]['after'][2][0],str(z['proposed']))
        self.assertGreater(m.bill().calls,0)
