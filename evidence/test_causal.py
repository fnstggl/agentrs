import unittest
from dataclasses import replace
from lab.causal import fork
from lab.attain import Adaptive
from lab.cost import Meter
from lab.worlds.pairs import twins,motion


class Fork(unittest.TestCase):
    def test_links(self):
        m=Meter()
        pair=twins(928,hidden=False)
        t=fork(pair,0,Adaptive(),4,m)
        self.assertEqual(t['live']['digest'],t['restored']['digest'])
        self.assertEqual(t['live']['seq'],t['reader']['seq'])
        self.assertEqual(t['live']['quality'],1.)
        self.assertEqual(t['reader']['quality'],0.)
        self.assertEqual(t['replay']['novel'],0)
        self.assertEqual(t['restart']['quality'],1.)
        self.assertGreaterEqual(m.bill().fits,6)
        self.assertTrue(t['buyer']['true_fit'])
