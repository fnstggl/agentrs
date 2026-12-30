import unittest,json,lzma,base64
from pathlib import Path
from collections import Counter
from .algebra import operators,associative,observed,shortest,sham,closure
from .audit import verify,prove

class Pilot(unittest.TestCase):
    def setUp(self):
        payload=Path(__file__).with_name('first.xz.b64').read_bytes()
        self.case=json.loads(lzma.decompress(base64.b64decode(payload)).splitlines()[0])
    def test_space(self):
        pool=list(operators())
        self.assertEqual(len(set(pool)),130)
        self.assertEqual(sum(associative(o,Counter()) for o in pool),20)
    def test_conflict(self):
        with self.assertRaises(ValueError):
            observed([((0,)*12,(0,)*12),((0,)*12,(1,)*12)])
    def test_witness(self):
        r=self.case['arms']['live']
        g=r['graphs']['16']
        self.assertIsNone(shortest(g['held'],sham(g['held']),len(g['held'])**2))
        self.assertTrue(prove(g['held'],[0,1],self.case['seed'])['equal'])
        self.assertFalse(prove(g['held'],[1,0],self.case['seed'])['equal'])
        self.assertIsNotNone(shortest(g['held'],g['cut']))
    def test_changed_forecast(self):
        f=self.case['arms']['live']['log'][0]['forecasts']
        f[0][0][0]^=1
        with self.assertRaises(ValueError):verify(self.case)
    def test_changed_refit(self):
        self.case['arms']['live']['scores']['32']['held']['head'][1]^=1
        with self.assertRaises(ValueError):verify(self.case)
    def test_changed_lock(self):
        self.case['arms']['live']['graphs']['32']['held'][0][0][0]^=1
        with self.assertRaises(ValueError):verify(self.case)
