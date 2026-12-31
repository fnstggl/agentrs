"""Negative tests of the independent acquisition and rate reader."""
import unittest
from copy import deepcopy
from pathlib import Path
import json
import numpy as np

if __package__:
    from . import check_tariff as v
else:
    import check_tariff as v


class TestTariff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        home=Path('changeover')
        cls.row=v.archive(home,'tapes','balanced')[3]
        cls.record=json.loads((home/'check-balanced.json').read_bytes())[3]

    def test_paid(self):
        row=deepcopy(self.row)
        row['prices']['16']['tokens']-=1
        with self.assertRaisesRegex(ValueError,'bill'):
            v.evidence(row)
        row=deepcopy(self.row)
        row['data']['y'][3]+=.25
        row['sha']=v.c.sha([row['data']['x'],row['data']['y']])
        with self.assertRaisesRegex(ValueError,'stream'):
            v.evidence(row)

    def test_rank(self):
        self.assertEqual(v.rank([[0,0,0],[2,4,6],[3,6,9]]),1)
        self.assertEqual(v.rank([[1,1,0],[1,0,1],[2,1,1]]),2)
        self.assertEqual(v.rank([[1,1,0],[1,0,1],[1,1,1]]),3)

    def test_head_tamper(self):
        cap=deepcopy(self.record)
        cap['caps']['32']['head'][1]+=.001
        with self.assertRaisesRegex(ValueError,'calibration'):
            v.check_true(self.row,cap,v.balanced())

    def test_qualified_counts(self):
        patterns=v.c.family(1)
        words=[[],[0,0],[1,2,3,3],[3,2,1,3,3],[4]*8]
        for law,values in zip(v.c.LAWS[3:],v.dictionary(words,np.asarray(patterns,dtype=np.int8))):
            self.assertEqual(values.tolist(),[v.c.channels(law,patterns,w) for w in words])


if __name__=='__main__':
    unittest.main()
