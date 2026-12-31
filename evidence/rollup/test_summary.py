import unittest
from copy import deepcopy
import numpy as np
from lab.context_credit import observations
from lab.compose_log import write
from lab.rollup import trace
from .summary import actions,common,COUNT


class ActionTest(unittest.TestCase):
    def test_path(self):
        x = observations(8382712)[:16]
        y = trace(['lag',['min',0,1]],np.array(x)).tolist()
        _,p = write(x,y,'flat')
        seq = actions(p)
        self.assertEqual(seq.shape,(COUNT,8))
        self.assertEqual(common(seq,seq)['same'],COUNT)
        alt = seq.copy()
        alt[0,3] += 1
        alt[0,5] += 1
        alt[1,-1] += 1
        self.assertEqual(common(seq,alt)['4'],1)
        self.assertEqual(common(seq,alt)['8'],1)
        self.assertEqual(common(seq,alt)['same'],COUNT-2)
        bad = deepcopy(p)
        bad['choices'].append(bad['choices'][-1])
        with self.assertRaises(ValueError):
            actions(bad)
        bad = deepcopy(p)
        bad['choices'][0]['window'] = False
        with self.assertRaises(ValueError):
            actions(bad)
