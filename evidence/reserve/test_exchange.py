import unittest
import numpy as np
from itertools import product
from .exchange import exchange,ALPHABET
from .test_rival import fixture,observed
from .coverage import decode,PAIRS
from .port import program,OPEN


class Blocks(unittest.TestCase):
    def test_scope(self):
        rng = np.random.default_rng(7412)
        for mode,kind in [(1,'reserve'),(2,'fill')]:
            model = fixture(456,kind)
            word = ''.join(ALPHABET[PAIRS.index(tuple(e))] for e in model['jobs'])
            x = OPEN+[v.tolist() for v in rng.integers(1,25,size=(6,14))]
            y = [observed(model,u) for u in x]
            bank = [[mode,0,0,word]]
            guide = np.zeros((24,24))
            baseline = exchange(x,y,bank,guide,0)
            active = exchange(x,y,bank,guide,.45)
            self.assertEqual(active,baseline)
            self.assertEqual(active['work']['blocks'],135)
            self.assertEqual(active['work']['best'],0)
            self.assertGreater(active['work']['triple'],0)
            for row in active['work']['bank']:
                k,jobs = decode(row)
                program(k,list(map(list,jobs)))
            self.assertEqual([observed(active['chosen'],v) for v in x],y)
            self.assertRaises(ValueError,exchange,x,y,bank,np.ones((1,1)),0)
