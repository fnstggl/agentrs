from itertools import product
from random import Random
import unittest
import numpy as np
from .host import evaluate,install
from .constraints import infer,aligned,verify,compact,clauses,closure,BITS
from .test_layout import matrix
from .port import OPEN


class Deductions(unittest.TestCase):
    def test_never_prune(self):
        r = Random(941)
        x = OPEN+[[r.randrange(25) for _ in range(28)] for j in range(30)]
        for n in (4,16,32):
            for k in ('Flip','Line','Key','Optimal','Suffix'):
                env = install(82344,k)
                a,d = aligned(x[:n],[evaluate(env,w) for w in x[:n]])
                if k in ('Flip','Line','Key'):
                    self.assertEqual(compact(a,d)['kind'],env[0])
                    continue
                mat = np.array(matrix(env[1]))
                state = infer(a,d)[env[0]]
                self.assertEqual(verify(a,d,env[0],mat)[0],0)
                known = state['fixed']>=0
                np.testing.assert_array_equal(mat[known],state['fixed'][known])
                ids = np.r_[mat.ravel(),0][state['index']]@np.array([1,2,4])
                self.assertTrue(np.all((state['masks']>>ids)&1))
                self.assertIsNone(compact(a,d))

    def test_isolated(self):
        x = OPEN+[[4,4,0,6,5,0]+[0]*22]
        for label in ('Optimal','Suffix'):
            env=install(52534,label)
            a,d=aligned(x,[evaluate(env,w) for w in x])
            for q in infer(a,d).values():
                self.assertEqual(q['seen'],2)
                self.assertEqual(q['fixed'][3,3],int(4 in env[1][4]))
                self.assertEqual(q['fixed'][5,4],int(5 in env[1][6]))

    def test_alias(self):
        a=np.array([[1,1,1,1]])
        d=np.array([[4,1,3,4]])
        self.assertIsNotNone(closure(*clauses(a,d,'suffix')))
        self.assertIsNone(closure(*clauses(a,d,'optimal')))
