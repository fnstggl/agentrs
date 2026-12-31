import unittest
import numpy as np
from lab.context_credit import (index,observations,sites,batch,plug,trace,ACTIONS,predict_replacements)
from lab.rollup import build,predict
from .practice import lesson


class Recovery(unittest.TestCase):
    def test_vector(self):
        x = np.asarray(observations(73122))
        tree = ['delta',['sub',2,['min',5,3]]]
        path, = sites(tree)
        values = batch(tree,path,x)
        predicted = predict_replacements(tree,path,x,-trace(tree,x[:16]))
        for j, candidate in enumerate(ACTIONS):
            expr = plug(tree,path,candidate)
            np.testing.assert_array_equal(trace(expr,x),values[j])
            if j%17==0:
                compiled = predict(build(expr).dump(),x)
                np.testing.assert_array_equal(compiled,values[j])
                np.testing.assert_array_equal(predicted[0][j]*compiled[16:],predicted[1][j])

    def test_holdout(self):
        data = index()
        self.assertEqual(sum(map(len,data.values())),76050)
        for i in range(74210,74221):
            got = lesson(i,data)
            self.assertGreaterEqual(got['fits'],1)
            self.assertLessEqual(got['fits'],got['trials'])
            self.assertEqual(len(got['future']),16)
            if got['site'] is not None and got['verified']:
                self.assertEqual(max(got['hits']),128)

    def test_arity(self):
        self.assertEqual(list(sites(['lag',2])),[()])
        self.assertEqual(list(sites(1)),[])
        self.assertEqual(len(ACTIONS),135)
