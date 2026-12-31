import unittest
import numpy as np
from lab.prefill import build,results,probe
from .host import KINDS,reference,goals
from .evaluate import surgery,contrasts


class Interventions(unittest.TestCase):
    def test_exact(self):
        for k in KINDS:
            model,_ = reference(187111,k)
            raw = build(model).dump()
            x = goals(187111)
            a = surgery(raw)
            self.assertEqual(raw,a['restore'])
            np.testing.assert_equal(results(a['sham'],x),results(raw,x))
            blank = build(['flat',model[1],[],[]]).dump()
            np.testing.assert_equal(results(a['cut'],x),results(blank,x))
            self.assertEqual(raw==a['cut'],k in KINDS[:3])

    def test_collision(self):
        model,_ = reference(187112,'last')
        r = model[3].index(model[2][0])
        x = [[1],[1,12]]+[probe([(0,v)],r) for v in (0,2,4)]
        raw = build(model).dump()
        y = results(raw,x).tolist()
        self.assertEqual(contrasts(x,y,y),[3,3,3])
        self.assertEqual(contrasts(x,y,results(surgery(raw)['cut'],x)),[3,0,0])
        self.assertEqual(contrasts(x,y,[6-v for v in y])[:2],[3,3])
