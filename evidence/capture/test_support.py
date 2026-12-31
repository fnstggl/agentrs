import unittest
import numpy as np
from .support import score,fit,toy
from .control import freeze


class Posterior(unittest.TestCase):
    def test_marginal(self):
        z = np.array([[2,-1,4],[-6,-1,-2],[2,6,-2]])
        r = score(z,[3,5,4])
        self.assertEqual(r['ceiling'],7+8+9)
        self.assertEqual(r['utility'],[7+8+3,5+8+9,7+4+9])
        self.assertEqual(r['best'],1)
        self.assertEqual(r['denominator'],36)
        self.assertEqual(r['unanimous'],0)
        self.assertLess(max(r['utility']),r['ceiling'])
        with self.assertRaises(ValueError):
            score(z,[1,2,-1])
        with self.assertRaises(ValueError):
            score(z,[2**63,1,1])

    def test_tie(self):
        x = toy()[:16,:8].copy()
        x[:,:,1] = x[:,:,0]
        y = x[:,:,0]
        def support(a,b,scale,limit):
            return [0,1],dict(complete=True,canonical=2,sign_tie=False,masses=[3,1],
                               total_mass=4,signs=[1,1],costs=[0,0])
        plan,bill = fit(x.tolist(),y.tolist(),{},support)
        self.assertEqual(plan['graph'],freeze(0))
        self.assertIsNone(plan['fallback'])
        self.assertEqual(plan['forecast']['best'],0)
        with self.assertRaises(ValueError):
            fit(x.tolist(),(-y).tolist(),{},support)

    def test_abstain(self):
        for result in (None,[],[0]):
            def support(a,b,scale,limit):
                return result,dict(sign_tie=True)
            p,_ = fit([],[],{'survivors':[4]},support)
            self.assertIsNotNone(p['fallback'])
            self.assertNotIn('forecast',p)
            self.assertEqual(p['graph'],freeze(4))
