import unittest
import numpy as np
from random import Random
from .interface import OPEN
from .network import FLOOR,Preference
from .value_features import forecasts
from .investigate import decision
from .value_train import regress


class ValueTests(unittest.TestCase):
    def test_conditional_forecasts(self):
        order = np.arange(25)
        p = ((order[:,None]>order[None,:])*1.)[None,:,:]
        x = np.array([[[2,0,1,0,2,0,1,0,2],[1,1,1,1,1,1,1,1,1]]])
        q,r = forecasts(p,np.array([.7]),x)
        direct = np.zeros(8)+FLOOR
        alternate = np.where(np.arange(8)%2,1-FLOOR,FLOOR)
        np.testing.assert_allclose(r[0,0,:,0],direct)
        np.testing.assert_allclose(r[0,0,:,1],alternate)
        np.testing.assert_allclose(q[0,0],.3*direct+.7*alternate)
        np.testing.assert_allclose(q[0,1],direct)

    def test_blind(self):
        weights = {('blind',10000):np.arange(20)}
        model = None,weights,None
        x = list(map(list,OPEN))
        a = decision('exposure',model,x,None,100,1)
        self.assertEqual(a,decision('exposure',model,x,object(),100,1))
        self.assertIsNone(a['forecast'])

    def test_pairing(self):
        r = np.random.default_rng(10001)
        x = r.normal(size=(200,2,6))
        b = r.normal(size=6)
        y = (x[:,1]-x[:,0])@b
        coef = regress(x,y)
        np.testing.assert_allclose(coef,regress(x[:,::-1],-y))
        np.testing.assert_allclose(b,coef,atol=.0001)
        a = x.std((0,1))
        d = (x[:,1]-x[:,0])/a
        w = a*coef
        def objective(t):
            return np.sum((d@t-y)**2)+.01*t@t
        direction = r.normal(size=6)*1e-5
        self.assertAlmostEqual(objective(w+direction),objective(w-direction),places=10)

    def test_prefix(self):
        import torch
        torch.manual_seed(123)
        model = Preference(),{('two',10000):np.ones(88)},'fixture'
        x = list(map(list,OPEN))+[[4,8,6,4,2,2,4,6,0]]
        y = [[0]*8,[1]+[0]*7,[1]*8]
        before = decision('two',model,x,y,123,0,2)
        y[-1] = [0]*8
        self.assertEqual(before,decision('two',model,x,y,123,0,2))
        self.assertNotEqual(before['state'],decision('two',model,x,y,123,0)['state'])
