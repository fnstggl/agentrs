import unittest
import numpy as np
from .host import install,device
from .investigate import buy,menu,propose
from .links import sites
from .policy import policies,predict


class PathValue(unittest.TestCase):
    def test_blind(self):
        for s in ('spread','blindpath'):
            a=buy(s,0,device(install(145,'Lag')))
            b=buy(s,0,device(install(151,'Flat')))
            self.assertEqual(a['x'],b['x'])
            self.assertEqual([z['work'] for z in a['log']],[z['work'] for z in b['log']])

    def test_prefix_and_exposure(self):
        a=buy('delayed',0,device(install(145,'Lag')))
        for j in (4,12,16,24,31):
            word,info=propose(a['x'][:j],a['y'][:j],'delayed',0)
            self.assertEqual((word,info),(a['x'][j],a['log'][j]['work']))
            p,u,w=menu(a['x'][:j])
            self.assertTrue(np.isin(u,w).any(1).all())
            np.testing.assert_equal(u,sites(p))
        y=buy('delayed',0,device(install(151,'Flat')))
        self.assertNotEqual(a['x'],y['x'])

    def test_blind_columns(self):
        p=policies()[0]['fits']['blindpath']['parameters']
        x=np.random.default_rng(6712).random((4,36))
        y=predict(p,x)
        x[:,12:]=0
        np.testing.assert_array_equal(y,predict(p,x))
