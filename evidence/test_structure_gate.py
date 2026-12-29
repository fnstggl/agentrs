import unittest
from lab.fourth import Binding
from lab.decide import structural
from lab.geometry_trial import trial,fixture
from lab.agent import train
from lab.cost import Meter


class StructuralGate(unittest.TestCase):
    def test_stop(self):
        self.assertFalse(structural([0,0],[.1,.2],[0.,0.],True))
        self.assertFalse(structural([.1,.2],[.1,.2],[0.,.02],True))
        self.assertTrue(structural([.1,.2],[.1,.2],[0.,.01],True))

    def test_replay(self):
        m=Meter()
        est=train(m)
        for kind in ('novel','keep','relabel'):
            row=trial(49,kind,1,est,m)
            for k in ['16','32']:
                z=row[k]
                self.assertEqual(z['live'],z['restart'])
                self.assertEqual(z['live'],z['restore'])
            a=fixture(49,kind,0)
            b=fixture(49,kind,1)
            self.assertEqual(a[1:3],b[1:3])
