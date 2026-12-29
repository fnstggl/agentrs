import unittest
from lab.dissent import challenge
from lab.cost import Meter
from lab.posterior import predict,revise

class Dissent(unittest.TestCase):
    def test_new_prediction(self):
        initial=dict(graph=[[0]*4],labels=[0])
        alias=dict(graph=[[1]*4,[0]*4],labels=[0,0])
        m=Meter()
        history=[((2,),(0,1))]
        z=challenge([initial,alias],history,m,32)
        self.assertIsNotNone(z)
        before=z['forecast']
        probe=z['probe']
        self.assertNotEqual(probe,(2,))
        self.assertTrue(all(predict(a,probe)==z['incumbent'] for a in [initial,alias]))
        self.assertNotEqual(before,z['incumbent'])
        target=dict(graph=[[0,0,1,0],[0]*4],labels=[0,1])
        after=predict(target,probe)
        self.assertEqual(after,before)
        outcome=revise(initial,[alias],[z['candidate']],[(probe,after)],m)
        self.assertEqual(outcome[0]['kind'],'edit')
        self.assertTrue({'noise','keep','scratch'}<={r['kind'] for r in outcome})
        self.assertIsNone(challenge([initial,alias],history,m,1))
        self.assertIsNone(challenge([initial,target],history,m,32))
