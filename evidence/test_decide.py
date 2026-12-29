import unittest
from lab.decide import source,report,score
from lab.attain import Adaptive
from lab.cost import Meter

class Fixture(Adaptive):
    def begin(self,v):
        from lab.baselines import association
        if sum(association(v)==1)==1:
            from lab.reader import Reader
            Reader.begin(self,v)
            self.goal=[]
            self.read=True
            self.keys=dict(v.items)
        else:
            super().begin(v)


class Gate(unittest.TestCase):
    def test_require_all(self):
        self.assertEqual(score(.8,.05,.01,.01,.75,.05),'pass')
        for j in range(6):
            row=[.8,.05,.01,.01,.75,.05]
            row[j]+=.01 if j==5 else -.01
            self.assertNotEqual(score(*row),'pass')
        with self.assertRaises(ValueError):
            report([])

    def test_buyer(self):
        m=Meter()
        z=source(111,0,Fixture(),{},m)
        self.assertTrue(z['goal']['both'])
        self.assertEqual(z['high'][0][2],'8')
        self.assertEqual(z['free'][0][0],1)
        self.assertEqual(z['copies']['live'],z['copies']['restored'])
        self.assertEqual(z['duplicate']['replay']['novel'],0)
        self.assertEqual(z['copies']['restart']['quality'],z['copies']['live']['quality'])
        self.assertGreater(m.bill().fees,0)
