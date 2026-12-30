import unittest
from itertools import product
from lab.placement_witness import move,challenge
from lab.pressure_check import independent
from lab.chamber import PLAIN

class Placement(unittest.TestCase):
    def test_behavioral(self):
        G=[(3,1),(6,4),(5,4)]
        rule=(((0,1,0),(1,1,2),(2,0,2)),(0,1,0))
        m=G,0,rule
        plans=challenge(m,3)
        self.assertEqual(len(plans),2)
        b=[(1,1)]
        for p in plans:
            n=G,p['to'],rule
            w=p['word']
            self.assertNotEqual(independent(b,m,w),independent(b,n,w))
            for t in range(1,len(w)):
                for a in product(range(8),repeat=t):
                    self.assertEqual(independent(b,m,a),independent(b,n,a))

    def test_alias(self):
        G=[(3,1),(3,1)]
        self.assertIsNone(move((G,0,(((0,1,0),(0,0,0)),(0,1))),1,3))
        self.assertIsNone(move(([(3,1),(2,2)],0,PLAIN),1,3))
        with self.assertRaises(ValueError):move((G,0,PLAIN),0,3)
