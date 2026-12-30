import unittest
from lab.signal_capacity import prove
class Proof(unittest.TestCase):
    def test_reachability(self):
        r=([[1,0,0,0],[0,1,1,1]],[0,1])
        self.assertEqual(prove(r[0],r,[0,1]),(True,True,None))
        self.assertEqual(prove(r[0],r,[1,0]),(True,False,None))
        self.assertEqual(prove([[0]*4],r,[0]),(False,False,[(),(0,)]))
