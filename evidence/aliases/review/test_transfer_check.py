"""Transfer arithmetic checks on invented observations and programs only."""
import unittest
from copy import deepcopy
try:
    from . import transfer_check as q
except ImportError:
    import transfer_check as q


class TestPortable(unittest.TestCase):
    def setUp(self):
        self.params={i:[1,-1,1]+[2]*76 for i in (2,3)}
        self.packet={'edges':'1'+'0'*65,'nodes':q.piece(q.compiled(3,[0]*79,False))}

    def test_timing_and_orientation(self):
        s=('Subscribe',[[1,2,3]],1)
        self.assertEqual(q.clean(s,[[[1,0,6],[0,1],[1]],[[1,0,6],[1,1],[0]]],3),[0,1])
        self.assertEqual(q.r.reversal([1,1,1,1,0,0,0,0],[0]*8),0)

    def test_prior_tie_rejection_and_wrong_wiring(self):
        mass=[1,1,9,1]
        result=q.choose('intact',3,self.packet,mass,self.params)
        self.assertEqual(result['mode'],'Subscribe')
        self.assertFalse(result['used'])
        self.assertEqual(result['condition'],self.params[2])
        self.assertGreater(result['sent'],0)
        mass[2]=8
        accepted=q.choose('intact',3,self.packet,mass,self.params)
        self.assertEqual(accepted['mode'],'Share')
        self.assertEqual(accepted['condition'][13:],[2]+[0]*65)
        wrong=q.choose('wrong',3,self.packet,mass,self.params)
        self.assertEqual(wrong['sent'],accepted['sent'])
        self.assertEqual(wrong['condition'][13:].index(2),10)
        self.assertNotEqual(wrong['hash'],accepted['hash'])
        swapped=deepcopy(self.packet)
        swapped['nodes'][0][-1]+=1
        with self.assertRaises(ValueError):
            q.choose('intact',3,swapped,mass,self.params)
        role=q.choose('role',3,self.packet,mass,self.params)
        self.assertEqual(role['condition'],self.params[3])
        self.assertEqual(role['sent'],10)
