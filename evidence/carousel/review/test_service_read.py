"""Small service probes including an ideal Warm hit absent in the real logs."""
import unittest
import numpy as np
if __package__:
    from . import service_read as c
else:
    import service_read as c


class Service(unittest.TestCase):
    def test_erase_match(self):
        # A three-row toy slate. The empty program requires offset 2,
        # and the previously installed one requires offset 1.
        z=np.array([[0,0,1,1],[1,1,1,1],[2,1,0,0]],np.int8)
        y=np.array([2,2,2,2])
        first=c.votes(z[:,:2],y[:2])
        all_votes=c.votes(z,y)
        warm=c.memory('warm',2,z[:,:2],first,1,1,0)
        erase=c.memory('erase',2,z[:,:2],first,1,1,0)
        self.assertNotEqual(warm[1],erase[1])
        self.assertEqual(warm[2],erase[2])
        self.assertEqual(c.next_choice('warm',warm[0],2,all_votes,z,y,False),(1,'matches',2))
        self.assertEqual(c.next_choice('erase',erase[0],2,all_votes,z,y,False),(2,None,2))
        y[2:]=3
        self.assertEqual(c.next_choice('erase',erase[0],2,c.votes(z,y),z,y,False),(0,'matches',2))
        self.assertEqual(c.next_choice('warm',warm[0],2,c.votes(z,y),z,y,False),(2,None,2))
        bad=(warm[0][0],1-z[:,:2],first,1,1)
        with self.assertRaisesRegex(ValueError,'stored raw'):
            c.next_choice('warm',bad,2,c.votes(z,y),z,y,False)
        bad=(2,z[:,:2],first+1,1,1)
        with self.assertRaisesRegex(ValueError,'increment'):
            c.next_choice('warm',bad,2,c.votes(z,y),z,y,False)

    def test_frozen_and_budget(self):
        state,_,_=c.memory('frozen',16,None,None,382,4,0)
        self.assertEqual(c.next_choice('frozen',state,35,None,None,[0]*20,False),(382,'body',0))
        self.assertTrue(c.cap(dict(cpu=5.,wall=6.,kib=512*1024),5))
        self.assertFalse(c.cap(dict(cpu=5.001,wall=6.,kib=512*1024),5))
        self.assertFalse(c.cap(dict(cpu=1.,wall=2.,kib=1+512*1024),20))
        q=c.score(np.array([2,2]),[[0]*6,[0]*6],[3,4],np.full(256,4,'u1'),np.full(256,5),False,'x')
        self.assertEqual(q['head'],1)
        self.assertEqual(q['strata'],[128,128])
        self.assertEqual(q['q'],0)

    def test_vm_delay(self):
        rows=[[1]*7,[-1]*7]+[[0]*7 for _ in range(4)]
        x=[[0,0,0,1,1,1],[0,0,1,0,1,1]]
        self.assertEqual([3,2],c.execute(c.s.graph([2],rows)['raw'],x).tolist())
        self.assertEqual([2,2],c.execute(c.s.graph([],rows)['raw'],x).tolist())


if __name__=='__main__':
    unittest.main()
