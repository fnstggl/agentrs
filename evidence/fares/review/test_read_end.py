"""Negative and invariance checks on fresh, invented inputs."""
import unittest
import numpy as np
if __package__:
    from .read_plan import plans,features,incentive,votes
else:
    from read_plan import plans,features,incentive,votes


class End(unittest.TestCase):
    def setUp(self):
        self.x=[[3]*8]*3+[[3,i*4]*4 for i in range(1,9)]+[[3]*8]*4
        self.y=[8]*15
        self.q=np.ones(24)
        self.q[0]=0
        self.slot=[0,5,4,3,2,1]+list(range(6,24))
        estimates=np.zeros((3,24,2)).tolist()
        self.z=dict(q=self.q,estimates=estimates,empty=estimates)

    def test_frozen(self):
        with self.assertRaises(ValueError):
            plans(self.z,self.x+[[3]*8],self.y+[1],self.slot,[3]*8)
        with self.assertRaises(ValueError):
            features(self.x+[[3]*8],self.y+[1],self.q,[])

    def test_slot_tie_and_reversal(self):
        a=plans(self.z,self.x,self.y,self.slot,[3]*8)
        b=plans(self.z,self.x,[-q for q in self.y],self.slot,[3]*8)
        for name,v in a.items():
            self.assertEqual(v['route'],-1 if name=='fixed' else 5)
            self.assertEqual(v['word'],b[name]['word'])
            self.assertEqual(v['forecast'],-b[name]['forecast'])
            self.assertNotEqual(v['before'],b[name]['before'])

    def test_blind_and_ordinal(self):
        u=features(self.x,self.y,self.q,[0,1,2])
        v=features(self.x,[4]*15,-self.q,[0,1,2])
        self.assertTrue(np.array_equal(u[:,:,:4],v[:,:,:4]))
        self.assertFalse(np.array_equal(u,v))
        self.assertEqual(u[0,1,8].item(),-1)
        self.assertEqual(v[0,1,8].item(),1)
        self.assertEqual(u[0,9,:4].tolist(),[0.,0.,1.,0.])
        self.assertEqual(v[0,0,9].item(),.5)

    def test_link_reward(self):
        z=dict(estimates=np.zeros((3,24,2)).tolist(),empty=np.zeros((3,24,2)).tolist(),
               packet='000102030405',available=list(range(6)))
        z['estimates'][0][0][1]=1
        z['estimates'][0][1][1]=.25
        z['estimates'][0][6][1]=.5
        weights,_=votes(dict(intact=z),0,'intact')
        self.assertEqual(weights[0],0)
        self.assertEqual(weights[6],.5)
        a=np.zeros((3,26),dtype='u1')
        a[1:,0]=[2,3]
        a[1:,2:]=np.repeat(np.arange(4),6)
        a[2,[3,8]]=[1,0]
        np.testing.assert_array_equal(incentive(a,weights,0),[0,.125,.25])


if __name__=='__main__':
    unittest.main()
