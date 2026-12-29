import unittest
from teaching_study import torch,S,archives,stop,np,play,F


class Checks(unittest.TestCase):
    def test_self_application(self):
        groups=archives()[0]
        p=S.initial(torch.Generator().manual_seed(9))
        t=S.train(p,p,groups,9,6)
        a=S.train(t,t,groups,10,4)
        b=S.train(p,t,groups,10,4)
        self.assertFalse(torch.equal(p,t))
        self.assertFalse(torch.equal(a,b))
        self.assertTrue(torch.equal(a,S.train(t,t,groups,10,4)))

    def test_causal(self):
        x=torch.randn(5,8,14)
        x[:,:,0]=torch.arange(8)
        w=torch.zeros(15)
        w[0]=-1
        w[-1]=2.5
        self.assertTrue(np.all(stop(w,x)==3))
        x[:,4:]=500.
        self.assertTrue(np.all(stop(w,x)==3))

    def test_prefix(self):
        g=torch.Generator().manual_seed(762)
        x=torch.randn(152,5,generator=g)
        y=torch.randn(152,generator=g)
        bank=(F.A.Bank(torch.randn(1,8,generator=g),torch.tensor([False])),
              F.E.B.Piece(torch.randn(1,9,generator=g),400))
        v=torch.tensor([.8,.6])
        all_=play(x,y,bank,v)
        for limit in [0,3,4,8]:
            part=play(x,y,bank,v,lambda row:row[0]>=limit)
            self.assertEqual(part['ids'],all_['ids'][:limit])
            self.assertEqual(part['loss'],all_['loss'][:limit+1])
            self.assertEqual(part['fits'],(1+limit//4)*61600+4000*(1+limit))

if __name__=='__main__':
    unittest.main()
