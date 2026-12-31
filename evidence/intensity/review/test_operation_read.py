"""Mutation and rank checks for the independent operational reader."""
import unittest
import numpy as np
if __package__:
    from . import operation_read as r
else:
    import operation_read as r


class Operation(unittest.TestCase):
    def test_pair(self):
        signal=np.array([[-3.,1.,3.,-1.],[1.,-2.,2.,-1.],[1.,1.,-1.,-1.]])
        y=signal[1]+3*signal[2]
        idx,value,singular=r.winner(signal@signal.T,signal@y)
        self.assertEqual((idx,singular),((1,2),0))
        self.assertAlmostEqual(value,y@y)
        self.assertEqual(r.residual_ranking(signal,y)[0],idx)
        signal[0]=signal[2]
        self.assertEqual(r.winner(signal@signal.T,signal@y)[2],1)

    def test_price_and_deadline(self):
        x,y=r.a.OPEN,[[0.]*8]*2
        setup=dict(cpu=2.,wall=3.,kib=1024)
        cost=dict(cpu=3.,wall=5.,kib=2048)
        row=dict(n=2,read=r.a.sha([x,y]),kept=81,cost=cost,
                 cumulative=r.a.bill(setup,cost),ok=True)
        r.event_check(row,setup,True,81,x,y)
        for changes in (dict(kept=80),dict(ok=False),dict(cumulative=cost),
                        dict(read=r.a.sha([x[::-1],y])),dict(n=1),dict(cost=setup)):
            with self.assertRaises(ValueError):
                r.event_check(dict(row,**changes),setup,True,81,x,y)
        with self.assertRaises(ValueError):
            r.event_check(row,setup,False,81,x,y)
        high=dict(cost,cpu=3.1)
        with self.assertRaises(ValueError):
            r.event_check(dict(row,cost=high,cumulative=r.a.bill(setup,high)),setup,True,81,x,y)

    def test_harm(self):
        f=np.zeros((2,8,2))
        y=np.zeros((2,8))
        target=np.tile([159,160,161,0,0,0,0,0],(2,1))
        row=dict(head=r.head(f,y),graph=dict(sha='x'))
        v=dict(n=2,sha='x',hits=14,mask='dfdf',q=.875)
        self.assertEqual(r.evaluate(row,v,True,f,f,target,y),.875)
        for changes in (dict(mask='dfef'),dict(hits=13),dict(q=0.),dict(sha='y')):
            with self.assertRaises(ValueError):
                r.evaluate(row,dict(v,**changes),True,f,f,target,y)
        with self.assertRaises(ValueError):
            r.evaluate(dict(row,head={}),v,True,f,f,target,y)
        self.assertEqual(r.evaluate(row,dict(v,q=0.),False,f,f,target,y),0.)


if __name__=='__main__':
    unittest.main()
