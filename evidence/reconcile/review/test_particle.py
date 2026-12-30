"""Small fabricated checks of the independent conditional and fresh probabilities."""
from fractions import Fraction
from math import exp,log,prod
import unittest

import numpy as np
if __package__:
    from . import particle as r
else:
    import particle as r


def scalar(spec,row):
    law,p,q=spec
    h,x,y,b=row
    base={"direct":[4]*4,"range":[4,6,4,2],"peak":[1,3,5,7]}[law]
    signal=[]
    for j,obs in enumerate(b):
        v=x[p[j]]
        if law=="range":v=abs(v-y[q[j]])
        if law=="peak":v=max(v,h[q[j]])
        signal.append(Fraction(3,5)*int(v==obs)+Fraction(base[obs],40))
    return prod(signal),prod(Fraction(base[k],16) for k in b)


class Review(unittest.TestCase):
    def test_fresh_and_conditioned(self):
        p=r.ID
        q=p[3:]+p[:3]
        terms=[["range",p,q],["direct",q,[]],["peak",q,p]]
        support=list(zip(terms,[.25,.25,.5]))
        x=np.random.default_rng(67551204).integers(4,size=(64,4,9))
        fresh,d=r.mix(support,x)
        pool,_=r.mix(support,x,True)
        for i,row in enumerate(x.tolist()):
            values=[scalar(k,row) for k in terms]
            combined=[sum(Fraction(w)*pair[j] for (_,w),pair in zip(support,values))
                      for j in range(2)]
            self.assertAlmostEqual(fresh[i],float(combined[0]/sum(combined)),places=14)
            self.assertAlmostEqual(pool[i],sum(w*float(a/(a+b)) for (_,w),(a,b) in zip(support,values)),
                                   places=14)
            self.assertEqual(d[:,i].tolist(),[int(a>=b) for a,b in values])
        self.assertGreater(float(np.max(abs(fresh-pool))),.01)
        with self.assertRaises(ValueError):r.mix(support[:-1],x)
        with self.assertRaises(ValueError):r.mix([[["range",p,p[:-1]+[1]],1.]],x)

    def test_special_sums(self):
        # Only X[0] differs. There are nine equally probable positions for it.
        x=np.zeros((46,4,9),int)
        x[:,1,0]=1
        x[:18,3,3]=1
        z=np.full(46,-1)
        z[:5]=1
        z[5:14]=0
        logs,draws=r.exact_origins(x,z)
        for law_index,law in enumerate(r.NAMES):
            weights=[]
            for j in r.ID:
                p=r.ID.copy()
                p[0],p[j]=p[j],p[0]
                vals=[]
                for row,state in zip(x.tolist(),z):
                    joint,noise=scalar((law,p,r.ID),row)
                    v=joint if state==1 else noise
                    if state<0:v=(joint+noise)/2 if law_index==0 else noise
                    vals.append(log(float(v)))
                weights.append(sum(vals))
            if law_index==0:self.assertAlmostEqual(logs[0],weights[0],places=9)
            self.assertAlmostEqual(logs[1+law_index],float(np.logaddexp.reduce(weights))-log(9),places=9)
        self.assertEqual(sum(draws.values()),256)

    def test_schedule(self):
        # The final prefix must receive a refresh even when the last batch is short.
        self.assertIn((8,0,144),r.schedules(32,False))
        self.assertNotIn((8,0,143),r.schedules(32,False))
        self.assertNotIn((7,7,120),r.schedules(32,True))
        self.assertNotIn((16,16,136),r.schedules(16,False))
        self.assertIn((16,16,136),r.schedules(16,True))

    def test_proxy_rejection(self):
        support=[[["direct",r.ID,[]],1.]]
        a=r.proxy(support)
        p,d=r.mix(support,a)
        w=dict(selected=0,expected_proxy_accuracy=float(np.maximum(p,1-p).mean()))
        self.assertEqual(r.point(w,support,r.Counter()),support[0][0])
        with self.assertRaises(ValueError):r.point(dict(w,selected=1),support,r.Counter())
        with self.assertRaises(ValueError):r.point(dict(w,expected_proxy_accuracy=.5),support,r.Counter())


if __name__=="__main__":
    unittest.main()
