"""Late-input and deadline fixtures. No new measurements."""
from copy import deepcopy
import unittest
from random import Random
import numpy as np
if __package__:
    from . import late_check as late,service_check as service
else:
    import late_check as late,service_check as service
a,s=late.a,late.s


class Replay(unittest.TestCase):
    def test_schedule(self):
        r=Random(481823)
        draws=[]
        for _ in range(30):
            u=r.sample(range(4),4)
            orders=[2*u[0]+r.getrandbits(1)]
            for i,j in zip(u,u[1:]):
                orders.append(8+16*r.randrange(5)+4*i+j)
            draws.append(orders)
        x,nx=a.paths()
        self.assertEqual(nx[2:],draws)
        self.assertEqual(x[2:24],draws[:22])
        late.port.proof(x,nx)
        flawed=deepcopy(nx)
        flawed[26][3]=flawed[26][1]
        self.assertRaises(ValueError,late.port.proof,x,flawed)
        self.assertEqual(a.tariff(x,nx)['fork'],dict(requests=40,resets=40,actions=229,
                                                       tokens=149,fields=399))

    def test_branch_inputs(self):
        x,nx=a.paths()
        y=[int(i%5==0) for i in range(32)]
        ny=y[:24]+[1]*8
        branches=a.forks(x,y,nx,ny)
        xx,yy,q,r=late.prepare(branches,'suppress')
        self.assertEqual((xx,yy,q,r),(x[:24],y[:24],x,y))
        xx,yy,q,r=late.prepare(branches,'old')
        self.assertEqual(yy[24:],y[8:16])
        self.assertEqual(q[24:],x[8:16])
        self.assertEqual(late.prepare(branches,'repeat')[1],y[:16]*2)
        self.assertEqual(late.prepare(branches,'neutral')[1],ny)
        changed=late.prepare(branches,'mutate')[1]
        self.assertEqual(sum(i!=j for i,j in zip(y,changed)),8)
        self.assertEqual(late.prepare(branches,'restore')[1],y)

    def test_exact_checkpoint(self):
        x,_=a.paths()
        y=[int(i%3==2) for i in range(32)]
        prior=np.full(a.m.M,1/a.m.M)
        z,w,steps,_=a.walk(x,y,prior)
        v=a.ordered_state(prior,z,y)
        self.assertLess(float(abs(w-v).max()),1e-12)
        y2=y[:24]+[1-i for i in y[24:]]
        _,_,other,_=a.walk(x,y2,prior)
        self.assertEqual(late.port.first(steps,other),25)
        self.assertEqual(steps[:16],a.walk(x[:16],y[:16],prior)[2])

    def test_cache_duplicates(self):
        x=s.START+[[1,2,9]]*6
        y=[0,1]*4
        only,_=service.payload('counts',x,y)
        cache,items=service.payload('cache',x,y)
        live,_=service.payload('live',x,y)
        self.assertEqual(items,3)
        self.assertEqual(cache-only,3*a.m.M+5)
        self.assertEqual(live-only,8*18*a.m.M)
        self.assertRaises(ValueError,service.payload,'missing',x,y)


if __name__=='__main__':
    unittest.main()
