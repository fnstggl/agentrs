import unittest
import numpy as np
from . import search,port,host,fit,grade,buy


def case():
    x=buy.schedule(330,'cover')[0]
    d=host.device(47162,'Deep')
    return x,[host.answer(d,w)for w in x]


class TestSearch(unittest.TestCase):
    def test_native(self):
        for i in range(3):
            x,y=case()
            for n in (2,16,32):
                z,c,w=search.pool(x[:n],y[:n],3,64,i,44,True)
                self.assertEqual(len(z),7)
                self.assertEqual(w['rates'][0],384)
                for s,u in zip(z,c,strict=True):
                    self.assertEqual(u,min(int((np.asarray(
                        [host.answer((s,sign),v)for v in x[:n]])!=y[:n]).sum())for sign in (0,1)))

    def test_order_and_fitted(self):
        x,y=case()
        for m in ('random','library'):
            a,w=search.simple(x,y,m)
            b,v=search.simple(x[:2]+x[:1:-1],y[:2]+y[:1:-1],m)
            self.assertEqual(a,b)
            self.assertEqual(w,v)
        for n in (16,32):
            s,w=search.solve(x[:n],y[:n],6,256)
            z=fit.package(s,w,dict(cpu=0,kib=0,wall=0),'')
            self.assertEqual(grade.bits(z['raw'],x).tolist(),[host.answer((s,0),v)for v in x])

    def test_distinct(self):
        x,y=case()
        s,t,w=search.pool(x[:16],y[:16],3,10)
        a=search.posterior(x[:16],y[:16],s,t)
        b=search.posterior(x[:16],y[:16],s+[s[1]]*96,np.r_[t,[t[1]]*96])
        self.assertEqual(a[0],b[0])
        self.assertTrue(np.array_equal(a[2],b[2]))

    def test_schedules(self):
        for m,bins in [('cover',[13,1,1,1,1,1,1,13]),('entropy',[12,2,1,1,1,1,2,12]),
                       ('spread',[4]*8)]:
            u=port.windows(buy.schedule(330,m)[0][2:])
            self.assertTrue(all(np.bincount(v).tolist()==bins for v in u))
        x=np.asarray(buy.schedule(330,'paired')[0][2:])
        self.assertTrue(((x[::2]!=x[1::2]).sum(1)==5).all())
        self.assertTrue((x[::2,-4:]==x[1::2,-4:]).all())
