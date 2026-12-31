import unittest
import numpy as np
from . import search,buy,host,port,fit
from .records import RULES


class Search(unittest.TestCase):
    def test_code(self):
        x=buy.schedule(676,'plain')[0]
        s=[host.device(g,k)[0]for k in RULES for g in range(310,318)]
        a=np.stack([search.pack(v)for v in s])
        z=search.simulate(a,x)
        for u,v,h in zip(s,a,z,strict=True):
            self.assertEqual(u,search.unpack(v))
            self.assertEqual(h.tolist(),[host.answer((u,0),w)for w in x])

    def test_schedules(self):
        for m in ('plain','cover','pairs'):
            x,_=buy.schedule(48,m)
            self.assertEqual(x[:2],port.OPEN)
            self.assertEqual(len(x),32)
            if m=='pairs':
                a,b=x[2][0]//8,x[2][1]//8
                c=[i for i in range(28)if i not in (a,b)]
                words=[]
                for p in ([a,b]+c,[a]+c[:6]+[b]+c[6:]):
                    g=sorted(sorted(p[i:i+7])for i in range(0,28,7))
                    for law in (2,3):
                        words.append(host.answer(([law,0,g],0),x[2]))
                self.assertEqual(words[0],words[1])
                self.assertEqual(len(set(map(tuple,words))),3)

    def test_pool(self):
        x=buy.schedule(331,'pairs')[0][:16]
        d=host.device(734,'Neighbor')
        y=[host.answer(d,w)for w in x]
        for k in range(3):
            a,t,w=search.pool(x,y,3,72,k,678,True)
            self.assertEqual(w['rates'][0],3*72*2)
            for v,e in zip(a,t,strict=True):
                b=search.unpack(v)
                self.assertEqual(e,min(int(np.count_nonzero(np.array(
                    [host.answer((b,f),u)for u in x])!=y))for f in (0,1)))
            ix,u,p=search.posterior(a,t,x,y)
            add=[4]*96
            ib,v,q=search.posterior(np.vstack((a,a[add])),np.r_[t,t[add]],x,y)
            self.assertTrue(np.array_equal(ix,ib)and np.array_equal(u,v)and np.array_equal(p,q))
