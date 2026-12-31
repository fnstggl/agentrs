import unittest
import numpy as np
from . import search,host,buy,port,active
from .records import RULES,FIRST,canonical


class TestSearch(unittest.TestCase):
    def test_native(self):
        x=np.random.default_rng(612).integers(96,size=(80,16)).tolist()
        devices=[host.device(g,k)[0]for g in range(500,503)for k in RULES]
        m=np.asarray([search.pack(v)for v in devices])
        self.assertEqual([search.unpack(v)for v in m],devices)
        self.assertEqual(search.simulate(m,x).tolist(),
                         [[host.answer((s,1),u)for u in x]for s in devices])

    def test_sampler(self):
        x,_=buy.schedule(999,'star')
        y=[host.answer(host.device(646,'Issue'),u)for u in x]
        for k in range(3):
            a,t,w=search.grouped(x,y,6,100,k,515)
            self.assertEqual(w[0],1200)
            self.assertTrue(all(np.array_equal(q,search.pack(search.unpack(q)))for q in a))
            self.assertEqual(t.tolist(),(search.simulate(a,x)!=np.abs(y)).sum(1).tolist())
            self.assertEqual(search.neighbors(a[0]).shape,(217,26))

    def test_repeated(self):
        x,_=buy.schedule(802,'pairs')
        y=[host.answer(host.device(614,'Extend'),u)for u in x]
        a,t,w=search.pool(x,y,12,300,force=True)
        i,p=search.posterior(a,t)
        b=np.r_[a,np.repeat(a[-1:],96,axis=0)]
        j,q=search.posterior(b,np.r_[t,np.repeat(t[-1:],96)])
        self.assertTrue(np.array_equal(p,q))
        self.assertTrue(np.array_equal(a[i],b[j]))
        self.assertEqual(w['ticks']-24*256,256*(len(a)+w['rates'][0]+24))

    def test_replay(self):
        s=host.device(532,'Extend')
        t=buy.collect(10,'active',host.meter(s,[0]*32))
        r=buy.collect(10,'active',lambda w,j:t['y'][j]if j!=15 else 0)
        self.assertEqual(canonical(t['events'][:16]),canonical(r['events'][:16]))
        self.assertNotEqual(t['events'][16]['before'],r['events'][16]['before'])
        for j in range(0,32,4):
            self.assertTrue(all(0<=v<96 for v in t['x'][j]))

    def test_reject(self):
        with self.assertRaises(ValueError):
            search.grouped(port.OPEN,[8,4],12,100,5,42)
        with self.assertRaises(ValueError):
            search.simulate([[2]*25],[[2]*8])
        with self.assertRaises(ValueError):
            search.simulate([[4]*26],[[2]*8])
        with self.assertRaises(ValueError):
            search.simulate([[0]*26],[[99]*8])
