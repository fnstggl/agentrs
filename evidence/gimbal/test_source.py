import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
from lab.graph import Program
from . import buy,host,grade,exposure,records,port
from .compile import emit


class Source(unittest.TestCase):
    def test_law(self):
        from .compile import READ,MUL
        for i,a in enumerate(host.COLUMNS):
            self.assertEqual(host.COLUMNS[int(MUL[i,0])],a)
            self.assertEqual([z for z,_,_ in host.evolve([1,[i]*12,[],[]],[9]+list(range(1,9)))],
                             READ[i].tolist())
            for j,b in enumerate(host.COLUMNS):
                self.assertEqual(host.COLUMNS[int(MUL[i,j])],host.apply(a,b))

    def test_forgeries(self):
        for q in (117,-1,True,.0):
            self.assertRaises(ValueError,port.order,2,[q]*8)
        for q in (False,0,np.inf,np.nan):
            self.assertRaises(ValueError,port.check,port.OPEN,[[q]*8]*2)
        self.assertRaises(ValueError,port.order,32,[0]*8)
        self.assertRaises(ValueError,port.order,1,port.OPEN[0])

    def test_invalid(self):
        for s in ([1,[],[],[]],[True,[],[],[]],[2,[24]*12,[0]*12,[]],
                  [3,[0]*12,[1]*12,[2]*12],[0,[],[],[0]]):
            self.assertRaises(ValueError,emit,s)

    def test_synchrony(self):
        x=np.random.default_rng(89).integers(117,size=(50,16)).tolist()
        for k in records.RULES:
            s=host.device(303,k)[0]
            v=emit(s)
            z=grade.counts(v['raw'],x)
            self.assertTrue(np.array_equal(z,[[u for u,_,_ in host.evolve(s,w)] for w in x]))
            self.assertTrue(np.array_equal(z[1],grade.counts(v['raw'],x[1:2])[0]))
            self.assertEqual(Program.load(v['raw']).run(x[0]),z[0].tolist())
            self.assertEqual(v['cells'],2 if k=='Clutch' else 1)

    def test_alias(self):
        a=host.device(5,'Clutch')[0]
        b=[3,a[1],[1-i for i in a[2]],[1-i for i in a[3]]]
        self.assertEqual(exposure.distinguish(a,b)['length'],3)
        z=[3,[0]*12,[1]*12,[1]*12]
        self.assertIsNone(exposure.distinguish(z,[2,[0]*12,[0]*12,[]]))

    def test_pair(self):
        for k in ('Frame','Clutch'):
            r=exposure.trial(317,k)
            self.assertLess(r['graphs']['old']['ceiling'],.9)
            self.assertEqual(r['sentinel'],0)
            self.assertIsNotNone(r['collision'])
            self.assertIsNotNone(r['probe'])

    def test_head(self):
        z=np.arange(12)
        self.assertEqual(grade.ols(z,z*(-2.)+5),[-2.,5.])
        self.assertEqual(grade.ols(z*0,z),[0.,5.5])
        self.assertEqual(grade.quality(np.array([0,1,-8,10])).tolist(),[1.,.5,0.,0.])

    def test_resume(self):
        with TemporaryDirectory() as t:
            with patch.object(records,'ROOT',Path(t)),patch.object(records,'CACHE',Path(t)):
                visits=[]
                def u(g,k):
                    visits.append((g,k))
                    return dict(g=g,k=k)
                records.archive('a',u,stop=3)
                self.assertFalse(records.path('a').exists())
                records.archive('a',u)
                self.assertEqual(visits,records.units())
                records.archive('b',u)
                self.assertEqual(records.path('a').read_bytes(),records.path('b').read_bytes())

    def test_opening(self):
        for b in ('plain','cover','step'):
            x,_=buy.schedule(2,b)
            d=host.device(555,'Clutch')
            r=buy.collect(2,b,host.meter(d,host.noise(555)))
            self.assertEqual(r['x'],x)
            self.assertEqual(len(r['seals']),32)
            self.assertRaises(ValueError,buy.collect,2,b,lambda w,j:[1]*8)

    def test_late(self):
        d=host.device(731,'Frame')
        r=buy.collect(3,'plain',host.meter(d,host.noise(731)))
        raw=emit(d[0])['raw']
        def fit(n):
            return grade.refit(raw,r['x'][:n],r['y'][:n])
        a,b=fit(16),fit(32)
        r['y'][-1][-1]+=40
        self.assertEqual(a,fit(16))
        self.assertNotEqual(b,fit(32))
