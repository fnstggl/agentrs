import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
from lab.graph import Program
from . import buy,host,grade,exposure,records,port
from .compile import emit


class Source(unittest.TestCase):
    def test_forgeries(self):
        for q in (8192,-1,True,.0):
            self.assertRaises(ValueError,port.order,2,[q]*6)
        for q in (False,0,np.inf,np.nan):
            self.assertRaises(ValueError,port.check,port.OPEN,[[q]*6]*2)
        self.assertRaises(ValueError,port.order,32,[0]*6)
        self.assertRaises(ValueError,port.order,1,port.OPEN[0])

    def test_invalid(self):
        for s in ([0,[],[0]],[True,[],[]],[1,[[0,0,2,3,4]],[]],
                  [2,[list(range(10))]*8,[]],[3,[[0,1,2,3,4,2,2,2,2,2]]*8,[1]*5]):
            self.assertRaises(ValueError,emit,s)

    def test_synchrony(self):
        x=np.random.default_rng(89).integers(8192,size=(50,16)).tolist()
        for k in records.RULES:
            s=host.device(303,k)[0]
            v=emit(s)
            z=grade.counts(v['raw'],x)
            self.assertTrue(np.array_equal(z,[[u for u,_ in host.evolve(s,w)] for w in x]))
            self.assertTrue(np.array_equal(z[1],grade.counts(v['raw'],x[1:2])[0]))
            self.assertEqual(Program.load(v['raw']).run(port.encode(x[:1])[0].tolist())[1::2],
                             z[0].tolist())
            self.assertEqual(v['cells'],10 if k=='Trail' else 5)

    def test_masks(self):
        s=host.device(321,'Trail')[0]
        x=[1023,5612,6097,7871]
        z=grade.counts(emit(s)['raw'],[x,[(v//32)*32 for v in x[:-1]]+x[-1:]])
        self.assertEqual(z[0,-1],z[1,-1])
        self.assertEqual(z[1,:-1].sum(),0)

    def test_pair(self):
        for k in ('Fade','Trail'):
            r=exposure.trial(317,k)
            self.assertLess(r['graphs']['old']['ceiling'],.9)
            self.assertEqual(r['sentinel'],0)
            if k=='Trail':
                self.assertLess(r['graphs']['short']['ceiling'],1)

    def test_head(self):
        z=np.arange(12)
        self.assertEqual(grade.ols(z,z*(-2.)+5),[-2.,5.])
        self.assertEqual(grade.ols(z*0,z),[0.,5.5])
        self.assertEqual(grade.quality(np.array([0,1,-8,10])).tolist(),[1.,.875,0.,0.])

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
        for b in ('plain','cover','single'):
            x,_=buy.schedule(2,b)
            d=host.device(555,'Trail')
            r=buy.collect(2,b,host.meter(d,host.noise(555)))
            self.assertEqual(r['x'],x)
            self.assertEqual(len(r['seals']),32)
            self.assertRaises(ValueError,buy.collect,2,b,lambda w,j:[1]*6)

    def test_late(self):
        d=host.device(731,'Fade')
        r=buy.collect(3,'plain',host.meter(d,host.noise(731)))
        raw=emit(d[0])['raw']
        def fit(n):
            return grade.refit(raw,r['x'][:n],r['y'][:n])
        a,b=fit(16),fit(32)
        r['y'][-1][-1]+=40
        self.assertEqual(a,fit(16))
        self.assertNotEqual(b,fit(32))
