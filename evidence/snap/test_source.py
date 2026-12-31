import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
from lab.graph import Program
from . import buy,host,grade,exposure,records,port
from .compile import emit


class Source(unittest.TestCase):
    def test_invalid(self):
        for s in ([16,0,[]],[True,0,[]],[1,1,[]],[0,0,[]],[0,17,[[0,0]]],
                  [0,0,[[0,1]]],[0,1,[[0,0],[0,0]]],[0,0,[[0,0],[1,3]]]):
            self.assertRaises(ValueError,emit,s)
        for q in (-1,256,True,0.):
            self.assertRaises(ValueError,port.order,2,[q]*4)
        self.assertRaises(ValueError,port.order,0,[1]*4)
        for a in (False,-1,2,0.):
            self.assertRaises(ValueError,port.check,port.OPEN,[[a]*4]*2)

    def test_synchrony(self):
        x=np.random.default_rng(89).integers(256,size=(60,12)).tolist()
        for k in records.RULES:
            s=host.device(288,k)[0]
            v=emit(s)
            z=grade.bits(v['raw'],x)
            self.assertTrue(np.array_equal(z,[[u for u,_ in host.evolve(s,w)]for w in x]))
            self.assertEqual(z[2].tolist(),Program.load(v['raw']).run(x[2]))
            self.assertEqual(v['cells'],int(k=='Capture'))

    def test_tie(self):
        v=[0,16,[[0,0],[4,1]]]
        x=[[0,4,5,0],[5,2,0,1]]
        a=grade.bits(emit(v)['raw'],x)
        self.assertEqual(a.tolist(),[[0,0,1,0],[1,1,0,0]])
        self.assertEqual(exposure.prepare(v),{0:0,1:5})

    def test_bounds(self):
        for k in ('Nearest','Capture'):
            t=exposure.trial(922,k)
            self.assertLess(t['graphs']['old']['upper'],1.)
            self.assertEqual(t['graphs']['truth']['upper'],1.)
            self.assertEqual(t['sentinel'],0)
            self.assertIsNotNone(t['collision'])
            self.assertEqual(t['point_ceiling']==1.,k=='Nearest')

    def test_head(self):
        z=np.array([0,0,1,1])
        self.assertEqual(grade.polarity(z,z),0)
        self.assertEqual(grade.polarity(z,1-z),1)
        self.assertEqual(grade.polarity(z,z*0),0)

    def test_orders(self):
        d=host.device(177,'Capture')
        for name in ('cover','plain','local'):
            x,_=buy.schedule(0,name)
            y=buy.collect(0,name,host.meter(d,host.noise(177)))
            self.assertEqual(y['x'],x)
            self.assertEqual(len(y['seals']),32)
            self.assertRaises(ValueError,buy.collect,0,name,lambda w,i:[0.]*4)
        self.assertEqual(len(set(sum(buy.schedule(0,'cover')[0][16:],[]))),64)

    def test_late(self):
        d=host.device(177,'Capture')
        t=buy.collect(0,'plain',host.meter(d,host.noise(177)))
        v=emit(d[0])
        a=grade.refit(v['raw'],t['x'][:16],t['y'][:16])
        t['y'][-1][2]^=1
        self.assertEqual(a,grade.refit(v['raw'],t['x'][:16],t['y'][:16]))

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
