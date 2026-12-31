import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import buy,fit,grade,host,records,service


class Tape(unittest.TestCase):
    def test_held(self):
        t=dict(buy.acquire(1820,'Toggle','one'),g=1820,k='Toggle')
        buy.replay(t,'one')
        v=fit.release(t['x'][:16],t['y'][:16],'decode')
        a=fit.release(t['x'],t['y'],'decode')
        self.assertEqual(v['work']['known'],28)
        self.assertEqual(a['work']['known'],48)
        self.assertNotEqual(v['raw'],a['raw'])
        self.assertEqual(grade.calibrate(v['raw'],t['x'][:16],t['y'][:16]),t['y'][0][0])
        bad=t['y'].copy()
        bad[-1]=[1-i for i in bad[-1]]
        self.assertEqual(v,fit.release(t['x'][:16],bad[:16],'decode'))
        t['x'][-1][0]+=1
        with self.assertRaises(ValueError):
            buy.replay(t,'one')

    def test_trajectory(self):
        for k in ('Keep','Flip','Recode','Paint','Toggle'):
            t=dict(buy.acquire(3141,k,'one'),g=3141,k=k)
            a=service.unit(t)
            for m in ('fresh','direct','increment','cache'):
                for n in service.TIMES:
                    r=a['methods'][m][n]
                    spec=r['spec']
                    if spec[0]>=2:
                        self.assertEqual(r['work']['known'],min(48,2*n-4))
                    paid=[host.report(spec,t['y'][0][0],w) for w in t['x'][:n]]
                    miss=[(i,j) for i,(u,v) in enumerate(zip(paid,t['y'][:n],strict=True))
                          for j,(a,b) in enumerate(zip(u,v,strict=True)) if a!=b]
                    expected=[(2,24),(2,27),(2,28)] if n==4 and spec[0]>=2 else []
                    self.assertEqual(miss,expected)

    def test_native(self):
        t=buy.acquire(915982,'Paint','plain')
        x,y=t['x'][:16],t['y'][:16]
        for m in fit.SEARCH:
            a,z=fit.optimize(x,y,m)
            for row in z['terminal']:
                s=[row[0],row[1:49]]
                e=sum(sum(j!=v for j,v in zip(host.report(s,0,w),r,strict=True))
                      for w,r in zip(x,y,strict=True))
                self.assertEqual(min(e,456-e),row[49])
            with self.assertRaises(ValueError):
                fit.optimize(x,y[:-1],m)

    def test_resume(self):
        with TemporaryDirectory() as root:
            here=Path(root)
            seen=[]
            def unit(g,k):
                seen.append((g,k))
                return dict(buy.acquire(g,k,'one'),g=g,k=k)
            with patch.object(records,'ROOT',here),patch.object(records,'CACHE',here):
                records.archive('part',unit,stop=7,start=7182)
                records.archive('part',unit,start=7182)
                self.assertEqual(seen,records.units(7182))
                records.archive('full',unit,start=7182)
                self.assertEqual(records.path('part').read_bytes(),records.path('full').read_bytes())
