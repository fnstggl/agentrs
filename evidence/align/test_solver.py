import unittest
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import buy,fit,grade,records,host


class Test(unittest.TestCase):
    def test_search(self):
        for k in ('Skip','Edit'):
            t=buy.acquire(929127,k,'plain')
            x,y=t['x'][:16],t['y'][:16]
            for m in fit.SEARCH:
                s,w=fit.infer(x,y,m)
                for r in w['terminal']:
                    f=host.gold([[r[0]]*8,r[1:9]],1,x)
                    self.assertEqual(fit.stats(f,y),r[9:12])
                v=w['terminal'][w['chosen']]
                self.assertEqual(s,[[v[0]]*8,v[1:9]])

    def test_sentinel(self):
        f=np.array([[0,0,1,1],[2,2,3,3]])
        a=np.array([[3,1,2,2],[0,0,2,2]])
        self.assertEqual(grade.score(f,1,a)['hits'],0)
        self.assertEqual(grade.score(a,1,a)['hits'],8)
        self.assertEqual(grade.floor(f,a),1)

    def test_replay(self):
        for m in ('plain','count','pairs'):
            b=buy.acquire(994100,'Skip',m)
            t=dict(b,g=994100,k='Skip')
            buy.replay(t,m)
            t['y'][14][5]+=1
            with self.assertRaises(ValueError):
                buy.replay(t,m)

    def test_stopped(self):
        with TemporaryDirectory() as folder:
            q=[]
            def generate(g,k):
                q.append((g,k))
                return dict(buy.acquire(g,k,'pairs'),g=g,k=k)
            with patch.object(records,'ROOT',Path(folder)),patch.object(records,'CACHE',Path(folder)):
                records.archive('early',generate,13,start=990100)
                records.archive('early',generate,start=990100)
                self.assertEqual(q,records.units(990100))
                records.archive('normal',generate,start=990100)
                self.assertEqual(records.path('early').read_bytes(),records.path('normal').read_bytes())
