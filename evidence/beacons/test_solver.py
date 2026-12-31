import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import belief as b,fit,buy,records,grade,service,host


class Recovery(unittest.TestCase):
    def test_absolute_likelihood(self):
        t=buy.acquire(987123,'Recent','sweep')
        x,y=t['x'][:4],t['y'][:4]
        m=b.statistics(x,y)
        table=b.subset(174)[:6]
        w,z=b.posterior(table,m)
        for u in range(6):
            for k in range(2):
                q=grade.predict(fit.emit(b.rows(table[u],k+1))['raw'],x,y)
                for j,h in enumerate((1,-1)):
                    d=np.prod(1+.5*h*q*y)/12
                    old=np.prod(1+.5*(2*(np.asarray(x)%2)-1)*y)
                    self.assertAlmostEqual(np.log(z[k,u,j]/w[0,0]),np.log(d/old),10)

    def test_resume(self):
        with TemporaryDirectory() as folder:
            seen=[]
            def sample(g,k):
                seen.append((g,k))
                return dict(buy.acquire(g,k,'sweep'),g=g,k=k)
            with patch.object(records,'ROOT',Path(folder)),patch.object(records,'CACHE',Path(folder)):
                records.archive('cut',sample,13,start=996219)
                records.archive('cut',sample,start=996219)
                self.assertEqual(seen,records.units(996219))
                records.archive('all',sample,start=996219)
                self.assertEqual(records.path('cut').read_bytes(),records.path('all').read_bytes())

    def test_misses(self):
        z=np.array([[1,-1,1,-1]])
        q=grade.score(-z,1,z)
        self.assertEqual(q['sse'],16)
        self.assertEqual(q['floor'],0)
        q=grade.score(np.zeros_like(z),1,z)
        self.assertEqual(q['floor'],4)
        self.assertEqual(q['relaxed'],4)
        self.assertEqual(len(np.unique(b.rings(),axis=0)),181440)
