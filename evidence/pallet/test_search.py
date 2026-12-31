"""Direct height, conditional cost, filtering and prefix checks."""
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from . import port,host,records,grade,search,buy
from .compile import emit


def data(k,b,n):
    d=host.device(881,k)
    x=buy.schedule(0,b)[0][:n]
    return x,[host.answer(d,w)for w in x]


def measured(rows,x,y):
    loss=0
    for w,heights in zip(x,y,strict=True):
        surface=[(0,0)]*7
        for p,h in zip(w,heights,strict=True):
            r=rows[p//10]
            j=p%10//2
            sites=[j+t for t in ((2,1,0) if p%2 else (0,1,2))]
            seat=max(surface[c][0]-r[i]+int(r[-2]!=surface[c][1] and
                        surface[c][1]>0 and r[-2]>0) for i,c in enumerate(sites))
            high=max(r[3:6])
            error=abs(high+seat-h)
            loss+=error+int(error!=0)
            for i,c in enumerate(sites):
                surface[c]=(h-high+r[i+3],r[-1])
    return loss


class Frontier(unittest.TestCase):
    def test_proposals(self):
        for k in records.RULES[2:]:
            x,y=data(k,'plain',16)
            a,b,_,w=search.start(x,y)
            for m in (1,2,3):
                rows,log=search.fit(a,b,m,4,5)
                if m==records.RULES.index(k)-1:
                    self.assertEqual(len(rows),4)
                if not len(rows):
                    continue
                pred=search.simulate(rows,a)
                for i,r in enumerate(rows.tolist()):
                    self.assertEqual(log['loss'][i],measured(r,x,b.tolist()))
                    z=grade.counts(emit([m,r[1:]])['raw'],x)
                    self.assertEqual(z.tolist(),pred[i].tolist())

    def test_reference_survives(self):
        for k in records.RULES[2:]:
            for name in ('cover','gauge','plain'):
                for n in (16,32):
                    a,b,_,w=search.start(*data(k,name,n))
                    m=records.RULES.index(k)-1
                    rows,log=search.fit(a,b,m,2,3)
                    self.assertEqual(len(rows),2)
                    self.assertEqual(log['pruned']+sum(log['counts']),log['tried'])
                    self.assertTrue(min(log['counts'])>0)

    def test_integrity(self):
        x,y=data('Keyed','gauge',32)
        s,w=search.solve(x[:16],y[:16])
        y[-1]=[4]*6
        self.assertEqual((s,w),search.solve(x[:16],y[:16]))
        with self.assertRaises(ValueError):
            search.solve(x[:10],y[:9])
        with self.assertRaises(ValueError):
            search.simulate(np.zeros((1,11,8),int),x)

    def test_resume(self):
        calls=[]
        def task(g,k):
            calls.append((g,k))
            return dict(g=g,k=k)
        with tempfile.TemporaryDirectory() as tmp, patch.object(records,'ROOT',Path(tmp)), \
             patch.object(records,'CACHE',Path(tmp)/'units'):
            records.archive('partial',task,stop=2)
            self.assertEqual(len(calls),2)
            records.archive('partial',task)
            records.archive('partial',task)
            self.assertEqual(calls,records.units())
            records.archive('full',task)
            self.assertEqual(records.path('partial').read_bytes(),records.path('full').read_bytes())
