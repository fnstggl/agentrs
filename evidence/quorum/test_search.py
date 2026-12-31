"""Dictionary, packed dynamics, callback and restart checks on synthetic masks."""
import unittest
from itertools import combinations
import numpy as np
from . import search,host,port,buy
from .records import CACHE,FIRST,RULES,units,digest,canonical


class TestSearch(unittest.TestCase):
    def test_boundary(self):
        with self.assertRaises(ValueError):
            search.solve([0,4095],[2,4095])
        with self.assertRaises(ValueError):
            search.solve([0,4095],[False,4095])
        for lengths in (1,2,16,32,33,128):
            x=list(range(lengths))
            z=search.unpack(search.packed(x)[None],lengths)
            self.assertEqual((z@(1<<np.arange(12))).tolist(),[x])

    def test_exhaustive(self):
        words=list(range(4096))
        for m,k in enumerate(RULES[2:],1):
            d=host.device(77,k)
            for j in (1,2,3,5):
                val=search.simulate(m,np.array([d[0]]),search.packed(words),j)
                z=search.unpack(val,len(words))[0]@(1<<np.arange(12))
                self.assertEqual((z^4095*d[2]).tolist(),[host.answer(d,i,j) for i in words])

    def test_chain_and_recovery(self):
        d=host.device(863,'Once')
        x=[0,4095]+buy.PALEY[:10]
        y=[host.answer(d,w)for w in x]
        s,work=search.solve(x,y,5,12)
        self.assertEqual(s,[1,list(map(sorted,d[0]))])
        self.assertEqual((s,work),search.solve(x,y,5,12))
        self.assertEqual(work['work'][0]['losses'],[0]*5)
        self.assertEqual(len({tuple(sum((x>>i)&1 for i in js)>=2 for x in buy.PALEY[:10])
                              for js in combinations(range(12),3)}),220)

    def test_prefix(self):
        a,b=host.device(808,'Lag'),host.device(812,'Relay')
        z=buy.collect(9,'active',lambda w,j:host.answer(a,w))
        p=buy.collect(91,'active',lambda w,j:host.answer(a if j<24 else b,w))
        for key in ('seals','events','x'):
            self.assertEqual(z[key][:25],p[key][:25])
        self.assertNotEqual(z['y'][24:],p['y'][24:])
        self.assertNotEqual(z['events'][25:],p['events'][25:])

    def test_tape(self):
        for buyer in ('plain','balanced','sparse','code'):
            z=buy.collect(0,buyer,lambda w,j:w)
            self.assertEqual(len(z['events']),32)
            self.assertEqual(len(set(min(w,4095-w)for w in z['x'])),31)
            self.assertEqual(z['moves'],6*32)
            self.assertEqual(z['input_bits'],12*32)

    def test_resume(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from . import records
        calls=[]
        def task(g,k):
            calls.append((g,k))
            return dict(g=g,k=k,index=g-FIRST)
        with tempfile.TemporaryDirectory() as tmp,patch.object(records,'ROOT',Path(tmp)), \
             patch.object(records,'CACHE',Path(tmp)/'cache'):
            records.archive('s',task,stop=4)
            self.assertEqual(len(calls),4)
            records.archive('s',task)
            records.archive('s',task)
            self.assertEqual(calls,units())
            records.archive('t',task)
            self.assertEqual(records.path('s').read_bytes(),records.path('t').read_bytes())
