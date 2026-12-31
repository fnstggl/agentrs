import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from lab.graph import Program
from . import host,records,port
from .compile import emit
from .grade import predict,calibrate,floor


class Pilot(unittest.TestCase):
    def test_words(self):
        full=(1<<30)-1
        self.assertEqual(port.encode([[0,1,1024,1<<20,full]]).tolist(),
                         [[0,0,0,1,0,0,0,1,0,0,0,1,1023,1023,1023]])
        for x in [[0]*7,[0]*9,[0]*7+[True],[0]*7+[-1],[0]*7+[1<<30]]:
            with self.assertRaises(ValueError):
                port.validate(x)

    def test_counterexample(self):
        p=list(range(30))
        a=sum(1<<i for i in [0,6])
        b=sum(1<<i for i in [12,18,24])
        x=[[a,b],[0,b],[0,a|b]]
        for mode,ans in [(0,[[1,0],[0,0],[0,1]]),(1,[[0,0],[0,0],[0,1]]),
                         (2,[[0,1],[0,0],[0,0]])]:
            spec=[mode,p[:1] if not mode else p]
            self.assertEqual(host.response(spec,0,x).tolist(),ans)
            self.assertEqual(predict(emit(spec)['raw'],x).tolist(),ans)
        self.assertGreater(floor(np.zeros(2,int),np.arange(2)),0)

    def test_deployed(self):
        x=host.goals(28)[:6]
        for name in records.RULES:
            spec,h=host.device(28,name)
            y=host.response(spec,h,x)
            raw=emit(spec)['raw']
            vm=Program.load(raw)
            self.assertEqual(raw,vm.dump())
            out=predict(raw,x)
            np.testing.assert_array_equal(y,out^h)
            self.assertEqual(calibrate(raw,x,y),h)
            self.assertEqual(float(((out^h^1)==y).mean()),0.)
            for a,b in zip(port.encode(x),out):
                self.assertEqual(vm.run(a.tolist())[2::3],b.tolist())
            self.assertEqual(calibrate(raw,[[0,0]],[[0,1]]),0)

    def test_tree(self):
        raw=emit([3,[30,0,[29,1,0]]])['raw']
        self.assertEqual(predict(raw,[[1,1<<29],[0,1<<29]]).tolist(),[[0,0],[0,1]])
        for spec in [[0,[30]],[1,[0]*30],[2,list(range(29))],[3,[60,0,1]]]:
            with self.assertRaises(ValueError):
                emit(spec)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as root,patch.object(records,'ROOT',Path(root)),\
             patch.object(records,'CACHE',Path(root)/'cache'):
            calls=[]
            def measure(g,k):
                calls.append((g,k))
                return dict(g=g,k=k,x=host.device(g,k))
            records.archive('test',measure,stop=4)
            self.assertEqual(len(calls),4)
            records.archive('test',measure)
            records.archive('test',measure)
            self.assertEqual(calls,records.units())
            records.archive('fresh',measure)
            self.assertEqual(records.path('test').read_bytes(),records.path('fresh').read_bytes())
