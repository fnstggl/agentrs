import tempfile,unittest
from unittest.mock import patch
from itertools import product
from pathlib import Path
import numpy as np
from lab.graph import Program
from . import host,port,grade,records
from .compile import emit


class Scheduler(unittest.TestCase):
    def test_histories(self):
        keys=[port.PAIRS.index(t) for t in ((0,1),(1,0),(1,2),(2,1),(2,0),(0,2))]
        x=np.array(list(product(keys,repeat=5)))
        for m in (2,3):
            spec=[m,list(range(30))]
            f=grade.predict(emit(spec)['raw'],x)
            np.testing.assert_array_equal(f,host.goal_bits(spec,0,x))
            self.assertFalse(np.any(f==host.goal_bits(spec,1,x)))
            for i in range(0,len(x),181):
                self.assertEqual(f[i].tolist(),Program.load(emit(spec)['raw']).run(x[i].tolist()))

    def test_random(self):
        for g in (38,52):
            x=host.goals(g)
            for k in records.RULES:
                spec,h=host.device(g,k)
                raw=emit(spec)['raw']
                expected=host.goal_bits(spec,h,x)
                f=grade.predict(raw,x)
                np.testing.assert_array_equal(f^h,expected)
                self.assertEqual(grade.calibrate(raw,x,expected),h)
                self.assertEqual(grade.floor(f,expected),0)

    def test_witness(self):
        def codes(*pairs):
            return [port.PAIRS.index(p) for p in pairs]
        cross=codes((0,1),(1,0),(0,1))
        cycle=codes((0,1),(1,2),(2,0))
        control=codes((0,3),(1,2),(2,0))
        for m in range(4):
            spec=[m,list(range(30)) if m>=2 else []]
            f=grade.predict(emit(spec)['raw'],[cross,cycle,control])
            if m>=2:
                self.assertEqual(f[0].tolist(),[0,1,m-2])
            self.assertEqual(f[1,2]!=f[2,2],m>=2)
        for x in ([[0]*24,[1]*24],):
            self.assertEqual(host.goal_bits([2,list(range(30))],0,x).sum(),0)

    def test_errors(self):
        for w in ([-1]*24,[True]*24,[30]*24,[0]*25):
            with self.assertRaises(ValueError):
                port.validate(w)
        for z in ([0,[1]],[2,[0]*30],[3,list(range(29))],[4,[]]):
            with self.assertRaises(ValueError):
                emit(z)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(records,'ROOT',Path(folder)),\
             patch.object(records,'CACHE',Path(folder)/'cache'):
            calls=[]
            def unit(g,k):
                calls.append((g,k))
                return dict(g=g,k=k,probe=port.OPEN)
            records.archive('part',unit,stop=12)
            records.archive('part',unit)
            records.archive('part',unit)
            self.assertEqual(calls,records.units())
            records.archive('full',unit)
            self.assertEqual(records.path('full').read_bytes(),records.path('part').read_bytes())
