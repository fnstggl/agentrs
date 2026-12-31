import tempfile,unittest
from itertools import product
from unittest.mock import patch
from pathlib import Path
import numpy as np
from lab.graph import Program
from . import host,port,grade,records
from .compile import emit


class Preview(unittest.TestCase):
    def test_all_extremes(self):
        words=np.asarray(list(product(range(4),repeat=5)))
        for w in ([4,5,6,7]*5,[8]*20,[4]*20):
            for m in (2,3):
                spec=[m,w]
                graph=emit(spec)
                f=grade.predict(graph['raw'],words)
                expected=host.expected(spec,0,words)
                np.testing.assert_array_equal(f,expected)
                self.assertFalse(np.array_equal(f,3-expected))
                self.assertEqual(f[56].tolist(),Program.load(graph['raw']).run(words[56].tolist()))

    def test_render(self):
        x=host.goals(457)
        for k in records.RULES:
            spec,h=host.device(457,k)
            raw=emit(spec)['raw']
            f=grade.predict(raw,x)
            np.testing.assert_array_equal(3-f if h else f,host.expected(spec,h,x))
            self.assertEqual(grade.floor(f,host.expected(spec,h,x)),0)
            y=[host.response(spec,h,word,16+i%3) for i,word in enumerate(x[:16])]
            self.assertEqual(grade.calibrate(raw,x[:16].tolist(),y),h)

    def test_twin(self):
        for sizes in product(range(4,9),repeat=5):
            for cap in port.SPACE:
                a,b=([m,list(sizes)*4] for m in (2,3))
                for x in port.OPEN:
                    self.assertEqual(host.response(a,1,x,cap),host.response(b,1,x,cap))
                x=port.DISTINGUISH
                self.assertNotEqual(host.response(a,1,x,cap),host.response(b,1,x,cap))

    def test_collision(self):
        for m in (0,1,2,3):
            spec=[m,[] if m<2 else [4]*20]
            a,b=grade.predict(emit(spec)['raw'],port.collision())[:,-1].tolist()
            self.assertEqual(a==b,m<2)

    def test_reject(self):
        for w in [[3]*15,[-1]*16,[20]*16,[True]*16]:
            with self.assertRaises(ValueError):
                port.validate(w)
        for s in [[2,[]],[3,[9]*20],[4,[6]*20],[1,[8]]]:
            with self.assertRaises(ValueError):
                emit(s)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(records,'ROOT',Path(folder)),\
             patch.object(records,'CACHE',Path(folder)/'cache'):
            calls=[]
            def unit(g,k):
                calls.append((g,k))
                return dict(g=g,k=k,probe=port.OPEN)
            records.archive('part',unit,stop=13)
            records.archive('part',unit)
            records.archive('part',unit)
            self.assertEqual(calls,records.units())
            records.archive('full',unit)
            self.assertEqual(records.path('full').read_bytes(),records.path('part').read_bytes())
