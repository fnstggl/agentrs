import tempfile,unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from lab.graph import Program
from . import records,host,port,grade
from .compile import emit


class Styles(unittest.TestCase):
    def test_private_value(self):
        # Condition zero selects c=2. At pop Capture must restore one, Reference zero.
        p=[[0,1,2,0,0] for _ in range(24)]
        x=[[[0,4],[25,0],[48,0],[49,4]]]
        for mode,answers in [(1,[1,0,1,1]),(2,[1,0,0,1])]:
            spec=[mode,p]
            expected=np.array([answers])
            for out in (host.response(spec,0,x),grade.predict(emit(spec)['raw'],x)):
                np.testing.assert_array_equal(out,expected)

    def test_invalid(self):
        for word in [[48,0],[50,0],[49,-1],[49,256],[False,3],[24,15]]:
            with self.assertRaises(ValueError):
                port.validate([word]*8)
        with self.assertRaises(ValueError):
            port.validate([[49,0]]*9)
        for rule in [[0,1,1,0,0],[0,1,2,0,2],[1,2,8,1,0]]:
            with self.assertRaises(ValueError):
                emit([1,[rule]*24])

    def test_restore(self):
        g=54
        x=host.goals(g)[:6]
        for k in records.RULES:
            spec,h=host.device(g,k)
            z=emit(spec)
            vm=Program.load(z['raw'])
            y=host.response(spec,h,x)
            actual=grade.predict(z['raw'],x)
            np.testing.assert_array_equal(y,actual^h)
            self.assertFalse(np.any((actual^h^1)==y))
            self.assertEqual(grade.calibrate(z['raw'],x,y),h)
            for row,word in zip(port.encode(x),actual):
                self.assertEqual(vm.run(row.tolist())[1::2],word.tolist())
        for k in records.RULES[-2:]:
            spec,h=host.device(g,k)
            y=host.response(spec,h,port.OPEN)
            if k=='Capture':
                first=y
            else:
                np.testing.assert_array_equal(y,first)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(records,'ROOT',Path(folder)),\
             patch.object(records,'CACHE',Path(folder)/'cache'):
            calls=[]
            def unit(g,k):
                calls.append((g,k))
                return dict(g=g,k=k,probe=port.OPEN)
            records.archive('part',unit,stop=17)
            self.assertEqual(len(calls),17)
            records.archive('part',unit)
            records.archive('part',unit)
            self.assertEqual(calls,records.units())
            records.archive('full',unit)
            self.assertEqual(records.path('full').read_bytes(),records.path('part').read_bytes())
