import unittest
import numpy as np
from . import host,port
from .compile import emit
from .buy import collect,classify
from .fit import search,infer
from .grade import predict


class Empirical(unittest.TestCase):
    def test_identify(self):
        words=port.OPEN+[classify()]
        seen=set()
        for j in range(30):
            spec=[0,[j]]
            for h in [0,1]:
                y=host.response(spec,h,words)
                self.assertEqual(infer(words,y,'single')[0],spec)
                seen.add(y.tobytes())
        for g in range(10):
            for k in ('Through','Staged'):
                spec,_=host.device(g,k)
                y=host.response(spec,0,words)
                self.assertEqual(y[2,0],int(k=='Through'))
                if k=='Through':
                    self.assertEqual(y[2,:6].sum(),6)
                self.assertNotIn(y.tobytes(),seen)
        self.assertEqual(len(seen),60)

    def test_native(self):
        for k in ('Through','Staged'):
            for schedule in ('uniform','density'):
                dev,h=host.device(728,k)
                t=collect(dev,h,schedule,170)
                for n in (3,8,17,32):
                    x,y=t['x'][:n],t['y'][:n]
                    for method in (0,1,2):
                        z,w=search(x,y,method,200)
                        self.assertEqual(w['trials'],200)
                        self.assertEqual(w['error'],int((predict(emit(z)['raw'],x)^y^h).sum()))

    def test_cost_and_reset(self):
        t=collect(*host.device(77,'Staged'),'density',33)
        self.assertEqual([t[k] for k in ['moves','replies','bits']],[832,256,7680])
        self.assertFalse(np.any(port.columns(t['x'])[::8,30:]))
        self.assertEqual(t,collect(*host.device(77,'Staged'),'density',33))
