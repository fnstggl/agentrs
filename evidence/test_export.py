import unittest
from copy import deepcopy
from itertools import product
import numpy as np
from grow_agent import infer,export
from word_agent import deploy_from_arrays
from word_exact import _compare
from lift_audit import equal
from lab.export import bridge,materialize
from lab.graph import Program


class Bridge(unittest.TestCase):
    def test_new_readout(self):
        t=[[1,2,0,0],[1,1,0,2],[0,1,2,2]]
        old=[2,0,1]
        real=[3,1,2]
        bank=(np.array([t]),np.array([[0,1,2]]),np.array([3]),np.array([1.]))
        traces=lambda y:[(w,deploy_from_arrays(t,y)(w)) for w in [(0,),(1,)]]
        past=traces(old)
        source=export(bank,infer(bank,past),past)
        fresh=traces(real)
        program,receipt=bridge(source,fresh)
        self.assertFalse(receipt['partition_retained'])
        source['labels']=[0]*3
        self.assertEqual(program.dump(),bridge(source,fresh)[0].dump())
        source['graph'][0][0]=0
        clean=Program.load(program.dump())
        for w in product(range(4),repeat=3):
            self.assertEqual(clean.run(list(w)+[0]),list(deploy_from_arrays(t,real)(w)))
        dst=materialize(clean,3)
        self.assertEqual(dst,dict(graph=t,labels=real))
        swap=[0,2,1]
        renamed=dict(graph=[[swap[j] for j in t[i]] for i in swap],labels=[real[i] for i in swap])
        broken=deepcopy(renamed)
        broken['graph'][0][0]=0
        for other,ok in [(renamed,True),(broken,False)]:
            self.assertEqual(_compare(dst,other)['exact'],ok)
            self.assertEqual(equal(dst,other),ok)
        with self.assertRaises(ValueError):
            bridge(dst,fresh+[((0,),(3,2))])
        with self.assertRaises(ValueError):
            bridge(dict(dst,posterior=[]),fresh)
