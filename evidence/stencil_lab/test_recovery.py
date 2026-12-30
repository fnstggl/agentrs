"""Tamper and semantics checks on recovered packets, no new search or draws."""
import json,unittest,base64,lzma
from pathlib import Path
from copy import deepcopy
import numpy as np
from .audit import verify,totals,bits
from .localize import covers
from .join import candidates
from .fit import Fit,compile_groups
from .circuit import bundles
from lab.graph import Program

class Recovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s=Path(__file__).with_name('part1.xz.b64').read_bytes()
        cls.row=json.loads(lzma.decompress(base64.b64decode(s)).splitlines()[2])

    def test_original(self):
        self.assertEqual(verify(self.row)[1],27)

    def test_reject_mutations(self):
        for key in ('truth','responses','graph','mask','loss','label','cost','cut','sham'):
            r=deepcopy(self.row)
            g=r['scores']['32']
            if key in ['truth','responses']:r[key]^=1
            if key=='graph':g['graphs']['lock'][0][0]=168-g['graphs']['lock'][0][0]
            if key=='mask':g['cold']['updated']['mask']^=1
            if key=='loss':g['correct']['lock'][0]+=1
            if key=='label':g['cold']['lock']['counts'][0][0]+=1
            if key=='cost':r['search']['lock']['bill']['attempts'][0][1]+=1
            if key=='cut':g['graphs']['cut']=g['graphs']['lock']
            if key=='sham':g['cold']['sham']['sha']='x'
            with self.subTest(key=key),self.assertRaises(ValueError):verify(r)

    def test_missing_cases(self):
        with self.assertRaises(ValueError):totals([self.row]*64)

    def test_compiler(self):
        X=np.random.default_rng(393).integers(2,size=(32,169),dtype=np.uint8)
        for g in [[],[list(range(5)),list(range(163,168))],
                  [[1,55,63,98,168],[2,4,8,44,67],[12,15,38,58,99]]]:
            y=bits(X,g)
            graph=Program.load(compile_groups(g))
            self.assertEqual([graph.run(row)[-1] for row in bundles(X)],y.tolist())
            h=Fit(X,y)
            self.assertEqual(h.output(tuple(map(tuple,g))),h.y)

    def test_candidate_frontier(self):
        A=candidates()
        self.assertEqual(len(A),1536555)
        self.assertTrue((A[:,1:]>A[:,:-1]).all())
        self.assertLessEqual(int(np.prod(A.astype(int)+1,axis=1).max()),400000)
        x=np.random.default_rng(5).integers(2,size=(512,169))
        truth=[list(range(5)),list(range(5,10)),list(range(10,15))]
        y=bits(x,truth)
        self.assertEqual(covers(truth,list(range(169)),x,y),'reachable')
        self.assertEqual(covers(truth,list(reversed(range(169))),x,y),'missing pair')
