"""Public-pilot regression and invalidity tests."""
import json,os,unittest
from pathlib import Path
from random import Random
import numpy as np
from lab.spacing import check,build,features,fit,predict
from .host import KINDS,font,detail,goals,port
from .solve import design,line,numeric,library,search
from .preflight import witness,controls
from .pilot import infer
from work.route import canonical,digest


class Width(unittest.TestCase):
    def test_references(self):
        ref = json.loads(Path(__file__).with_name('preflight.json').read_text())
        self.assertEqual(controls(),ref['controls'])
        for row in ref['cases']:
            self.assertEqual(witness(row['key']),row)

    def test_padding_and_batch(self):
        for k in KINDS:
            _,edge,*_ = font(62159,k)
            w = goals(59190)[:8]+[[0],[1],[1,3,27]]
            raw = build(k,edge).dump()
            z = features(raw,w)
            np.testing.assert_array_equal(z,features(raw,w,True))
            np.testing.assert_array_equal(z,features(raw,w[::-1])[::-1])
            if k!='Flip':
                np.testing.assert_array_equal(z,design(w,[(k,edge)])[0])

    def test_strict_alias(self):
        for k in ('Touch','Fuse'):
            spec = font(77777,k)
            a = next(i for i,v in enumerate(spec[1]) if v//3==v%3)
            b = next(i for i,v in enumerate(spec[1]) if v//3!=v%3)
            w = [[2*a]*16,[2*b]*16]
            z = features(build('Keep').dump(),w)
            self.assertEqual(z[0].tolist(),z[1].tolist())
            self.assertGreater(abs(port(spec)(w[0])-port(spec)(w[1])),2)
            self.assertFalse(np.array_equal(*features(build(k,spec[1]).dump(),w)))

    def test_rollover(self):
        raw = build('Fuse',[0]*18).dump()
        self.assertEqual(features(raw,[[1]*48]).tolist(),[[48,48,24]])
        self.assertRaises(ValueError,features,raw,[[1]*49])
        self.assertRaises(ValueError,features,raw,[[36]])
        self.assertRaises(ValueError,port(font(555,'Keep')),[1]*17)
        self.assertRaises(ValueError,build,'Touch',[9]*18)
        self.assertRaises(ValueError,build,'Fuse',[0]*17)

    def test_calibration(self):
        z = np.array([[1,0,0],[1,1,0],[2,1,1]])
        for s in (-1,1):
            y = np.array([12,14,23])*s
            a = fit(z,y)
            np.testing.assert_allclose(a,[12*s,2*s,-3*s])
            np.testing.assert_array_equal(predict(z,a,s),y)
            np.testing.assert_array_equal(predict(z,[12.5*s,2*s,-3*s],s),[13*s,15*s,24*s])
        np.testing.assert_allclose(fit(z[:2],[12,14]),[12,2,0])

    def test_constraint_contains_truth(self):
        r = Random(191)
        for i in range(12):
            x = [[0],[1]]+[line(r,i%2) for _ in range(30)]
            for k in KINDS:
                spec = font(i,k)
                y = [port(spec)(w) for w in x]
                j = [detail(spec,w)[0][2] for w in x]
                c,m = numeric(x,y)
                self.assertTrue(np.any((c==j).all(axis=1)))
                self.assertTrue(np.all(m>0))

    def test_context_equivalence(self):
        k,edge,*_ = font(900,'Fuse')
        alt = [3*((v//3+1)%3)+(v+1)%3 for v in edge]
        w = goals(61204)
        a,b = (build(k,e).dump() for e in (edge,alt))
        self.assertNotEqual(a,b)
        np.testing.assert_array_equal(features(a,w),features(b,w))


@unittest.skipUnless(os.getenv('SPACING_CHECK'),'requires a compiled pilot')
class Search(unittest.TestCase):
    def test_recovery(self):
        d = Path(os.environ['SPACING_CHECK'])
        f = library(d/'search.so')
        for i,k in enumerate(KINDS[:2]):
            original = json.loads((d/f'first/{i:03}.infer').read_bytes())
            self.assertEqual(digest(canonical(infer(f,61200,k,'uniform'))),original['sha'])

    def test_buyer_future(self):
        d = Path(os.environ['SPACING_CHECK'])
        r = json.loads((d/'first/014.infer').read_bytes())['record']
        f = library(d/'search.so')
        output = search(f,r['x'][:16],r['y'][:16],750000+61200*33+16)
        self.assertEqual(canonical(output),canonical([r['plans']['16'],r['checks']['16']]))
        different = r['y'][:16]+[0]*16
        a = search(f,r['x'][:16],different[:16],750000+61200*33+16)
        self.assertEqual(canonical(a),canonical(output))
        self.assertRaises(ValueError,search,f,r['x'],different,11)
