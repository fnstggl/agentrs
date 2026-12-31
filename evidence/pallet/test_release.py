"""Exercise the public/inverse boundary, assisted transfer and frozen releases."""
import unittest
from copy import deepcopy
from . import host,grade,reuse,reserve,search,port
from .records import FIRST,read,digest,canonical,total
from .review import rival,profile_limit


class Release(unittest.TestCase):
    def test_fallback(self):
        for b in ('cover','plain'):
            t=read('buy-'+b)[FIRST,'Keyed']
            for fn in (rival.solve,profile_limit.solve):
                s,w=fn(t['x'],t['y'])
                self.assertIsNone(s)
            z=read('base-'+b)[FIRST,'Keyed']['arms']
            q=read('challenge-'+b)[FIRST,'Keyed']['arms']
            for arm,v in q.items():
                a=z['consensus'+('-cold' if arm.endswith('-cold') else '')]
                self.assertEqual(v['raw'],a['raw'])
                self.assertTrue(v['work']['fallback'])
                self.assertGreaterEqual(v['cost']['cpu'],a['cost']['cpu'])

    def test_swap(self):
        key=FIRST,'Relief'
        t=read('buy-active')[key]
        z=deepcopy(read('base-active')[key])
        z['arms']['minimum']=z['arms']['minimum-cold']
        with self.assertRaisesRegex(ValueError,'fit input'):
            grade.evaluate(t,z,False)

    def test_calibration_regression(self):
        t=read('service')
        at20=sum(v['steps']['fresh']['20']['score']['q']-v['steps']['increment']['20']['score']['q']
                 for (g,k),v in t.items() if k=='Relief')/8
        self.assertGreater(at20,.02)
        for i,v in t.items():
            for m,series in v['steps'].items():
                for n,release in series.items():
                    if m=='frozen':
                        self.assertEqual(release['body'],series['16']['body'])
                    self.assertLessEqual(release['cumulative']['cpu'],20)

    def test_coupled_release(self):
        a=read('reuse')
        for (g,k),t in a.items():
            p=t['arms']
            self.assertEqual(p['intact']['body'],p['restored']['body'])
            self.assertEqual(p['absent']['body'],p['deleted']['body'])
            for key in ('intact','wrong','misleading'):
                h=p[key+'-guard']
                obj=h['work']
                reject=min(obj['costs'])//10000>min(obj['absent'])//10000
                self.assertEqual(reject,obj['reject'])
                self.assertEqual(h['body'],p['absent' if reject else key]['body'])
                self.assertIn(len(bytes.fromhex(h['message'])),(0,6))

    def test_signature(self):
        x=[[10*i+4+r,10*j+b] for i in range(12)for r in (0,1)
           for j in range(12)for b in range(10)]
        a=read('base-active')
        for (g,k),v in a.items():
            h=host.device(g,k)[0]
            sets=[h]
            for m in ('minimum-cold','consensus-cold'):
                p=v['arms'][m]['s']
                sets.append([port.BASE]+(p[1] if p[0] else [port.BASE]*11))
            z=search.simulate(sets,x)
            self.assertTrue((z[0]==z[1:]).all())
