"""Software and information-boundary checks. No future data passed to fit."""
import unittest
import json
import numpy as np
from . import port,host,inverse,grade,buy,compile
from .records import read,units,require,canonical,digest


class Fit(unittest.TestCase):
    def test_class_coverage(self):
        self.assertEqual(len(set(inverse.FAMILY)),19)
        self.assertEqual(len(set(inverse.ALL)),91)
        for g,k in units():
            sp,h=host.device(g,k)
            x=host.goals(g)[:6,:8].copy()
            x[:2]=port.OPEN
            expected=host.response(sp,h,x)
            f=inverse.features(x,sp)
            self.assertTrue(np.allclose(h[0]+f@h[1:],expected.ravel()))
            self.assertTrue(np.array_equal(grade.predict(compile.emit(sp)['raw'],x).reshape(-1,2),f))

    def test_profile(self):
        r=np.random.default_rng(8023)
        f=r.normal(size=(17,128,2))
        f[2,:,0]=f[2,:,1]
        f[5,:,0]=0
        t=r.normal(size=128)
        self.assertTrue(np.allclose(inverse.losses(f,t),[port.refit(q,t)['sse'] for q in f]))
        p=port.refit(f[3],t)
        self.assertEqual(p,port.refit(f[3],t))
        self.assertEqual(p['rows'],128)

    def test_jacobian(self):
        r=np.random.default_rng(333)
        x=r.integers(0,4097,(3,8))
        a,b=inverse.matrices(x,inverse.ALL)
        w=r.normal(size=(91,2,12))
        _,j=inverse.responses(a,b,w,True)
        d=r.normal(size=w.shape)
        step=1e-5
        y=(inverse.responses(a,b,w+d*step)-inverse.responses(a,b,w-d*step))/(2*step)
        self.assertTrue(np.allclose(y,(j@d.reshape(91,24,1))[...,0]))

    def test_trace(self):
        for design in ('uniform','pulse','feedback'):
            tape=read('buy-'+design)
            replay=read('play-'+design)
            for i,t in tape.items():
                x,y=t['x'],t['y']
                self.assertTrue(t['ok'])
                self.assertEqual(t['sha'],replay[i]['sha'])
                self.assertEqual(t['sha'],digest(canonical([x,y])))
                self.assertEqual(t['bill'],port.price(32))
                self.assertEqual(t['seals'],[digest(canonical([x[:j+1],y[:j]])) for j in range(32)])
                np.testing.assert_allclose(y,host.response(*host.device(*i),x)+host.noise(i[0]))
                if i[1]=='Window':
                    n=32 if design=='pulse' else 2
                    self.assertEqual(y[:n],tape[i[0],'Motion']['y'][:n])

    def test_no_routing(self):
        t=read('buy-uniform')[611300,'Motion']
        z=compile.emit(port.BASE)
        raw=z['raw']
        x,y=t['x'][:16],t['y'][:16]
        h=grade.calibrate(raw,x,y)
        self.assertEqual(grade.calibrate(raw,x,y),h)
        a=grade.predict(raw,x)
        self.assertTrue(np.array_equal(grade.predict(raw,x[::-1]),a[::-1]))
        self.assertTrue(np.array_equal(a[0],grade.predict(raw,x[:1])[0]))
        with self.assertRaises(ValueError):
            grade.predict(raw+' ',x)
        with self.assertRaises(ValueError):
            grade.grade_one(t,dict(z,raw=raw+' '),16,[],[])

    def test_no_answers(self):
        from unittest.mock import patch
        def fail(name,ask):
            ask([1]*8)
        with patch.object(buy,'policy',fail):
            with self.assertRaisesRegex(ValueError,'opening'):
                buy.run('uniform',lambda *args:None)
        with patch.object(buy,'policy',lambda name,ask:None):
            with self.assertRaisesRegex(ValueError,'short'):
                buy.run('uniform',lambda *args:None)
