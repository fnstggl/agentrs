import unittest
import numpy as np
from . import search,buy,host
from .compile import emit
from .grade import counts
from .records import RULES


class Search(unittest.TestCase):
    def test_roundtrip(self):
        x=np.random.default_rng(52).integers(117,size=(77,16))
        for k in RULES:
            s=host.device(855,k)[0]
            a=search.pack(s)
            self.assertEqual(s,search.unpack(a))
            self.assertTrue(np.array_equal(search.simulate([a],x)[0],counts(emit(s)['raw'],x)))

    def test_invalid(self):
        a=search.pack([0,[],[],[]])
        a[13]=2
        self.assertRaises(ValueError,search.simulate,[a],[[3]])
        self.assertRaises(ValueError,search.simulate,[a[:35]],[[3]])
        self.assertRaises(ValueError,search.simulate,[[0]*37],[[117]])

    def test_ignorable(self):
        s=host.device(932,'Clutch')[0]
        s[1][0]=0
        a=search.pack(s)
        b=a.copy()
        b[13]^=1
        self.assertTrue(np.array_equal(search.behavior(a),search.behavior(b)))
        b[25]^=1
        self.assertFalse(np.array_equal(search.behavior(a),search.behavior(b)))
        b[1:13]=0
        self.assertEqual(search.behavior(b).tolist(),[1]+[0]*36)

    def test_scores(self):
        for k in RULES:
            d=host.device(1332,k)
            t=buy.collect(1,'plain',host.meter(d,host.noise(1332)))
            for n in (16,32):
                x,y=t['x'][:n],t['y'][:n]
                for style in range(3):
                    a,score,log=search.pool(x,y,4,600,style,force=True)
                    v=np.ravel(y)
                    for row,l in zip(a,score):
                        z=search.simulate([row],x).ravel().astype(float)
                        zz=z@z-z.sum()**2/(len(z)+1)
                        zy=z@v-z.sum()*v.sum()/(len(v)+1)
                        gain=(1 if zy>=0 else -1)*np.clip(abs(zy/max(1.e-10,zz)),.9,1.1)
                        b=np.sum(v-gain*z)/(len(z)+1)
                        ref=((v-gain*z-b)**2).sum()+b*b
                        self.assertAlmostEqual(l,ref,places=7)

    def test_future(self):
        d=host.device(991,'Frame')
        reply=host.meter(d,host.noise(991))
        from .active import buyer
        class Halt(Exception): pass
        def orders(extra):
            x=[]
            def ask(w):
                if len(x)==15:
                    raise Halt
                x.append(w)
                return [v+(extra if len(x)>14 else 0.) for v in reply(w,len(x)-1)]
            self.assertRaises(Halt,buyer,ask)
            return x
        self.assertEqual(orders(0.),orders(200.))
