import unittest
import numpy as np
from . import search,buy,host,port
from .compile import emit
from .grade import counts
from .records import RULES


class Search(unittest.TestCase):
    def test_roundtrip(self):
        x=np.random.default_rng(52).integers(8192,size=(77,16))
        for k in RULES:
            s=host.device(855,k)[0]
            a=search.pack(s)
            self.assertEqual(s,search.unpack(a))
            self.assertTrue(np.array_equal(search.simulate([a],x)[0],counts(emit(s)['raw'],x)))

    def test_invalid(self):
        a=search.pack([0,[],[]])
        a[81]=5
        self.assertRaises(ValueError,search.simulate,[a],[[3]])
        self.assertRaises(ValueError,search.simulate,[a[:85]],[[3]])
        self.assertRaises(ValueError,search.simulate,[[0]*86],[[8192]])

    def test_native_scores(self):
        for k in RULES:
            d=host.device(1332,k)
            t=buy.collect(1,'plain',host.meter(d,host.noise(1332)))
            for n in (16,32):
                x,y=t['x'][:n],t['y'][:n]
                for style in range(3):
                    a,score,log=search.pool(x,y,3,500,style)
                    if k in RULES[:3]:
                        self.assertEqual(len(a),1)
                    v=np.ravel(y)
                    for row,l in zip(a,score):
                        z=search.simulate([row],x).ravel().astype(float)
                        zz=z@z-z.sum()**2/(len(z)+.35)
                        zy=z@v-z.sum()*v.sum()/(len(v)+.35)
                        gain=np.sign(zy)*np.clip(abs(zy/zz),.85,1.15)
                        b=np.sum(v-gain*z)/(len(z)+.35)
                        ref=((v-gain*z-b)**2).sum()+.35*b*b
                        self.assertAlmostEqual(l,ref,places=6)

    def test_duplicate(self):
        a=np.stack([search.pack(host.device(59,k)[0]) for k in ('Fade','Trail')])
        ids,_=search.shortlist(np.concatenate((a,np.repeat(a[:1],96,0))),np.zeros(98))
        self.assertEqual(len(ids),2)

    def test_first_actions(self):
        d=host.device(991,'Fade')
        reply=host.meter(d,host.noise(991))
        from .active import buyer
        class Halt(Exception): pass
        def orders(extra):
            x=[]
            def ask(w):
                if len(x)==7:
                    raise Halt
                x.append(w)
                return [v+(extra if len(x)>6 else 0.) for v in reply(w,len(x)-1)]
            self.assertRaises(Halt,buyer,ask)
            return x
        self.assertEqual(orders(0.),orders(200.))
