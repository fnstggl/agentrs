import unittest
import json
import numpy as np
from lab.certainty import generate,responses,words
from lab.span import Span
from lab.span_policy import cells,complete
from lab.span_vm import freeze,fit,emit,sever,restore
from lab.span_center import centered
from lab.span_verify import decode,exact
from lab.span_live import acquire,Unsupported
from lab.graph import Program
from certainty.audit import terminal

class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g,y,n=generate(4)
        d,_=responses(g,y,6)
        cls.r,cls.prefix=next((r,p) for r,p in cells(d) if len(r)==17)
        cls.g=g[cls.r].tolist()
        cls.y=y[cls.r].tolist()

    def test_independence(self):
        s=Span()
        for k in [3,6,5,7]:s.add(k,k)
        self.assertEqual(s.access,[3,6,7])
        for x in range(8):
            v,c=s.reduce(x)
            self.assertEqual(v,0)
            for i,p in enumerate(s.access):
                if c>>i&1:x^=p
            self.assertEqual(x,0)

    def test_single_graph(self):
        for compiler in (freeze,centered):
            raw,access=compiler(self.g,self.y,self.prefix)
            queries=complete(self.prefix,access)
            self.assertEqual(len(set(access)-set(queries[:16])),16)
            b=emit(raw,fit(raw,self.prefix)).dump()
            n=0
            heads=set()
            for g,y in zip(self.g,self.y):
                rows=[(w,terminal(g,y,w)) for w in queries]
                self.assertEqual(rows[:16],self.prefix)
                h=fit(raw,rows[::-1])
                heads.add(h)
                p=emit(raw,h)
                self.assertIsNone(exact(decode(p.dump()),g,y))
                n+=int(exact(decode(b),g,y) is None)
                for w in words(4):
                    self.assertEqual(p.run(w+(0,))[-1],terminal(g,y,w))
            self.assertEqual(len(heads),17)
            if compiler==centered:self.assertEqual(n,1)
            with self.assertRaises(ValueError):
                fit(raw,rows+[(rows[0][0],1-rows[0][1])])

    def test_online(self):
        raw,basis=centered(self.g,self.y,self.prefix)
        for i in [0,16]:
            seen=[]
            def ask(w):
                self.assertEqual(trace[-1][0],w)
                self.assertNotIn(w,seen)
                seen.append(w)
                return terminal(self.g[i],self.y[i],w)
            trace=[]
            frozen,paid,b,a=acquire(ask,trace,centered)
            self.assertEqual(len(seen),32)
            self.assertEqual(frozen,raw)
            self.assertEqual(paid[:16],self.prefix)
            self.assertEqual(seen,complete(self.prefix,basis))
            self.assertIsNone(exact(decode(a),self.g[i],self.y[i]))

    def test_sever_and_refuse(self):
        raw,_=freeze(self.g,self.y,self.prefix)
        cut,edge=sever(raw)
        self.assertNotEqual(raw,cut)
        self.assertEqual(restore(cut,edge),raw)
        p=json.loads(emit(raw,1).dump())
        p['nodes'][-1][-1][0]=1
        with self.assertRaises(ValueError):decode(json.dumps(p))

    def test_unknown_family(self):
        # No prediction guarantee beyond the finite family.
        trace=[]
        with self.assertRaises(Unsupported):
            acquire(lambda w:int(len(trace)==32),trace)
