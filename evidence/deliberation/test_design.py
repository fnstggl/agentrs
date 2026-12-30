from unittest import TestCase
import numpy as np
from memory import *
from experiment import challenge
from induction import posterior
from exact import solve
from collections import Counter

class Design(TestCase):
    def test_inverse(self):
        for b in [('x','s'),('s+x','s+x')]:
            for a in product((0,1),repeat=6):
                v=[0,*a]
                y=execute(b,np.array([v]))[0]
                h=infer(b,list(range(7)),y,1)
                self.assertTrue((h==v).all(1).any())
    def test_symmetry(self):
        b=('x','s')
        w=[7]*8
        e=Evidence([(w,list(range(8)))])
        self.assertEqual(e.known,{0:0})
        self.assertEqual(e.options,[(b,1)])
    def test_conditioning(self):
        e=Evidence([([0]*8,list(range(8)))])
        # First two address bits suffice. Every singleton explanation fails.
        words=[[0,1,2,3],[0,3,1,2]]
        t=(0,0,(1,0,1))
        for w in words:
            y=execute(e.body,apply(t,np.array([w])))[0].tolist()
            e.observe(w,y)
        x,v=e.labels()
        self.assertEqual(size(solve(x,v,Counter())),2)
    def test_export(self):
        rng=np.random.default_rng(10)
        words=rng.integers(1024,size=(7,15))
        for b in terms():
            for t in [0,(5,1,(2,0,1))]:
                vm=Program.load(compile_vm(b,t,-1))
                self.assertEqual([vm.run(w) for w in words.tolist()],(-execute(b,apply(t,words))).tolist())
    def test_unanimous(self):
        x=np.array([0,1023])
        t=challenge(x,0,np.random.default_rng(15))
        self.assertEqual(apply(t,x).sum(),0)
        q=int(np.flatnonzero(apply(t,X))[0])
        y=[]
        for target in (0,t):
            vm=Program.load(compile_vm(('x','s'),target,1))
            y.append(vm.run([0,q]))
        self.assertEqual(y,[[0,1],[0,0]])
    def test_duplicate(self):
        x=np.array([0,4,9])
        y=np.array([0,0,1])
        a=[0,(0,0,1)]
        ts,p=posterior(a*96,x,y)
        other,q=posterior(a,x,y)
        self.assertEqual(ts,other)
        self.assertEqual(p.tolist(),q.tolist())
    def test_cut(self):
        t=(2,0,1)
        b=('x','s')
        w=[0,4,0]
        def score(m):
            return Program.load(compile_vm(b,t,1,m)).run(w)
        self.assertEqual(score('live'),score('sham'))
        self.assertNotEqual(score('live'),score('cut'))
