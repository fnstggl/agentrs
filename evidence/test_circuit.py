import unittest,json
import numpy as np
from circuits.bench import D,X,tree,response,initial,source
from circuits.laws import learn
from lab.circuit_search import Search,decode,to_steps,values,calc
from lab.circuit_induce import value,catalogue
from lab.circuit_active import compile_vm,Program,options,inverse
from circuits.diagnose import pick,rivals
class Circuit(unittest.TestCase):
    def test_expressions(self):
        lib,w=learn()
        self.assertGreater(w['rejected'],0)
        for i in range(5):
            t=tree(i)
            x=np.random.default_rng(i).uniform(.2,8,(16,D))
            np.testing.assert_allclose(value(lib,t,x),response(t,x),rtol=1e-11)
    def test_program(self):
        lib,_=learn()
        for i in [20,70,123]:
            t=tree(i)
            vm=compile_vm(lib,t,D)
            cut=compile_vm(lib,t,D,True)
            a,b=[Program.load(p).run(list(range(1024))) for p in (vm,cut)]
            self.assertNotEqual(a,b)
            self.assertEqual(sum(u!=v for u,v in zip(json.loads(vm)['nodes'],json.loads(cut)['nodes'])),1)
            np.testing.assert_allclose(np.array(a)/1e7,response(t,X),rtol=0,atol=5.01e-8)
    def test_vectorized(self):
        s=Search(D,1,40)
        steps=to_steps(s.pop)
        y=values(steps,X[::13])
        for t,p in zip(steps,y):
            np.testing.assert_allclose(p,calc(decode(t),X[::13]))
    def test_need_two(self):
        lib,_=learn()
        trees,table=catalogue(lib,D)
        ids=initial(134)+[512,256,128,64,32,16]
        a,b=source(134)
        np.testing.assert_array_equal(a[1][ids],b[1][ids])
        C,m=inverse(lib,trees,table,options(D),X,ids,b[1][ids])
        P=rivals(lib,C,X,*b[1][ids][:2])
        self.assertEqual(len(P),4)
        j,k=pick(P,ids)
        self.assertEqual(k,2)
        Q=P[abs(P[:,j]-b[1][j])<=2.2e-6]
        self.assertEqual(len(Q),2)
        self.assertEqual(pick(Q,ids+[j])[1],1)
