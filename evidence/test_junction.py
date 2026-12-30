import unittest,json
import numpy as np
from junction.physics import bare,draw,SETTINGS,grid,loaded
from lab.junction import factor,numbers,forecasts,library
from lab.junction_episode import inputs
from lab.junction_vm import emit
from lab.graph import Program
from circuits.laws import learn

class TestJunction(unittest.TestCase):
    def setUp(self):
        with open('junction/smoke.jsonl') as f:self.row=json.loads(next(f))
        self.m=self.row['model']
        self.g=grid()
        self.laws=learn()[0]
        self.edges,self.ports=draw(612,'bridge')
    def test_identity(self):
        f,H=factor(self.m)
        self.assertEqual(H,[(0,1,1),(1,0,1),(1,1,0)])
        u=bare(self.edges,SETTINGS)
        np.testing.assert_allclose(numbers(f,SETTINGS)@np.array(H),u)
        np.testing.assert_allclose(numbers(f,SETTINGS),u.sum(1,keepdims=True)/2-u)
    def test_raw(self):
        P,_=forecasts(self.laws,library(5),inputs(self.m,self.g,'raw'))
        self.assertEqual(len(P),472)
        self.assertGreater(np.max(abs(P-loaded(self.edges,self.ports,self.g)),axis=1).min(),.1)
    def test_cut(self):
        a,b,c=[emit(self.m,self.row['plan'],self.laws,self.g,k) for k in (False,True,False)]
        self.assertTrue(a[1])
        self.assertEqual(a,c)
        p,q=map(lambda r:Program.load(r[0]),[a,b])
        self.assertEqual(sum(i!=j for i,j in zip(p.ops,q.ops)),1)
        ids=list(range(len(self.g)))
        self.assertNotEqual(p.run(ids),q.run(ids))
        np.testing.assert_allclose(np.array(p.run(ids))/1e7,loaded(self.edges,self.ports,self.g),rtol=.01)
