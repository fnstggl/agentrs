"""Isolation, graph semantics and active replay controls. No model checkpoint needed."""
import unittest
import torch
import numpy as np

from assembly_study import A, host, r, law, task, trial
from swm2.v3gpu import combine as C, branch as B


from swm2.v3gpu import conventions as CV


class Checks(unittest.TestCase):
    def setUp(self):
        self.x,self.y,_=task(170,law(np.random.default_rng(13),0),5,4,152)
        torch.manual_seed(150)
        self.ops=(A.Bank(torch.randn(1,8),torch.tensor([True])),B.Piece(torch.randn(1,9),9.))

    def test_refit_and_query_isolation(self):
        x,y=self.x,self.y
        env=host(x,y)
        policy=C.Search()
        p,tr,s=r.E.research_episode(self.ops,env,12,None,policy=policy)
        self.assertEqual(len(env.y),20)
        self.assertEqual(len(set(t['row'] for t in tr)),12)
        self.assertEqual(s['proposals'],2*20+4*60+16*120)
        pred=r.E.deploy(p,env,None,None,x[56:])
        # Independently fit the explicit slope and intercept by least squares.
        z=C.evaluate(p,env.X).double()
        design=torch.stack([z,torch.ones_like(z)],1)
        K=design.T@design+torch.diag(torch.tensor([p.ridge,0.],dtype=torch.double))
        a,b=torch.linalg.solve(K,design.T@env.y.double())
        want=a*C.evaluate(p,x[56:])+b
        torch.testing.assert_close(pred,want,atol=2e-5,rtol=1e-5)
        ybad=y.clone()
        ybad[56:]+=100
        xbad=x.clone()
        xbad[56:]*=-10
        env2=host(xbad,ybad)
        q,u,_=r.E.research_episode(self.ops,env2,12,None,policy=policy)
        self.assertEqual(p.tree,q.tree)
        self.assertEqual([t['row'] for t in tr],[t['row'] for t in u])
        self.assertTrue(torch.equal(pred,r.E.deploy(q,env2,None,None,x[56:])))

    def test_precommit_and_duplicate(self):
        env,p,tr,_=trial(self.ops,self.x,self.y,C.Search(),4)
        altered=self.y.clone()
        altered[8:56]+=1
        _,_,tr2,_=trial(self.ops,self.x,altered,C.Search(),4)
        self.assertEqual(tr2[0]['row'],tr[0]['row'])
        self.assertEqual(tr2[0]['forecast'],tr[0]['forecast'])
        self.assertNotEqual(tr2[0]['error'],tr[0]['error'])
        with self.assertRaises(ValueError):
            trial(self.ops,self.x,self.y,C.Search(forced=(0,0)),2)

    def test_tree_enumeration_and_empty_budget(self):
        x=self.x[:8]
        descriptors,z=C.compile_all(self.ops,x,C.Search())
        for j in range(0,len(z),19):
            p=C.write(descriptors,self.ops,.03,j)
            torch.testing.assert_close(z[j],C.evaluate(p,x))
        h,p,tr,_=trial(self.ops,self.x,self.y,C.Search(),0)
        self.assertEqual(len(tr),0)
        self.assertEqual(len(h.y),8)
        self.assertTrue(torch.isfinite(C.deploy(p,h,self.x)).all())

    def test_joint_sign_search(self):
        h,p,tr,s=trial(self.ops,self.x,self.y,CV.conventions(self.ops),4)
        self.assertEqual(s['fits'],4*2200*5)
        ix=tuple(t['row'] for t in tr)
        opt=C.Search(forced=ix)
        losses=[]
        for z in range(4):
            variants=CV.signs(self.ops,z)
            _,table=C.compile_all(variants,h.X,opt)
            losses.append(float(A.fit(table,h.y,opt.ridge)[0].min()))
            self.assertEqual(tuple(q.sign for q in variants),
                             (-1 if z&1 else 1,-1 if z&2 else 1))
        got=float(A.fit(C.evaluate(p,h.X),h.y,opt.ridge)[0])
        self.assertAlmostEqual(got,min(losses),places=5)
        _,q,_,_=trial(self.ops,self.x,self.y,CV.conventions(self.ops,opt),4)
        self.assertEqual(q.tree,p.tree)
        torch.testing.assert_close(C.deploy(p,h,self.x),C.deploy(q,h,self.x))
        with self.assertRaises(ValueError):
            CV.conventions(self.ops[:1])
        with self.assertRaises(ValueError):
            trial(self.ops,self.x,self.y,CV.Alternatives((opt,),()),4)

    def test_feedback_replay(self):
        P=self.ops[0]
        h,p,tr,_=trial(P,self.x,self.y,A.Policy(),6)
        self.assertEqual(len(tr),6)
        ix=tuple(t['row'] for t in tr)
        h2,q,u,_=trial(P,self.x,self.y,A.Policy(forced=ix),6)
        self.assertEqual(p.inputs,q.inputs)
        self.assertTrue(torch.equal(A.deploy(p,h,self.x),A.deploy(q,h2,self.x)))
        with self.assertRaises(ValueError):
            trial(P,self.x,self.y,A.Policy(forced=(100,)),1)


if __name__=='__main__':
    unittest.main()
