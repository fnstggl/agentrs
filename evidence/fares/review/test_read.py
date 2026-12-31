"""Synthetic semantic and deliberate corruption checks for the independent reader."""
from collections import Counter
import json
import unittest
import numpy as np
if __package__:
    from .read_world import DEFAULT,KINDS,OPEN,binary,clean,eligible,fit,goals,scalar,sha,witness,world
    from .read_machine import Machine,inspect,lower,proof
    from .read_states import states
    from .read_limits import batch,short_pairs
    from .read import capacity,score
    from .read_tape import PRICES,legal
    from .read_pairs import oracle
else:
    from read_world import DEFAULT,KINDS,OPEN,binary,clean,eligible,fit,goals,scalar,sha,witness,world
    from read_machine import Machine,inspect,lower,proof
    from read_states import states
    from read_limits import batch,short_pairs
    from read import capacity,score
    from read_tape import PRICES,legal
    from read_pairs import oracle


A=[2,0,[list(range(j,j+6))for j in range(0,24,6)]]
B=[3,0,A[2]]
FEE=dict(wall=3.,cpu=2.5,kib=524288)


class Checks(unittest.TestCase):
    def test_ledger(self):
        self.assertEqual(scalar(A,[0,1,1]),2)
        self.assertEqual(scalar(B,[0,1,1]),1)
        self.assertEqual(scalar(A,[0,24,1]),2)
        self.assertEqual(scalar(A,[0,24,2]),3)
        self.assertEqual(scalar(A,[0,25,24,0]),3)
        for s in (A,B):
            self.assertEqual(clean(s,OPEN).tolist(),[8,4])
        for s in (DEFAULT,[1,1,[]]):
            self.assertEqual(clean(s,OPEN).tolist(),[8,8])
        self.assertEqual(scalar([1,3,[]],[15,12]),0)
        with self.assertRaises(ValueError):scalar(B,[96])
        with self.assertRaises(ValueError):clean([2,0,[A[2][0]]*4],OPEN)

    def test_separator(self):
        self.assertEqual(witness(A,A),[])
        self.assertEqual(witness(A,B,True),[3])
        self.assertEqual(witness(A,B),[0,1,1])
        self.assertEqual(len(witness(DEFAULT,A)),2)
        self.assertEqual(witness(DEFAULT,[1,8,[]]),[32])
        self.assertEqual(len(states(2)[0]),73)
        self.assertEqual(len(states(3)[0]),53)

    def test_graph(self):
        for k in KINDS:
            s,_=world(71,k)
            raw=lower(s)
            vm=Machine(raw)
            v=dict(s=s,raw=raw,**vm.metadata)
            x=goals(71)
            sizes,bill,prices=inspect(v,OPEN,x)
            self.assertEqual(prices.tolist(),[scalar(s,t)for a in x for t in a.tolist()])
            self.assertGreater(sizes,0)
            self.assertEqual(bill.tolist(),[scalar(s,q)for q in OPEN])
            with self.assertRaises(ValueError):inspect(dict(v,charge=1),OPEN,x)

    def test_corrupt_age_and_amount(self):
        a=json.loads(lower(A))
        for node in a['nodes']:
            if node[0]=='gather'and len(node[2])==8 and node[2][7]==1:
                node[2][3]=1
                break
        with self.assertRaises(ValueError):proof(Machine(binary(a).decode()),A)
        a=json.loads(lower(B))
        a['nodes'][-1][2]=1
        with self.assertRaises(ValueError):proof(Machine(binary(a).decode()),B)
        with self.assertRaises(ValueError):Machine(lower(B)+' ')

    def test_capped_and_tied(self):
        self.assertEqual(fit(np.array([8]),[-2]),(1,[4,4]))
        self.assertEqual(fit(np.array([8]),[-6]),(-1,[4,2]))
        self.assertEqual(fit(np.array([8]),[0]),(1,[4,4]))
        self.assertEqual(capacity(np.array([5,5,5,7]),np.array([1,1,12,8])),12)
        self.assertTrue(eligible(FEE,FEE))
        self.assertFalse(eligible(FEE,dict(FEE,cpu=2.5001)))
        self.assertFalse(eligible(dict(FEE,kib=524289)))

    def test_prescribed_grade(self):
        x=OPEN
        y=[-8,-4]
        paid=clean(A,x)
        raw=np.repeat([8,3],256)
        t=dict(x=x,y=y,ok=True)
        v=dict(sha=sha(lower(A).encode()),cost=FEE)
        target=np.repeat([-8,-2],256)
        detail=dict(fee=FEE,execution=FEE,hits=1792,q=.875,features=raw.astype('u1').tobytes().hex(),
                    strata=[1024,768],exact=[256,0],ok=True,head=-1,prefix=sha([x,y]),artifact=v['sha'])
        def run(z):
            return score(t,v,z,2,paid,raw,target,Counter())
        self.assertEqual(run(detail)[0],-1)
        for key,value in [('head',1),('prefix',''),('hits',0),('features',''),('q',0.),('ok',False),('exact',[0,0])]:
            with self.assertRaises(ValueError):run(dict(detail,**{key:value}))

    def test_order(self):
        x=OPEN*16
        y=clean(A,x).tolist()
        hashes=[sha([x[:j],y[:j],w])for j,w in enumerate(x)]
        events=[dict(n=j,before=h,forecast=8)for j,h in enumerate(hashes)]
        t=dict(x=x,y=y,sha=sha([x,y]),cost=FEE,replay=FEE,ok=True,
               events=events,seals=hashes,**PRICES)
        legal(t)
        for field,value in [('moves',831),('ok',False),('replies',256)]:
            with self.assertRaises(ValueError):legal(dict(t,**{field:value}))
        y=y[:]
        y[5]=-7
        with self.assertRaises(ValueError):legal(dict(t,y=y,sha=sha([x,y])))

    def test_calibration(self):
        self.assertEqual(oracle(np.array([0,5,8]),np.array([15,5,9])),(5,45))
        for g in (A,B):
            for i in range(2):
                for j in range(2):
                    x=[3,0 if i else 24,7,4 if j else 48,7,4 if j else 48,75,72]
                    self.assertEqual(scalar(g,x),7-i-2*j)

    def test_swap_basis(self):
        self.assertFalse(short_pairs(np.array(OPEN)).any())
        self.assertEqual(len(batch(471,'Issue',OPEN)),218)
        self.assertEqual(np.unique(batch(471,'Extend',OPEN),axis=0).tolist(),[[8,4]])
        x=[[0,25,0,47,35,55,59,59]]
        edge=short_pairs(np.array(x))
        self.assertEqual(np.argwhere(edge).tolist(),[[0,6]])


if __name__=='__main__':
    unittest.main()
