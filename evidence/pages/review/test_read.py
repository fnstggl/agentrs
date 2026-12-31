"""Independent reader checks on constructed examples, with deliberate damage."""
from collections import Counter
from copy import deepcopy
from itertools import product
import json
import unittest
import numpy as np
if __package__:
    from .read_world import D01,OPEN,POINTS,binary,clean,eligible,fit,scalar,sha,targets,witness,world
    from .read_tape import PRICE,legal,pair
    from .read_machine import Machine,inspect,lower,proof
    from .read_states import residuals
    from .read_limits import batch
    from .read import score
    from .read_twin import bound
else:
    from read_world import D01,OPEN,POINTS,binary,clean,eligible,fit,scalar,sha,targets,witness,world
    from read_tape import PRICE,legal,pair
    from read_machine import Machine,inspect,lower,proof
    from read_states import residuals
    from read_limits import batch
    from read import score
    from read_twin import bound


A=[2,0,[list(range(j,j+7))for j in range(0,28,7)]]
B=[3,0,A[2]]
FEE=dict(wall=4.,cpu=2.5,kib=524288)


class Consumer(unittest.TestCase):
    def test_first_and_strict(self):
        self.assertEqual(scalar([1,4,[]],[39,3,1]),[0,0,1])
        self.assertEqual(scalar(A,[7,56,3,2]),[0,1,0,0])
        self.assertEqual(scalar(A,[0,57,57]),[0,0,0])
        self.assertEqual(scalar(B,[0,57,57]),[0,0,1])
        for s in (D01,[1,1,[]],A,B):
            self.assertEqual(scalar(s,OPEN[1]),[0,1,1,1,1,1])
        with self.assertRaises(ValueError):clean(B,[[224]])

    def test_equivalence(self):
        self.assertEqual(witness(A,A),[])
        self.assertEqual(witness(A,B,1),[0])
        self.assertEqual(witness(A,B),[0,57,57])
        self.assertEqual(len(witness(A,D01)),2)
        self.assertEqual(residuals(A)['minimal'],46)
        self.assertEqual(residuals(B)['minimal'],46)
        self.assertEqual(residuals(D01)['minimal'],13)

    def test_aliases(self):
        x=[pair(0,j)for j in range(28)]
        changed=(clean(A,x)!=clean(B,x)).sum(1)
        self.assertEqual(changed.tolist(),[0]*7+[3]*21)
        v=batch(A,x)
        for i in (0,1):self.assertTrue(np.array_equal(v[i],clean((A,B)[i],x)))
        self.assertEqual(len(v),296)

    def test_graph(self):
        s,_=world(1201,'Header')
        raw=lower(s)
        v=dict(s=s,raw=raw,**Machine(raw).metadata)
        x,target,_=targets(1201,s,0)
        self.assertTrue(np.array_equal(inspect(v,OPEN,x)[2],target))
        with self.assertRaises(ValueError):inspect(dict(v,cells=1),OPEN,x)
        with self.assertRaises(ValueError):inspect(dict(v,charge=1),OPEN,x)
        obj=json.loads(raw)
        obj['nodes'][-1]=['write',1,3]
        with self.assertRaises(ValueError):proof(Machine(binary(obj).decode()),s)
        with self.assertRaises(ValueError):Machine(raw+' ')

    def test_order(self):
        x=OPEN*16
        y=clean(A,x).tolist()
        seals=[sha([x[:n],y[:n],q]) for n,q in enumerate(x)]
        e=[dict(n=i,before=s,forecast=[.5]*6)for i,s in enumerate(seals)]
        t=dict(**PRICE,x=x,y=y,cost=FEE,replay=FEE,ok=True,seals=seals,events=e,sha=sha([x,y]))
        legal(t)
        with self.assertRaises(ValueError):legal(dict(t,moves=639))
        u=deepcopy(t)
        u['y'][7][0]^=1
        u['sha']=sha([x,u['y']])
        with self.assertRaises(ValueError):legal(u)
        with self.assertRaises(ValueError):legal(dict(t,ok=False))

    def test_sign_and_fee(self):
        self.assertTrue(eligible(FEE,FEE))
        self.assertFalse(eligible(FEE,dict(FEE,cpu=2.5001)))
        self.assertFalse(eligible(dict(FEE,kib=524289)))
        paid=clean(A,OPEN)
        y=paid.copy()
        y[1]^=1
        self.assertEqual(fit(paid,y),(0,[6,6]))
        t=dict(x=OPEN,y=y.tolist(),ok=True)
        raw=np.arange(POINTS,dtype='u1')%2
        v=dict(sha=sha(lower(A).encode()),cost=FEE)
        detail=dict(fee=FEE,execution=FEE,hits=POINTS,q=1.,features=np.packbits(raw).tobytes().hex(),
                    strata=[POINTS//2]*2,ok=True,head=0,prefix=sha([OPEN,t['y']]),artifact=v['sha'])
        def run(d):
            return score(t,v,d,2,paid,raw,raw,Counter())
        self.assertEqual(run(detail)[0],0)
        for field,bad in [('head',1),('prefix',''),('hits',0),('features',''),('q',0.),('ok',False)]:
            with self.assertRaises(ValueError):run(dict(detail,**{field:bad}))

    def test_twin(self):
        zoo=np.array(list(product(range(2),repeat=5)))
        for a,b in product(zoo,zoo):
            errs=(zoo!=a).sum(1)
            err2=(zoo!=b).sum(1)
            optimum=(np.maximum(errs,5-errs)+np.maximum(err2,5-err2)).max()
            self.assertEqual(bound(a,b)[1],optimum)


if __name__=='__main__':
    unittest.main()
