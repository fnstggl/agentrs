"""Unrelated fixtures and rejection checks."""
from collections import Counter
from itertools import product
import json
import unittest
import numpy as np
if __package__:
    from .read import score
    from .read_machine import Machine,inspect,lower,proof
    from .read_world import OPEN,binary,certificate,clean,fit,goals,scalar,sha,validate,witness,world
else:
    from read import score
    from read_machine import Machine,inspect,lower,proof
    from read_world import OPEN,binary,certificate,clean,fit,goals,scalar,sha,validate,witness,world


class Review(unittest.TestCase):
    def test_shift(self):
        x=OPEN+np.random.default_rng(204).integers(8,size=(8,35)).tolist()
        for s in ([[0]],[[31]],[[0],[1,7,31],[3,4,5,9,11]],
                  world(129,'Wide')[0],world(136,'Deep')[0]):
            vm=Machine(lower(s))
            count,paid,_=inspect(dict(raw=lower(s),s=s,**vm.metadata),x,goals(503))
            self.assertEqual(count,1<<len(sum(s,[])))
            self.assertEqual(paid.tolist(),[scalar(s,w)for w in x])
            self.assertEqual(clean(s,x,start=0).tolist(),[scalar(s,w,0)for w in x])
        self.assertEqual(scalar([[31]],list(range(4))+[0]*31),list(range(4)))

    def test_malformed(self):
        for bad in ([],[[0],[0],[3]],[[0,1]],[[False]],[[1,2,32]],[[2,0,1]],
                    [[3],[1],[2]],[[0],[1,2,3],[4,5,6],[7,8,9,10,11],[12,13,14,15,16]]):
            with self.assertRaises(ValueError):
                validate(bad)

    def test_behavior(self):
        self.assertEqual(witness([[1,2,3]],[[1],[2],[3]]),[])
        self.assertEqual(witness([[2]],[[2]],1),[0])
        laws=[[[1]],[[4]],[[1,2,4]],[[0],[1,2,3],[4]],[[0,1,2,3,4]]]
        for s,t in product(laws,repeat=2):
            w=witness(s,t)
            if w:
                self.assertNotEqual(scalar(s,w,0)[-1],scalar(t,w,0)[-1])
            for q in product([0,1],repeat=(len(w)-1 if w else 5)):
                self.assertEqual(scalar(s,list(q),0),scalar(t,list(q),0))
        self.assertEqual(certificate(world(3,'Wide')[0])['wins'],300)
        self.assertEqual(certificate(world(3,'Deep')[0])['wins'],270)

    def test_tamper(self):
        s=[[0,1,2]]
        for key in ('table','output','write'):
            obj=json.loads(lower(s))
            ops=obj['nodes']
            if key=='table':
                next(op for op in ops if op[0]=='gather')[2][63]=0
            if key=='output':
                obj['out']=0
            if key=='write':
                ops[3][-1]=0
            with self.assertRaises(ValueError):
                proof(Machine(binary(obj).decode()),s)

    def test_sign_tie_and_tariff(self):
        y=[[2]*4,[5]*4]
        t=dict(x=OPEN,y=y,ok=True)
        paid=clean([[0]],OPEN)
        self.assertEqual(fit(paid,y),(0,[8,8]))
        self.assertEqual(fit(paid,[[7]*4,[0]*4]),(1,[8,0]))
        terms={'cpu':2.5,'kib':524288,'wall':7.}
        v=dict(cost=terms,sha='a')
        goal=np.zeros(4096,int)
        r=dict(artifact='a',prefix=sha([OPEN,y]),fee=terms,execution=terms,head=0,hits=4096,
               features='00'*4096,strata=[2048,2048],q=1.,ok=True)
        score(t,v,r,2,paid,goal,goal,Counter())
        for log in [dict(r,head=1),dict(r,features='00'*4095),dict(r,prefix='b'),
                    dict(r,fee=dict(terms,kib=524289)),dict(r,fee=dict(terms,cpu=2.50001))]:
            with self.assertRaises(ValueError):
                score(t,v,log,2,paid,goal,goal,Counter())
        score(t,v,dict(r,fee=dict(terms,kib=524289),ok=False,q=0.),2,paid,goal,goal,Counter())


if __name__=='__main__':
    unittest.main()
