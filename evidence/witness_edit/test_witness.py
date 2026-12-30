import unittest
from types import SimpleNamespace
import itertools
from collections import Counter
import numpy as np
from lab.graph import Program
from separate import Learner,guarded_offer,construct,compatible,HEADS
from edits import change

def root():
    return Program(dict(initial=[],nodes=[['input'],['constant',0],['compare',0,1],
                    ['constant',1],['select',2,3,1]],out=4))

def repeat(w):return int(w[-1]==w[-2])
def alternative(w):return int(w[-2]!=0)

def words(n):
    return list(itertools.product(range(3),repeat=n))

def fixture():
    p=root()
    a=Learner([p],words(2))
    a.seed([((0,1),0),((1,1),1)])
    return a

class Witness(unittest.TestCase):
    def test_exact_split_under_adverse_value(self):
        # Score -1 for all informative offers and +1 otherwise.
        rng=np.random.default_rng(8571)
        seen=0
        for _ in range(512):
            n=int(rng.integers(2,18))
            s=rng.integers(2,size=(n,12))
            t=list(range(int(rng.integers(1,7))))
            y=s[0,t].tolist()
            truth=set()
            for row in s:
                for lo,hi in [(0,0),(0,1),(1,0),(1,1)]:
                    z=tuple(hi if v else lo for v in row)
                    if all(z[i]==v for i,v in zip(t,y)):truth.add(z)
            support=[min(sum(v[a]==b for v in truth) for b in [0,1]) for a in range(12)]
            p=SimpleNamespace(options=[(i,0,0,0,-1 if v else 1) for i,v in enumerate(support) if i not in t])
            a,msg=guarded_offer(SimpleNamespace(s=s),t,y,p)
            if max(support)>0:
                seen+=1
                self.assertNotIn(a,t)
                self.assertEqual(support[a],max(support))
            else:self.assertIsNone(a)
            # Clones may change neither the split mass nor the action.
            dup=np.vstack([s]*97)
            self.assertEqual((a,msg),guarded_offer(SimpleNamespace(s=dup),t,y,p))
        print('split required',seen,'of 512')
    def test_revision(self):
        for fn in [repeat,alternative]:
            a=fixture()
            self.assertEqual(len(a.survivors()),0)
            with self.assertRaises(ValueError):a.deploy()
            charged=[]
            def pay(w):charged.append(w);return fn(w)
            for i in range(6):
                d=a.move(pay,((0,1,2),2,5,4096),edit_cap=32)
                if d.action is None:break
            j,h,vm=a.deploy()
            self.assertEqual(len(a.bills),22)
            self.assertEqual(a.provenance[j][1][0],'delay')
            self.assertTrue(len(vm.initial)>0)
            self.assertEqual(len(charged),len(set(charged)))
            self.assertTrue(len(charged)>0)
            restored=Program.load(vm.dump())
            for n in range(2,7):
                for w in words(n):self.assertEqual(restored.run(w)[-1],fn(w))
            print(fn.__name__,a.provenance[j],charged,'attempts',dict(Counter(b[1] for b in a.bills)))
    def test_construct(self):
        p=root()
        # A delayed input and a current input agree on all constant pairs.
        q=change(p,('delay',2,1,0))
        a=Learner([p,q],[(0,0),(1,1)])
        a.seed([((0,0),1),((1,1),0)])
        self.assertEqual(a.plan().status,'agreement on pool')
        self.assertEqual(a.plan(((0,1),2,4,1)).status,'inconclusive: cap')
        d=a.move(lambda w:int(w[0]==0),((0,1),2,4,100))
        self.assertEqual(d.action,(0,1))
        self.assertEqual(a.deploy()[0],1)
        self.assertEqual(a.plan(((0,1),2,4,100)).status,'agreement on declared domain')
    def test_merge(self):
        # Equal states do not imply equal emissions on the incoming edge.
        p=root()
        d=construct([p],np.array([[0,1],[0,2]]),[0,1],4,4,12)
        self.assertEqual(d.action,(0,0,0,0))
    def test_outside_support(self):
        a=fixture()
        self.assertEqual(a.move(lambda w:self.fail(),edit_cap=1).status,'outside support')
        self.assertEqual(len(a.bills),1)
        with self.assertRaises(ValueError):a.seed([((1,1),1)])
    def test_partial(self):
        p=Program(dict(initial=[],nodes=[['input'],['gather',0,[0,1]]],out=1))
        d=construct([p],np.array([[0,1]]),[0,1,2],2,3,100)
        self.assertEqual(d.status,'inconclusive: partial program')

if __name__=='__main__':unittest.main()
