import json,unittest
from pathlib import Path
from lab.quotient import *
from lab.optics_trial import buy,run,predict
from lab.optics_read import verify
from lab.optics_host import make

class Quotient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        practice,cls.first,cls.targets,_=make(300)
        cls.memory=learn(practice)[0]
        cls.old,cls.new=map(Bank,algebra(cls.memory))
        cls.g=meet(*cls.memory)

    def test_recovered_without_indices(self):
        self.assertEqual(sorted(m.bit_count() for m in self.g),[1,2,2,4])
        self.assertEqual(meet(*self.memory[::-1]),self.g)
        with self.assertRaises(ValueError):partition([5,506,1])
        for g in self.memory:
            self.assertTrue(all(any(i&j==i for j in g) for i in self.g))

    def test_independent_expected_loss(self):
        ii=self.first
        rows=[(i,int(self.targets['blur'][i])) for i in ii]
        chosen,fore,_=self.new.next(rows)
        p=self.new.p[(self.new.p[:,ii]==[y for _,y in rows]).all(1)]
        def risk(j):
            a=p[p[:,j]];b=p[~p[:,j]]
            def errors(q):
                ones=q.sum(0,dtype=int)
                return int(np.minimum(ones,len(q)-ones).sum())
            return errors(a)+errors(b),abs(len(a)-len(b)),j
        self.assertEqual(chosen,min(set(range(512))-set(ii),key=risk))
        self.assertEqual(fore,(len(p),int(p[:,chosen].sum()),0))

    def test_causal_and_blind(self):
        choices=[]
        for name in ['keep','blur']:
            x=self.targets[name]
            def ask(i):return int(x[i])
            live,_,_=buy(self.new,self.old,self.first,ask,'live')
            blind,_,_=buy(self.new,self.old,self.first,ask,'blind')
            choices.append(([i for i,y in live],[i for i,y in blind]))
            self.assertEqual(live[:8],blind[:8])
            self.assertEqual(len(set(dict(live))),32)
        self.assertEqual(choices[0][1],choices[1][1])
        self.assertNotEqual(choices[0][0],choices[1][0])

    def test_vm_and_immutable_body(self):
        data=self.targets['blur']
        live,_,_=buy(self.new,self.old,self.first,lambda i:int(data[i]),'live')
        raw=self.new.choose(live[:16])[0]
        p,q=[emit(raw,refit(raw,live[:n])) for n in [16,32]]
        self.assertEqual(p.ops[:-1],q.ops[:-1])
        a=emit(raw,refit(raw,live),True)
        self.assertEqual(sum(x!=y for x,y in zip(a.ops,q.ops)),1)
        self.assertEqual(run([q.dump()],[[i] for i in range(512)])[0],data.tolist())

    def test_failure_is_preserved(self):
        h=json.loads(Path('optics/300.json').read_text())
        verify(h)
        self.assertGreater(h['jobs']['stress']['scores']['live32'][1],0)
        h['jobs']['stress']['scores']['live32'][1]=0
        with self.assertRaises(AssertionError):verify(h)
