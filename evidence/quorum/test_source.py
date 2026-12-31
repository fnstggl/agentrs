"""Synthetic development examples disjoint from all scored groups."""
import unittest
import numpy as np
from lab.integer_batch import Program,run
from . import host,port,grade
from .compile import emit
from .records import RULES,measure


def raw(k):
    return emit(host.reference(host.device(603,k)))['raw']


class TestSource(unittest.TestCase):
    def test_reference(self):
        for k in RULES:
            a=raw(k)
            vm=Program.load(a)
            d=host.device(603,k)
            for n,(words,target) in zip((3,5),host.goals(603,k),strict=True):
                x=port.encode(words,n)
                z=run(vm,x)
                self.assertEqual((z[:,-1]^(4095*d[2])).tolist(),target)
                self.assertEqual(run(vm,x[::-1])[::-1].tolist(),z.tolist())
                for w,v,r in zip(words[:8],x.tolist(),z.tolist()):
                    self.assertEqual(vm.run(v),r)
                    self.assertEqual(r[1],w)
                    for j in range(1,n+1):
                        self.assertEqual(r[1+j]^4095*d[2],host.answer(d,w,j))

    def test_local_history(self):
        vm=Program.load(raw('Lag'))
        states=[]
        for v in port.encode([6,7],1).tolist():
            u=vm.initial
            for t in v:
                u,b=vm.step(u,t)
            self.assertEqual(b,41)
            states.append(u)
        self.assertEqual(states[0][:13],states[1][:13])
        self.assertNotEqual(states[0][13:],states[1][13:])
        self.assertEqual([vm.step(s,128)[1]for s in states],[144,1168])

    def test_merged_future(self):
        targets=[[6,6,6,6],[41,41,41,41],[41,3200,64,0],[41,144,1024,0]]
        for k,expect in zip(('Keep','Once','Relay','Lag'),targets,strict=True):
            self.assertEqual([int(grade.counts(raw(k),[6],n)[0]) for n in (1,2,3,5)],expect)
        vm=Program.load(raw('Keep'))
        a=vm.initial
        states=[]
        for token in port.encode([6],5)[0].tolist():
            a,_=vm.step(a,token)
            states.append(a)
        self.assertEqual(states[-1],states[-3])

    def test_joint_probe(self):
        for k in RULES[2:]:
            self.assertEqual(grade.counts(raw(k),[0,4095,2,4]).tolist(),[0,4095,0,0])
        self.assertEqual([int(grade.counts(raw(k),[6])[0])for k in RULES[2:]],[41,3200,144])

    def test_symmetry(self):
        x=list(range(4096))
        for k in RULES:
            z=grade.counts(raw(k),x)
            self.assertTrue(np.all(z+z[::-1]==4095))

    def test_relabel_and_sentinel(self):
        x=[0,4095]+list(range(30))
        y=[4095^w for w in x]
        self.assertEqual(grade.refit(raw('Keep'),x,y),(1,[0,384]))
        v,c=measure(emit,[0,[]])
        t=dict(x=x,y=y,ok=True)
        self.assertEqual(grade.one(t,dict(v,cost=c),16,host.goals(603,'Keep'))['q'],0)
        self.assertEqual(grade.one(t,dict(v,cost=c),16,host.goals(603,'Code'))['q'],1)
        self.assertEqual(grade.one(t,dict(v,cost=dict(c,cpu=6)),16,host.goals(603,'Code'))['q'],0)
        with self.assertRaises(ValueError):
            grade.one(t,dict(v,cost=c,raw=v['raw']+' '),16,host.goals(603,'Code'))

    def test_bad_stream(self):
        for pair in [(2,-1),(2,4096),(3,False),(0,4),(1,0),(32,0)]:
            with self.assertRaises(ValueError):
                port.order(*pair)
        for s in ([4,[]],[3,[]],[0,[[1,2,3]]],[2,[[1,2,3]]*12],
                  [1,[[1,1,3]]*12],[False,[]],[2,[[1,2,False]]*12]):
            with self.assertRaises(ValueError):
                emit(s)

    def test_permutation(self):
        perm=np.random.default_rng(14).permutation(12).tolist()
        def shift(x):
            return sum(((x>>i)&1)<<perm[i] for i in range(12))
        x=list(range(0,4096,7))
        for k in RULES[2:]:
            m,rows=host.reference(host.device(603,k))
            new=[[perm[h] for h in rows[perm.index(i)]] for i in range(12)]
            z=grade.counts(emit([m,new])['raw'],list(map(shift,x)),5)
            self.assertEqual(z.tolist(),list(map(shift,grade.counts(raw(k),x,5).tolist())))
