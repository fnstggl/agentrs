"""Separate fixtures for random sources, write timing, serialization and nuisance refits."""
from fractions import Fraction
from itertools import combinations
from math import prod
from random import Random
import json
import unittest
if __package__:
    from . import telemetry_vm as vm,telemetry_check as check,telemetry_ident as ident,telemetry_ceiling as ceiling
else:
    import telemetry_vm as vm,telemetry_check as check,telemetry_ident as ident,telemetry_ceiling as ceiling
s=vm.s


class Reader(unittest.TestCase):
    def test_cases(self):
        for g in (902,84213,62345):
            r=Random(g)
            pairs=[sum(1<<i for i in edge) for edge in combinations(range(16),2)]
            edges=sorted(r.sample(pairs,16))
            single=r.choice(pairs[1:])
            f,miss=r.choice((2,5,10)),r.choice((2,5,10))
            flip=r.getrandbits(1)
            for k in s.CASES:
                active=edges if k in ('Adjacent','Posted') else ([single] if k=='Rewire' else [3])
                a,b=f,100-miss
                if k=='Reverse' or (k!='Plain' and flip):
                    a,b=100-a,100-b
                self.assertEqual(s.instance(g,k),s.Logger(tuple(active),k=='Posted',a,b))
                x=s.OPEN+[[r.getrandbits(16) for _ in range(8)] for _ in range(30)]
                noise=Random(g+100000)
                y=[]
                for w in x:
                    ref=0
                    q=[]
                    for t in w:
                        delta=t^ref
                        z=any((delta&p)==p for p in active)
                        q.append(int(noise.random()<((b if z else a)/100)))
                        if k!='Posted' or z:
                            ref=t
                    y.append(q)
                self.assertEqual(s.noisy(g,k,x),y)

    def test_goals(self):
        g=87941
        r=Random(g+200000)
        batch=s.goals(g)
        for i,w in enumerate(batch):
            prev=0
            for frame in w:
                delta=sum(1<<k for k in r.sample(range(16),r.randint(2,5)))
                self.assertEqual(frame,delta if i>=64 else delta^prev)
                prev=frame
        self.assertEqual(s.below(.5,50),0)

    def test_silent_reference(self):
        rows=[[2,1],[3,2,0],[3,0]]
        self.assertEqual(s.clean(rows,[3],False),[[0,1],[1,0,0],[1,1]])
        self.assertEqual(s.clean(rows,[3],True),[[0,0],[1,0,1],[1,1]])
        self.assertRaises(ValueError,s.tariff,[[0]*8,[0]*8])
        self.assertRaises(ValueError,s.tariff,s.OPEN+[[True]*8])
        self.assertRaises(ValueError,s.neighbors,(7,))

    def test_head(self):
        z=[0,1,0,1,1]
        y=[0,0,0,1,1]
        weights=[]
        for u,v in s.HEADS:
            q=[Fraction(u,100),Fraction(v,100)]
            weights.append((q,prod(q[i] if j else 1-q[i] for i,j in zip(z,y))))
        expected=tuple(sum(q[i]*m for q,m in weights)/sum(m for _,m in weights) for i in (0,1))
        self.assertEqual(s.head(z,y),expected)
        self.assertEqual(s.head(z,[1-b for b in y]),tuple(1-q for q in expected))
        self.assertEqual(s.head([],[]),(Fraction(1,2),)*2)
        p=[2,95]*1536
        exact=(Fraction(1,50),Fraction(19,20))
        result=s.losses(exact,[0,1]*1536,p)
        self.assertEqual(result['q'],1)
        self.assertEqual(result['inverse'],s.score_worst(p))

    def test_hardware(self):
        # The emitter supplies fixtures only. Evaluate bytes without
        # the native stepper for all placements, both write policies.
        from lab.telemetry import build
        r=Random(873567)
        words=s.OPEN+[[r.randrange(65536) for _ in range(8)] for _ in range(8)]
        for edges in ([3],[257,1026,40960],sorted(r.sample(s.PAIRS,32))):
            for posted in (True,False):
                for edit in ('intact','clock','cut','sham'):
                    raw=build(posted,edges,edit).dump()
                    mode,masks=vm.verify_program(raw,posted,edges,edit)
                    z,_=vm.application(raw,words)
                    self.assertEqual(z,s.clean(words,masks,mode))
        raw=build(True,[3]).dump()
        self.assertRaises(ValueError,vm.verify_program,raw,False,[3])
        p=json.loads(raw)
        p['nodes'][3][2][511]=0
        self.assertRaises(ValueError,vm.decode,s.canonical(p).decode())
        p=json.loads(raw)
        p['initial'][1]=1
        self.assertRaises(ValueError,vm.decode,s.canonical(p).decode())



    def test_order_mutations(self):
        x=check.orders.fixed('mixed')
        y=s.noisy(57921,'Posted',x)
        record=dict(g=57921,k='Posted',x=x,y=y,sha=s.sha([x,y]),
                    prices={str(n):s.tariff(x[:n]) for n in (16,32)})
        self.assertEqual(check.orders.verify(record),(x,y))
        record['prices']['16']['tokens']-=1
        self.assertRaises(ValueError,check.orders.verify,record)
        record['prices']['16']['tokens']+=1
        y[7][2]^=1
        record['sha']=s.sha([x,y])
        self.assertRaisesRegex(ValueError,'sensor replay',check.orders.verify,record)

    def test_score_mutations(self):
        z=[0,1]*64
        signals=z*24
        truth=[2,98]*1536
        args=('graph',z,z,signals,truth)
        coeff=s.head(z,z)
        scores=s.losses(coeff,signals,truth)
        record=dict(artifact='graph',head=list(map(float,coeff)),ok=True,train=s.sha(bytes(z)),
                goal=s.sha(bytes(signals)),**{k:float(v) for k,v in scores.items()})
        check.check_score(record,*args,True)
        for bad in (dict(artifact='other'),dict(ok=False),dict(head=[.5,.5]),dict(q=.8),
                 dict(walk=.9),dict(sparse=.9),dict(inverse=.9),dict(goal=record['train']),
                 dict(train=record['goal'])):
            self.assertRaises(ValueError,check.check_score,record|bad,*args,True)
        self.assertRaises(ValueError,check.check_score,record|dict(ok=False),*args,False)
        zero=record|dict.fromkeys(scores,0.)|dict(ok=False)
        check.check_score(zero,*args,False)
        self.assertTrue(s.eligible(dict(cpu=5.,kib=524288),5))
        self.assertFalse(s.eligible(dict(cpu=5.01,kib=524288),5))
        self.assertFalse(s.eligible(dict(cpu=4.,kib=524289),5))

    def test_counts(self):
        r=Random(311989)
        for _ in range(200):
            universe=[1<<i for i in range(10) if r.getrandbits(1)]
            allowed=sum(universe)
            rules={r.randrange(1024)&allowed for _ in range(r.randrange(8))}
            target=r.randrange(8)
            count=sum(all(sum(choices)&c for c in rules)
                      for choices in combinations(universe,target))
            self.assertEqual(ident.exact(allowed,rules,target),count)
        # Explicitly enumerate alternative installed graphs and both
        # write policies on a reduced system of four channels.
        edges=[(1<<i)|(1<<j) for i,j in combinations(range(4),2)]
        graphs=[tuple(sorted(pair)) for pair in combinations(edges,2)]
        index=sum(1<<s.PAIRS.index(m) for m in edges)
        for _ in range(10):
            x=[[0]*8,[15,0]*4,[r.randrange(16) for _ in range(8)]]
            z=s.clean(x,r.choice(graphs),r.choice([True,False]))
            for policy in (True,False):
                allowed,clauses=ident.constraints(x,z,policy)
                total=ident.exact(allowed&index,{c&index for c in clauses},2)
                self.assertEqual(total,sum(s.clean(x,e,policy)==z for e in graphs))

    def test_pair_ceiling(self):
        counts,free,binary=ceiling.price_ceiling([0,0,100],[0,100,100])
        self.assertEqual(counts,[1,1,1])
        self.assertEqual(free,Fraction(11,12))
        self.assertEqual(binary,Fraction(7,8))


if __name__=='__main__':
    unittest.main()
