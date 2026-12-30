from collections import Counter
from itertools import combinations_with_replacement,product
from unittest import TestCase
from random import Random
from lab.continuations import exact,Circuit
from lab.polarity import Limit,read
from lab.refutation import learn
from .wordproof import wrong_wire,anchors
from .paid import fixtures,offers,Port,run_one


def direct(c,t,y,head):
    todo=[(c.initial,0,())]
    visited={(c.initial,0)}
    a=len(c.emission)
    for s,i,w in todo:
        for x in range(a):
            nxt,tag=c.step(s,x)
            j=t[a*i+x]
            if read(tag,head)!=y[j]:
                return len(w)+1
            if (nxt,j) not in visited:
                visited.add((nxt,j))
                todo.append((nxt,j,w+(x,)))


class Paid(TestCase):
    def test_shortest(self):
        rng=Random(31)
        for _ in range(2000):
            k=rng.randrange(5)
            def row():
                return tuple(rng.randrange(-4,2*k) for _ in range(3))
            c=Circuit(tuple(rng.randrange(4) for _ in range(k)),row(),
                      tuple(row() for _ in range(k)),2)
            n=rng.randrange(1,6)
            t=[rng.randrange(n) for _ in range(3*n)]
            y=[rng.randrange(2) for _ in range(n)]
            h=[rng.randrange(2),rng.randrange(2)]
            w=wrong_wire(c,t,y,h)
            self.assertEqual(None if w is None else len(w),direct(c,t,y,h))
            if w is not None:
                j=0
                for x in w:
                    j=t[3*j+x]
                self.assertNotEqual(read(c.run(w),h),y[j])

    def test_tiny(self):
        hypotheses=list(product(product(range(2),repeat=4),product(range(2),repeat=2)))
        ws=[w for k in range(1,5) for w in product(range(2),repeat=k)]
        for f in combinations_with_replacement(hypotheses,2):
            def ask(i,w):
                t,y=f[i]
                j=0
                for x in w:
                    j=t[2*j+x]
                return y[j]
            log=[]
            r=learn(2,2,ask,ws,'sparse',Counter(),log)
            self.assertTrue(all(e['after']>e['prior'] for e in log))
            self.assertTrue(all(r.predict(w,i)==ask(i,w) for w in ws for i in (0,1)))
            c,q,_=exact(2,f)
            self.assertTrue(all(c.run(w)==2*j for j,w in enumerate(anchors(c,q))))
            for i,(t,y) in enumerate(f):
                head=[v[i] for v in r.values]
                self.assertIsNone(wrong_wire(r.graph,t,y,head))

    def test_hidden_failure(self):
        f=dict(fixtures())['generic10']
        r=run_one(f,'sparse',offers())
        self.assertEqual([r['cells'],r['bill']['responses'],r['exact']],[5,470,False])
        self.assertEqual(r['first'],dict(terminal=2,word=(2,0,2),actual=1,predicted=0,purchased=False))
        self.assertTrue(run_one(f,'prefix',offers())['exact'])
        self.assertTrue(run_one(f,'forward-scalar',offers())['exact'])

    def test_port(self):
        p=Port(dict(fixtures())['addressed3'])
        self.assertEqual(p.column((1,2)),bytes([1,0,0]))
        self.assertEqual(p.buy(0,(1,2)),1)
        self.assertEqual(p.bill,dict(requested=4,resets=3,responses=3,events=6))
        for bad in ((),(True,),(-1,),(3,),[0]):
            with self.assertRaises(ValueError):
                p.buy(0,bad)
        with self.assertRaises(Limit):
            p.buy(0,(0,)*257)
        self.assertEqual(len(p.memo),3)
