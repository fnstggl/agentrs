"""Independent packed-delivery replay for the receiver count witnesses."""
from itertools import product
from pathlib import Path
import json
import unittest

if __package__:
    from . import fixed_count as counts
    from . import count_receiver as core
    from .fixed import fixed, event, context_pair
else:
    import fixed_count as counts
    import count_receiver as core
    from fixed import fixed, event, context_pair


def inputs(p,q):
    return (int((p^q)&16==0),int((p^q)&8==0),p>>2&1,q>>2&1,p>>1&1,q>>1&1,p&1,q&1)


def fires(terms,p,q):
    x=inputs(p,q)
    return int(any(x[i]==a and x[j]==b for i,a,j,b in terms))


def replay(word,a=(),d=(),recheck=False):
    committed={0}
    pending=set()
    rejected=set()
    tokens={}
    head=visible=0
    for token in word:
        base,low=divmod(token,64)
        i,parent=divmod(base,7)
        q,value=divmod(low,2)
        if not (0<=parent<i<=6 and tokens.setdefault(i,token)==token):
            raise ValueError('invalid delivery')
        if i in committed or i in rejected or parent not in committed:
            continue
        if parent!=head:
            p=tokens[head]>>1&31
            eligible=fires(d,p,q)
            if i in pending and recheck and not eligible:
                rejected.add(i)
                continue
            if not fires(a,p,q):
                if i not in pending:
                    (pending if eligible else rejected).add(i)
                continue
        committed.add(i)
        head,visible=i,value
    return head,visible,committed


def example():
    return json.loads(Path(__file__).with_name('count_receiver.json').read_text())['gap']


class TestCount(unittest.TestCase):
    def test_fork_alias(self):
        gap=example()
        a,d=gap['guard'],gap['latch']
        self.assertEqual(d,gap['recheck'])
        for q in range(32):
            for p in range(32):
                if fires(a,p,q) or not fires(d,p,q):
                    continue
                for s in range(32):
                    self.assertFalse(fires(a,s,q) and not fires(d,s,q))
        x,s,t=[context_pair(32*gap['q']+gap[k]) for k in ('initial','intermediate','last')]
        self.assertEqual((x,s,t),((12,2),(4,2),(24,2)))
        word=[472,901,1416,901,2032,901]
        self.assertEqual([replay(word,a,d,m)[1] for m in (0,1)],[1,0])

    def test_collision(self):
        left=[456,901,1456]
        right=[456,1456]
        a,d=example()['guard'],example()['latch']
        self.assertEqual(replay(left),replay(right))
        self.assertEqual(replay(left+[901]),replay(right+[901]))
        for mode in [0,1]:
            self.assertEqual(replay(left,a,d,mode),replay(right,a,d,mode))
            self.assertEqual([replay(p+[901],a,d,mode)[1] for p in [left,right]],[0,1])

    def test_template_three(self):
        gap=example()
        a,d=gap['guard'],gap['latch']
        for p,q in product(range(32),repeat=2):
            tokens=[event(i,parent,meta,int(i==4)) for i,parent,meta in
                    [(1,0,p),(2,0,q),(3,1,p),(4,2,q)]]
            word=[tokens[i-1] for i in (4,1,2,3,2,4,3,4)]
            for mode in (0,1):
                self.assertEqual(replay(word,a,d,mode)[1],fires(a,p,q))

    def test_fixed(self):
        tape=fixed()
        self.assertEqual([sum(map(len,tape[:n])) for n in (16,32)],[30,90])
        self.assertEqual(len(set(map(tuple,tape))),32)
        guards=core.make_guards()
        self.assertEqual([sum((not (a[0]&1)) and (a[0]>>((1<<r)-1)&1)
                              for a in guards) for r in range(6)],[0,2835,4725,6000,6864,7440])
        draws=list(guards.items())[::919]
        def row(key):
            return [(key[i//32]>>(i%32))&1 for i in range(256)]
        import numpy as np
        T=np.array([row(key) for key,_ in draws])
        direct,known,k,left,right=counts.probes(T)
        for j,(_,g) in enumerate(draws):
            a=core.literals(g)
            d=core.literals(draws[-1-j][1])
            for m in (0,1):
                b=[replay(word,a,d,m)[1] for word in tape]
                self.assertEqual(b[:2],[1,1])
                encode=lambda seq: sum(v<<i for i,v in enumerate(seq))
                self.assertEqual(int(direct[j]),encode(b[2:18]))
                # Known stores the complement of the fork output on an approved first try.
                c=encode(x^z for x,z in zip(b[2:16],b[18:],strict=True))
                self.assertEqual(int(known[j]>>16)|int(k[j]&(left,right)[m][-1-j]),c)
        with self.assertRaises(ValueError):
            replay([472,901,1416,900])


if __name__=='__main__':
    unittest.main()
