"""Exact agreement by exploring the common reachable state pairs."""
from itertools import product,combinations_with_replacement
from unittest import TestCase
from lab.continuations import exact,Limit
from lab.polarity import compile_relation
from lab.graph import Program,check
from .review.polarity_check import rotating,responders,reg


def compare(family,a):
    c,tests,w=exact(a,family)
    baseline,original=compile_relation(a,family,state_cap=256)
    check(baseline.slots==c.slots)
    vm=Program.load(c.program().dump())
    check(vm.initial==c.initial)
    pairs=[(vm.initial,0)]
    visited=set(pairs)
    for s,h in pairs:
        for x in range(a):
            tag,following=baseline.edges[h][x]
            ns,answer=vm.step(s,x)
            check((ns,answer)==c.step(s,x) and tag==answer)
            key=ns,following
            if key not in visited:
                pairs.append(key)
                visited.add(key)
    check(len(pairs)>=len(baseline.edges))
    return len(pairs)


class Closure(TestCase):
    def test_tiny(self):
        hypotheses=list(product(product(range(2),repeat=4),product(range(2),repeat=2)))
        for a,b in combinations_with_replacement(hypotheses,2):
            compare([a,b],2)

    def test_counterexample(self):
        sample=responders(reg.fixture(12)[0])
        self.assertEqual(compare(sample,3),8)
        model,words,stats=exact(3,sample)
        extra=sample*96+[(t,[v^1 for v in labels]) for t,labels in sample]
        m,q,_=exact(3,list(reversed(extra)))
        self.assertEqual((m,q),(model,words))

    def test_constant(self):
        f=[([0,0],[1]),([1,1,0,0],[1,1])]
        m,words,w=exact(2,f,registers=0)
        self.assertEqual((m.run([1,0,1]),m.initial,words),(0,(),[]))
        for z in ([0,2],[],[-1],[True]):
            with self.assertRaises(ValueError):
                m.run(z)

    def test_bounds(self):
        for n in [3,4,5]:
            for b in (True,False):
                self.assertEqual(compare(rotating(n,b),3),n*(2**n))
        for n in [7,15]:
            m,q,w=exact(3,rotating(n))
            self.assertEqual((len(q),m.slots),(2*n,n+1))
        for n,b,kind in [(6,True,'slots'),(16,False,'slots')]:
            with self.assertRaises(Limit) as e:
                exact(3,rotating(n,b))
            self.assertEqual(e.exception.kind,kind)
        with self.assertRaises(Limit):
            exact(3,rotating(4),work_cap=99)
