from functools import lru_cache
from itertools import product
from random import Random
import unittest
import numpy as np
from lab.phrase_cost import build,execute,head
from .host import install,device,evaluate,goals
from .port import prices,model,OPEN


def quote(rule,w,rel):
    """Enumerate partitions for short words. Reverse lexicographic lengths select Suffix."""
    @lru_cache(None)
    def generate(i):
        if i==len(w):
            return [(0,())]
        legal = [(1,4)]
        if i+1<len(w) and w[i+1] in rel.get(w[i],()):
            legal += [(2,5)]
            if i+2<len(w) and w[i+1] in rel.get(w[i+2],()):
                legal += [(3,8)]
        return [(cost+c,path+(size,)) for size,cost in legal for c,path in generate(i+size)]
    options = generate(0)
    return min(options)[0] if rule=='optimal' else max(options,key=lambda p:p[1])[0]


def matrix(rel):
    return [[int(j in rel[i]) for j in range(1,25)] for i in range(1,25)]


class Layout(unittest.TestCase):
    def test_grammar(self):
        x = [list(w) for w in product(range(3),repeat=5)]
        for rel in [{1:{1,2},2:{1}}, {1:{2},2:{1,2}}, {1:{1,2},2:{1,2}}]:
            a = matrix({i:rel.get(i,set()) for i in range(1,25)})
            for rule in ('optimal','suffix'):
                truth = [evaluate((rule,rel,1),w) for w in x]
                vm = build(rule,a)
                for w,y in zip(x,truth):
                    self.assertEqual(sum(y),quote(rule,w,rel))
                    self.assertEqual(vm.run(w),y)
                np.testing.assert_array_equal(execute(vm.dump(),x),truth)

    def test_range(self):
        x = goals(7241)[:12]+[[0]*44,[2]*44]
        for name in ('Line','Flip','Key','Optimal','Suffix'):
            k,u,s = install(1441,name)
            vm = build(k,matrix(u) if type(u) is dict else None,u if type(u) is int else None)
            y = [evaluate((k,u,s),w) for w in x]
            a = execute(vm.dump(),x)
            self.assertEqual(head(a,y),s)
            np.testing.assert_array_equal(a*s,y)
        self.assertEqual(head(np.array([[2,2]]),[[2,-2]]),1)
        self.assertRaises(ValueError,model,'optimal',[[1]*24]*23)

    def test_budget(self):
        meter = device(install(2145,'Optimal'))
        self.assertRaises(ValueError,meter,[0]*27+[25])
        for j in range(32):
            meter(OPEN[j%2])
        self.assertRaises(ValueError,meter,[0]*28)
        self.assertEqual(prices(32)['actions'],960)

    def test_all_distinguishable(self):
        for i in range(70):
            k,edges,s = install(8700+i,'Optimal')
            other = install(8700+i,'Suffix')
            self.assertEqual((edges,s),other[1:])
            self.assertTrue(all(len(v)==12 for v in edges.values()))
            a,b = next((u,v) for u,row in edges.items() for v in row if u in edges[v])
            v = [a,b,a,b]
            first = evaluate((k,edges,s),v)
            second = evaluate(other,v)
            self.assertEqual(first[:3],second[:3])
            self.assertEqual((sum(first),sum(second)),(10*s,12*s))
