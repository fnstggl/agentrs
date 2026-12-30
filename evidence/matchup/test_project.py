"""Independent weighted arithmetic, tie and conditional-distribution checks."""
from random import Random
import unittest

import numpy as np

from lab.graph import Program
from matchup import features
from matchup.compile import encode
from matchup.duo_fixtures import fixture,score
if __package__:
    from . import project as p
else:
    import project as p


def value(spec,plan):
    graph = [[*edge,k] for edge,k in zip(features.LINKS,spec['edges'],strict=True)]
    return score(plan,graph)+(spec['base']-1)*sum(x.bit_count() for x in plan)


class Projection(unittest.TestCase):
    def check_vm(self,spec,queries):
        vm = p.build(spec)
        raw = vm.dump()
        decoded = Program.load(raw)
        self.assertEqual(raw,decoded.dump())
        self.assertLessEqual(len(vm.ops),256)
        self.assertLessEqual(len(vm.ops)+sum(len(k[-1]) for k in vm.ops if k[0]=='gather'),65536)
        expected = [int(value(spec,a)-value(spec,b)+spec['bias']>=0) for a,b in queries]
        self.assertEqual(p.predict(spec,queries).tolist(),expected)
        self.assertEqual([decoded.run(encode(a,b))[-1] for a,b in queries],expected)
        return expected

    def test_integer_boundaries(self):
        for n in (5,10):
            a,b = [3]+[0]*(n-1),[1]+[0]*(n-1)
            for k,y in ((-511,1),(-512,1),(-513,0)):
                spec = dict(base=512,edges=[k]+[0]*83,bias=0)
                self.assertEqual(self.check_vm(spec,[(a,b),(b,b)]),[y,1])
            spec = dict(base=512,edges=[-768]+[0]*83,bias=256)
            self.assertEqual(self.check_vm(spec,[(a,b)]),[1])
            spec['edges'][0] -= 1
            self.assertEqual(self.check_vm(spec,[(a,b)]),[0])

    def test_shift_reset(self):
        for n in (5,10):
            w = [0]*84
            w[features.INDEX[0,1,1]] = 1
            a,b = [0]*(n-1)+[1],[2]+[0]*(n-1)
            self.assertEqual(self.check_vm(p.quantize(w,0),[(a,b),(b,a)]),[1,1])

    def test_dense(self):
        rng = Random(1102)
        for n in (5,10):
            cases = [(rng.choices(range(256),k=n),rng.choices(range(256),k=n)) for _ in range(30)]
            cases += [([255]*n,[0]*n),([0]*n,[255]*n),([255]*n,[255]*n)]
            for w in ([1]*84,[-1]*84,[rng.uniform(-10,10) for _ in range(84)]):
                self.check_vm(p.quantize(w),cases)

    def test_invalid(self):
        spec = p.quantize([0]*84)
        for broken in (dict(spec,edges=[]),dict(spec,bias=-1),dict(spec,base=True),
                       dict(spec,base=999999),dict(spec,edges=[0.0]*84)):
            with self.assertRaises(ValueError):
                p.build(broken)

    def test_conditional(self):
        for d in (0,1):
            graph,rows = fixture(0,d)
            target = np.zeros(84)
            for i,edge in enumerate(graph):
                rest = graph[:i]+graph[i+1:]
                used = {frozenset(e[:2]) for e in rest}
                valid = []
                for j,(a,b,lag) in enumerate(features.LINKS):
                    if lag!=edge[2] or frozenset((a,b)) in used:
                        continue
                    for s in (-1,1):
                        candidate = rest+[[a,b,lag,s]]
                        if all((score(u,candidate)>=score(v,candidate))==y for u,v,y in rows):
                            valid.append((j,s))
                for j,s in valid:
                    target[j] += s/len(valid)
            actual = p.conditional(rows,features.weights(graph)[None,:],{})
            np.testing.assert_allclose(target,actual,atol=1.e-12)

    def test_solve(self):
        _,rows = fixture(0,True)
        spec,log = p.solve(rows[:16],size=128,shortcut=False)
        self.assertEqual(max(log['validation_hits'].values()),log['validation_hits'][log['chosen']])
        self.assertGreaterEqual(log['audit_majority'],max(log['audit_hits'].values()))
        self.check_vm(spec,[(u,v) for u,v,y in rows])
        baseline,info = p.solve([rows[0]])
        self.assertEqual(info['chosen'],'unanimous_draws')
        self.assertEqual(baseline['edges'],[0]*84)


if __name__=='__main__':
    unittest.main()
