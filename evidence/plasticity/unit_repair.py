from unittest import TestCase
from obligations import *
from lessons import sample
from itertools import product

def baseline():
    return (2,0,1)*7+(3,0,1)

def oracle(word):
    # Illustrative feedback path. Never made available to the editor.
    s=0
    y=[]
    for x in word:
        s=x-(x+s)//2 if x>s else 0
        y.append(s)
    return y

class Tests(TestCase):
    def test_full(self):
        r=np.random.default_rng(7181)
        n=0
        for i in range(8):
            g=sample(r).tolist()
            j=i
            site=Site(g,j)
            x=r.integers(0,9,(2,5),dtype=np.int32)
            z=r.integers(len(site.terms))
            target=replace(g,j,site.terms[z])
            y=run(target,x)
            m=site.ids
            for a,b in zip(x,y):m=site.refine(a,b,m)
            expected={p for p in site.programs(site.ids) if np.array_equal(run(p,x),y)}
            self.assertEqual(set(site.programs(m)),expected)
            n+=len(site.terms)
        print('exhaustive memberships',n)
    def test_capped(self):
        with self.assertRaises(Limit):Site(baseline(),7,1).refine([1],[1])
    def test_identity(self):
        g=baseline()
        self.assertIsNone(shortest(g,g))
    def test_live(self):
        w=[4,4]
        tool=Repair(baseline(),[(w,oracle(w))],1)
        initial=len(tool.complete())
        paths=[]
        for _ in range(20):
            q=tool.ask()
            if q is None:break
            with self.assertRaises(ValueError):tool.export()
            w,v=q
            obs=oracle(w)
            tool.observe(w,obs)
            paths.append([w,len(set(map(tuple,v))),obs])
        self.assertIsNone(tool.ask())
        raw=tool.export()
        vm=Program.load(raw)
        # Compare to the independent scalar recurrence on every stream of length four.
        for w in product(range(9),repeat=4):self.assertEqual(vm.run(w),oracle(w))
        print('compatible',initial,len(tool.complete()),'probes',paths,'counts',dict(tool.cost))
