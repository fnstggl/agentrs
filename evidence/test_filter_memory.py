import json,unittest
from lab.filter_memory import compile_rule,freeze_bytes,fit
from lab.contrast_panel import run

class Memory(unittest.TestCase):
    def test_hidden_exception(self):
        allowed=[[0,1],[2]]+[list(range(8))]*5
        x=lambda a,b:(a,b,0,0,0,0,0)
        rows=[(x(0,2),1),(x(0,0),0),(x(3,2),0)]
        more=rows+[(x(4,2),1),(x(7,2),1)]
        q=[x(a,b) for a in range(8) for b in range(8)]
        want=[int(w[0] in (0,1,4,7) and w[1]==2) for w in q]
        for mode in ('poly','lookup','two'):
            def export(r):
                return compile_rule(allowed,mode,[],fit(allowed,mode,[],r))
            a,b=export(rows),export(more)
            self.assertEqual(freeze_bytes(a),freeze_bytes(b))
            self.assertNotEqual(a.dump(),b.dump())
            self.assertEqual(run([b.dump()],q)[0],want)

    def test_fixed_capacity(self):
        allowed=[[0]]+[list(range(8))]*6
        row=lambda c:(c,)*7
        obs=[(row(0),1),(row(5),1),(row(1),0)]
        h=fit(allowed,'four',[2,3,4,5],obs)
        p=compile_rule(allowed,'four',[2,3,4,5],h)
        self.assertEqual(run([p.dump()],[row(0),row(5)])[0],[1,0])

    def test_all_pairs(self):
        from lab.filter_memory import encode,compact,core
        from itertools import combinations_with_replacement
        s=[encode(a)+encode(b) for a,b in combinations_with_replacement(range(1,57),2)]
        self.assertEqual(len(s),len(set(s)))
        rule=[[0],[0]]+[list(range(8))]*5
        w=lambda i,j:(i,j,0,0,0,0,0)
        q=[w(i,j) for i in range(8) for j in range(8)]
        rows=[(w(0,0),0),(w(1,0),0),(w(0,2),0)]
        ps=[compact(rule,fit(rule,'two',[],rows[:n])) for n in (1,2,3)]
        self.assertEqual(len(set(map(core,ps))),1)
        self.assertEqual(run([p.dump() for p in ps],q),
           [[int(a not in range(1+(n>1)) or (b!=0 and (n<3 or b!=2))) for a,b,*_ in q] for n in (1,2,3)])
