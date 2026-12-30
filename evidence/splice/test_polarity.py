from unittest import TestCase
from itertools import permutations,product
from lab.polarity import compile_relation,Limit,head_from_zero,read
from lab.graph import Program
from .reversal import run


class Signs(TestCase):
    def test_cases(self):
        data=run()
        r=data['records']
        self.assertEqual([x['slots'] for x in data['usage']],[2,4])
        self.assertEqual([x['states'] for x in data['usage']],[8,8])
        for rule,hits in [('unsigned',[58,64]),('signed',[64,64]),
                          ('flip',[64,64]),('erase',[58,58])]:
            self.assertEqual([v['hits'] for k,v in sorted(r[rule]['branches'].items())],hits)

    def test_projection(self):
        possible=[([1,2,1,0,2,0],[1,0,1]),([1,1,0,1],[0,1])]
        r,_=compile_relation(2,possible)
        ws=[w for k in range(1,7) for w in product(range(2),repeat=k)]
        raw=r.dump()
        vm=Program.load(raw)
        tags={w:vm.run(w)[-1] for w in ws}
        def actual(t,h,w):
            z=0
            for e in w:
                z=t[2*z+e]
            return h[z]
        for p in permutations(possible):
            for polarity in product(range(2),repeat=len(p)):
                other=[(t,[v^flip for v in h]) for (t,h),flip in zip(p,polarity,strict=True)]
                f,_=compile_relation(2,other+other*96)
                self.assertEqual(raw,f.dump())
                for t,h in other:
                    one={}
                    for w,tag in tags.items():
                        one.setdefault(tag//2,(w,actual(t,h,w)))
                    calibration,seen=head_from_zero(raw,r.slots,list(one.values()))
                    self.assertEqual(seen,[1]*r.slots)
                    for w,tag in tags.items():
                        self.assertEqual(read(tag,calibration),actual(t,h,w))

    def test_memory(self):
        for k in (2,3,7,16):
            # One unknown sign cannot replace the counter needed to emit it.
            answers=[((list(range(1,k))+[0]),[1]+[0]*(k-1))]
            p,_=compile_relation(1,answers)
            self.assertEqual((p.slots,len(p.edges)),(1,k))
            with self.assertRaises(Limit) as c:
                compile_relation(1,answers,state_cap=k-1)
            self.assertEqual(c.exception.kind,'states')

    def test_caps(self):
        alternatives=[([1,1,0,0],[0,1]),([0,0],[1])]
        for key,value,reason in [('work_cap',1,'work'),('slot_cap',1,'slots'),
                                ('state_cap',1,'states'),('source_cap',1,'sources')]:
            with self.assertRaises(Limit) as e:
                compile_relation(2,alternatives,**{key:value})
            self.assertEqual(e.exception.kind,reason)
        rep,_=compile_relation(2,alternatives[:1])
        for word in ([0,-1],[0,0,2],[0,True],[]):
            with self.assertRaises(ValueError):
                head_from_zero(rep.dump(),rep.slots,[(word,1)])
