from itertools import combinations_with_replacement, permutations, product
import unittest
if __package__:
    from . import polarity_check as p
else:
    import polarity_check as p


class PolarityReview(unittest.TestCase):
    def test_width_one_and_true_gauge(self):
        # The empty and tied vote rules are orientation dependent.
        graph,_=p.verify_family(1,p.cycle(3))
        flip=graph.change(0,"invert")
        for rows in ([],[((0,),1),((0,),0)]):
            h,_=p.fit(graph,rows)
            g,_=p.fit(flip,rows)
            self.assertEqual(h,g)
            self.assertNotEqual(p.impl.read(0,h),p.impl.read(1,g))
        self.assertNotEqual(p.fit(graph,[((0,),0)])[0],p.fit(flip,[((0,),0)])[0])

    def test_sharp_width(self):
        # K slots, one common output, all 2^(K-1) remaining patterns.
        for k in (2,3,6):
            options=[((0,*bits)*2,(0,1)) for bits in product(range(2),repeat=k-1)]
            graph,z=p.verify_family(k,options)
            self.assertEqual((graph.slots,z["states"],z["cost"]["distinct"]),(k,1,2**(k-1)))

    def test_finite_machines(self):
        opts=list(product(product(range(2),repeat=4),product(range(2),repeat=2)))
        # Includes reset-only differences, dead states and opposite outputs.
        for family in combinations_with_replacement(opts,2):
            for signed in (True,False):
                p.verify_family(2,family,signed)

    def test_canonical(self):
        early,_,_=p.reg.fixture(12)
        raw=p.responders(early)
        for signed in (True,False):
            original,_=p.verify_family(3,raw,signed)
            for f in permutations(raw):
                for signs in product(range(2),repeat=len(f)):
                    changed=[(t,tuple(y^m for y in bits)) for (t,bits),m in zip(f,signs)]
                    g,_=p.impl.compile_relation(3,changed+changed[:2],signed=signed)
                    self.assertEqual(g.dump(),original.dump())

    def test_exhaustion_and_bad_letters(self):
        def fails(reason,family,**kwargs):
            with self.assertRaises(p.impl.Limit) as failure:
                p.impl.compile_relation(3,family,**kwargs)
            self.assertEqual(failure.exception.kind,reason)
        f=p.rotating(3)
        p.impl.compile_relation(3,f,state_cap=24,slot_cap=4,work_cap=279,source_cap=3)
        fails("work",f,state_cap=24,work_cap=278)
        fails("states",f,state_cap=23)
        fails("slots",f,slot_cap=3,state_cap=24)
        fails("sources",f,source_cap=2)
        fails("states",p.rotating(6),state_cap=256)
        a,_=p.impl.compile_relation(2,[([1,1,0,0],[0,1])])
        for w in ([0,-1],[0,0,2],[0,True],[]):
            with self.assertRaises(ValueError):
                p.impl.head_from_zero(a.dump(),a.slots,[(w,1)])

    def test_case12(self):
        case=p.case12()
        self.assertEqual(case["down"],[37,40,47,48,59,63])
        self.assertEqual(case["up"],[9,18,27,29,34,39,52])


if __name__=="__main__":
    unittest.main()
