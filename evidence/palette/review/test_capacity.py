"""Small exhaustive counting, scope, timing and calibration tests."""
import unittest
from fractions import Fraction
from itertools import product,permutations
from math import comb,prod
if __package__:
    from . import capacity as c,passive
else:
    import capacity as c,passive


class Capacity(unittest.TestCase):
    def test_tiny_census(self):
        for n,k in ((3,1),(3,2),(4,1)):
            rows=list(range(n))*k
            options=set(permutations(rows))
            count=sum(all(len({a,b,d})==3 for a,b,d in zip(rows,x,y))
                      for x,y in product(options,repeat=2))
            self.assertEqual(count*len(options),c.roles(n,k))

    def test_rules(self):
        table=c.tables()
        self.assertEqual(len(set(table)),1344)
        for idx,(a,b,d,s,t) in enumerate(c.local()):
            self.assertNotEqual(c.reply((a,b,d,s,t),0),c.reply((a,b,d,s,t),1<<d))
            y=table[idx]
            self.assertEqual(sum((y^table[idx^j]).bit_count() for j in (1,2)),256)
        self.assertEqual(min((q^table[0]).bit_count() for q in table[1:]),64)

    def test_timing(self):
        probes=c.probes()
        self.assertEqual(c.four_tick_obstruction(),6435)
        self.assertEqual(len(probes),5)
        for rule in c.local():
            self.assertEqual(len({c.reply(rule,t) for t in probes}),2)
            self.assertEqual(len({c.reply(rule,t^probes[0]) for t in probes}),2)
        self.assertEqual(passive.coverage()['remaining'],[552,168,24,8,0])

    def test_root_mass(self):
        # Explicitly restore the whole stack for every four-step command type.
        total=0
        for seq in product(range(4),repeat=4):
            active=False
            stack=[]
            n=0
            for k in seq:
                if k in (0,1):
                    if k==1:
                        stack.append(active)
                    active=True
                elif k==2 and stack:
                    active=stack.pop()
                n+=active
            total+=n*prod((32,24,22,22)[k] for k in seq)
        self.assertEqual(c.active_mass(4),Fraction(total,4*100**4))
        dist=passive.order_distribution(True)
        self.assertEqual(dist,{i:comb(8,i)*56**i*44**(8-i) for i in range(9)})
        other=passive.order_distribution(False)
        self.assertEqual(c.active_mass(8),Fraction(sum(i*v for i,v in other.items()),8*100**8))

    def test_budget(self):
        n,h,w=c.constants()
        q=c.limits(n,h,w,1<<121)
        self.assertLess(q['mean_score_max'],.924)
        self.assertLess(q['population_95_max'],2.14e-9)
        self.assertLess(q['one_fresh_panel_95_max'],.239)
        word=[(0,0),(25,1),(48,2),(49,4)]*2
        self.assertEqual(c.fixed_limit([word],True)['palettes'][:2],[1,1])
        self.assertEqual(c.fixed_limit([word],False)['palettes'][:2],[3,1])
        with self.assertRaises(ValueError):
            c.fixed_limit([[(48,0)]*8])


if __name__=='__main__':
    unittest.main()
